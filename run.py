"""Fit the network, sample poses and evaluate them on the same input complex."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from inputs import load_case, fixed_graph
from network import SiGSPPrototype, sigma_at
from geometry import apply_motion, initial_poses, rmsd

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "case/complex.npz"
ESM = INPUT.with_name(INPUT.stem + "_esm.npy")
DISCLAIMER = "Single-complex CPU workflow. The same complex is used for fitting and evaluation. No independent test set."


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def loss_on_perturbations(model, data, cache, ref, sym, cfg):
    """Small-angle/tangent approximation to joint denoising score matching."""
    b = cfg["batch_size"]
    t = torch.rand(b)
    sigma = sigma_at(t, cfg)
    eps = [torch.randn(b, n) for n in (3, 3, len(data["torsions"]))]
    noisy = apply_motion(
        ref.expand(b, -1, -1),
        *[e * sigma[:, i : i + 1] for i, e in enumerate(eps)],
        data["torsions"],
        data["rotate_mask"],
    )
    *pred, confidence = model(data, cache, noisy, t)
    parts = [
        (z * sigma[:, i : i + 1] + eps[i]).square().mean() if z.numel() else t.new_zeros(())
        for i, z in enumerate(pred)
    ]
    target = -torch.log1p(rmsd(noisy, ref, sym))
    rank_loss = F.smooth_l1_loss(confidence, target)
    total = sum(parts) + cfg["rank_weight"] * rank_loss
    return total, [v.detach().item() for v in parts + [rank_loss]]


def fit(model, data, cache, ref, sym, cfg, out):
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    model.train()
    with (out / "fit.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss", "translation", "rotation", "torsion", "rank"])
        for step in range(1, cfg["train_steps"] + 1):
            opt.zero_grad(set_to_none=True)
            loss, parts = loss_on_perturbations(model, data, cache, ref, sym, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            writer.writerow([step, loss.item(), *parts])
            if step == 1 or step == cfg["train_steps"] or step % 10 == 0:
                print(
                    f"{step:3} / {cfg['train_steps']}   single-case training loss {loss.item():.5f}",
                    flush=True,
                )


def rank_ids(x, score, center):
    distances = (x.mean(dim=1) - center).norm(dim=-1)
    if not torch.isfinite(x).all() or not torch.isfinite(score).all():
        raise FloatingPointError("Non-finite pose or score")
    return sorted(range(len(x)), key=lambda i: (-score[i].item(), distances[i].item(), i))


@torch.no_grad()
def generate(model, data, cache, cfg):
    """No reference coordinates, target labels or atom mappings accepted here."""
    model.eval()
    seed_all(cfg["seed"] + 1)
    n = cfg["candidates"]
    x0 = initial_poses(data, n, cfg["sigma_max"][0])
    times = torch.linspace(1.0, 0.0, cfg["reverse_steps"] + 1)
    sig = sigma_at(times, cfg)
    # Variance-exploding probability-flow Euler proxy in local coordinates.
    increments = 0.5 * (sig[:-1].square() - sig[1:].square())
    final, scores = [], []
    for start in range(0, n, cfg["batch_size"]):
        x = x0[start : start + cfg["batch_size"]]
        for t, scale in zip(times[:-1], increments):
            tr, rot, tor, _ = model(data, cache, x, t.expand(len(x)))
            x = apply_motion(
                x,
                tr * scale[0],
                rot * scale[1],
                tor * scale[2],
                data["torsions"],
                data["rotate_mask"],
            )
        final.append(x)
        scores.append(model(data, cache, x, times[-1].expand(len(x)))[3])
    x, score = torch.cat(final), torch.cat(scores)
    order = rank_ids(x, score, data["center"])
    return x0, x, score, order


def report(out, data, ref, sym, predictions, complex_name):
    x0, x, score, order = predictions
    # Freeze the score order before comparing any generated pose to the target.
    np.savez_compressed(
        out / "poses.npz",
        initial=x0.numpy(),
        xyz=x.numpy(),
        score=score.numpy(),
        rank_to_index=np.array(order),
    )
    a, b = data["bonds"].T
    drift = ((x[:, a] - x[:, b]).norm(dim=2) - (x0[:, a] - x0[:, b]).norm(dim=2)).abs().max().item()
    if drift > 1e-3:
        raise ValueError("Bond lengths changed by more than 0.001 angstrom.")
    initial = rmsd(x0, ref, sym)
    final = rmsd(x, ref, sym)
    with (out / "poses.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "candidate_id", "score", "initial_RMSD_A", "final_RMSD_A"])
        for rank, i in enumerate(order, 1):
            writer.writerow([rank, i + 1, float(score[i]), float(initial[i]), float(final[i])])
    best = int(final.argmin())
    summary = dict(
        notice=DISCLAIMER,
        example=complex_name,
        n_candidates=len(order),
        rank1_id=order[0] + 1,
        rank1_RMSD_A=float(final[order[0]]),
        min_RMSD_A_oracle_only=float(final[best]),
        oracle_rank=order.index(best) + 1,
        max_bond_drift_A=drift,
        posebusters_checked=False,
    )
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick", action="store_true", help="Short smoke test with two updates and four poses"
    )
    parser.add_argument("--out", type=Path, help="New or empty output directory")
    args = parser.parse_args()
    output_root = ROOT / "outputs"
    if args.out is None:
        from tempfile import mkdtemp

        output_root.mkdir(parents=True, exist_ok=True)
        out = Path(mkdtemp(prefix="quick-" if args.quick else "run-", dir=output_root))
    else:
        out = args.out
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            parser.error("Choose an empty or new directory for --out.")
        out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    if args.quick:
        cfg.update(train_steps=2, candidates=4, reverse_steps=2)
    if min(cfg[k] for k in ("train_steps", "reverse_steps", "candidates", "batch_size")) < 1:
        parser.error("Use positive counts for updates, steps, candidates and batch size.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed_all(cfg["seed"])
    print(DISCLAIMER, flush=True)
    data, ref, sym = load_case(INPUT)
    cache = fixed_graph(data, cfg)
    model = SiGSPPrototype(cfg, data["seq"].size(1))
    write_json(
        out / "run.json",
        dict(
            config=cfg,
            sample_seed=cfg["seed"] + 1,
            notice=DISCLAIMER,
            quick=args.quick,
            python=platform.python_version(),
            torch=torch.__version__,
            numpy=np.__version__,
            device="cpu",
            fixture_sha256=sha(INPUT),
            embedding_sha256=sha(ESM),
        ),
    )
    fit(model, data, cache, ref, sym, cfg, out)
    predictions = generate(model, data, cache, cfg)
    report(out, data, ref, sym, predictions, cfg["complex_name"])
    print("Output directory", out)


if __name__ == "__main__":
    main()
