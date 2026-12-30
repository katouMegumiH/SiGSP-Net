"""Validate the supplied complex and build local features for the CPU workflow."""

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


def load_case(path, dtype=torch.float32, use_esm=True):
    # Separate reference coords and symmetry metadata from model inputs.
    path = Path(path)
    with np.load(path, allow_pickle=False) as a:
        d = {
            k: torch.tensor(a[k], dtype=dtype)
            for k in ("center", "res_xyz", "res_frame", "surf_xyz", "points", "lig_xyz")
        }
        for key in ("res_type", "lig_z", "bonds", "torsions"):
            d[key] = torch.tensor(a[key], dtype=torch.long)
        d["rotate_mask"] = torch.tensor(a["rotate_mask"], dtype=torch.bool)
        ref = torch.tensor(a["ref_xyz"], dtype=dtype)
        sym = torch.tensor(a["symmetry"], dtype=torch.long)
    length = len(d["lig_xyz"])
    if ref.shape != (length, 3) or sym.ndim != 2 or not len(sym) or sym.shape[1] != length:
        raise ValueError("Incomplete heavy-atom correspondence")
    if not torch.all(sym.sort(1).values.eq(torch.arange(length))):
        raise ValueError("Invalid permutation")
    if not torch.equal(d["lig_z"][sym], d["lig_z"].expand(len(sym), -1)):
        raise ValueError("Mapping changes atomic number")
    if d["rotate_mask"].shape != (len(d["torsions"]), length):
        raise ValueError("Invalid torsion mask")
    if not all(torch.isfinite(t).all() for k, t in d.items() if k != "points"):
        raise ValueError("Invalid model input")
    seq = F.one_hot(d["res_type"], 20).to(dtype)
    esm_path = path.with_name(path.stem + "_esm.npy")
    if use_esm:
        if not esm_path.exists():
            raise FileNotFoundError(f"{esm_path} missing. Restore the bundled feature file.")
        seq = torch.tensor(np.load(esm_path, allow_pickle=False), dtype=dtype)
        if seq.ndim != 2 or seq.size(0) != len(d["res_xyz"]) or not torch.isfinite(seq).all():
            raise ValueError("Invalid residue embeddings")
    d["seq"] = seq
    return d, ref, sym


def pooled_features(d, cfg):
    """Local axes are the columns of res_frame."""
    p, r, seq = d["points"], d["res_xyz"], d["seq"]
    p = torch.unique(p[torch.isfinite(p).all(1)], dim=0)
    groups = ("AVLIM", "FYW", "G", "P", "STNQ", "KRH", "DE", "C")
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    idx = [next(i for i, g in enumerate(groups) if aa in g) for aa in alphabet]
    aa = F.one_hot(d["res_type"].new_tensor(idx)[d["res_type"]], 8).to(r.dtype)
    if p.numel() == 0:
        return r.new_zeros(len(r), 3 + seq.size(1) + 8)
    dist = torch.cdist(r, p, compute_mode="donot_use_mm_for_euclid_dist")
    owner = dist.argmin(0)
    mask = (dist <= cfg["pool_radius"]).to(r.dtype)
    count = mask.sum(-1, keepdim=True).clamp_min(1)
    if cfg["pool_center"] == "centroid":
        center = mask @ p / count
    elif cfg["pool_center"] == "residue":
        center = r
    else:
        raise ValueError("pool_center must be centroid or residue")
    local = (p[None] - center[:, None]) @ d["res_frame"]
    pos = (mask[..., None] * local).sum(1) / count
    return torch.cat((pos, mask @ seq[owner] / count, mask @ aa[owner] / count), dim=1)


def fixed_graph(d, cfg):
    """Compute fixed neighborhoods once. Return indices in [residue, surface, ligand] order."""
    r, s = d["res_xyz"], d["surf_xyz"]
    nr, ns = len(r), len(s)
    dist = torch.cdist(r, r, compute_mode="donot_use_mm_for_euclid_dist")
    rr = ((dist < cfg["residue_cut"]) & (dist > 0)).nonzero()
    ss_dist = torch.cdist(s, s, compute_mode="donot_use_mm_for_euclid_dist")
    ss_dist.fill_diagonal_(torch.inf)
    idx = ss_dist.topk(min(cfg["surface_neighbors"], ns - 1), largest=False).indices
    ss = torch.stack((torch.arange(ns)[:, None].expand_as(idx), idx), 2).reshape(-1, 2) + nr
    ll = torch.cat((d["bonds"], d["bonds"].flip(1))) + nr + ns
    # r -> s assignment broadcasts residue context to the surface before s -> ligand.
    rs_dist = torch.cdist(s, r, compute_mode="donot_use_mm_for_euclid_dist")
    sr = torch.stack((torch.arange(ns) + nr, rs_dist.argmin(1)), 1)
    return {"pool": pooled_features(d, cfg), "intra": (rr, ss, ll, sr), "sr_dist": rs_dist}
