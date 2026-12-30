"""Scalar and vector message passing for the single-complex CPU workflow."""

import math
import torch
from torch import nn
import torch.nn.functional as F


def mlp(inp, hidden, out):
    return nn.Sequential(nn.Linear(inp, hidden), nn.SiLU(), nn.Linear(hidden, out))


def sigma_at(t, cfg):
    lo = t.new_tensor(cfg["sigma_min"])
    hi = t.new_tensor(cfg["sigma_max"])
    return lo * (hi / lo) ** t[:, None]


def vecmix(layer, v):
    return layer(v.transpose(-1, -2)).transpose(-1, -2)


class MessageBlock(nn.Module):
    """Cartesian l=0,1 products with Y0 ~ 1 and Y1 ~ unit direction."""

    def __init__(self, c, edge_dim):
        super().__init__()
        self.smix = nn.Linear(c, 2 * c)
        self.vmix = nn.Linear(c, c, bias=False)
        self.weights = mlp(edge_dim, c, 5 * c)
        self.gate = mlp(edge_dim, c, 1)
        self.norm = nn.BatchNorm1d(c)
        self.scalar = mlp(2 * c, 2 * c, c)
        self.scale = nn.Linear(c, c)

    def forward(self, h, v, graph):
        dst, src, u, attrs, kind = graph
        w0, w1, w2, w3, w4 = self.weights(attrs).chunk(5, -1)
        # Only surface -> residue (4) and surface -> ligand (5) edges are gated.
        g = torch.ones_like(w0[:, :1])
        cross = kind >= 4
        g[cross] = self.gate(attrs[cross]).sigmoid()
        a, b = self.smix(h)[src].chunk(2, -1)
        x = vecmix(self.vmix, v)[src]
        scalar = w0 * a + w1 * (x * u).sum(-1)
        vector = (
            (w2 * b)[..., None] * u
            + w3[..., None] * x
            + w4[..., None] * torch.cross(x, u.expand_as(x), dim=-1)
        )
        # Degree scaling depends on topology, not on the learned gate.
        degree = torch.bincount(dst, minlength=len(h)).to(h.dtype).clamp_min(1).rsqrt()[:, None]
        sh = torch.zeros_like(h).index_add_(0, dst, g * scalar) * degree
        sv = torch.zeros_like(v).index_add_(0, dst, g[..., None] * vector) * degree[..., None]
        update = self.norm(sh)
        h = h + self.scalar(torch.cat([update, sv.norm(dim=-1)], -1))
        # Per-node rotation-invariant RMS; train/eval use the same rule.
        sv = sv / (1.0 + sv.square().sum(-1).mean(1, keepdim=True)).sqrt()[..., None]
        v = v + torch.sigmoid(self.scale(update))[..., None] * sv
        return h, v


class SiGSPPrototype(nn.Module):
    """One receptor, B poses, one time per pose. Reference positions never enter forward()."""

    def __init__(self, cfg, seq_dim):
        super().__init__()
        self.cfg = cfg
        c = cfg["width"]
        self.res = nn.Embedding(20, c)
        self.pool_proj = nn.Linear(3 + seq_dim + 8, c, bias=False)
        self.res_proj = nn.Linear(2 * c, c)
        self.surf = nn.Linear(c, c)
        self.atom = nn.Embedding(119, c)
        self.register_buffer("rbf_centers", torch.linspace(0, cfg["rbf_max"], cfg["n_rbf"]))
        self.register_buffer("freq", torch.tensor([1.0, 2.0, 4.0, 8.0]))
        self.layers = nn.ModuleList(
            [MessageBlock(c, cfg["n_rbf"] + 6 + 8) for _ in range(cfg["n_layers"])]
        )
        self.tr_vec = nn.Linear(c, 1, bias=False)
        self.rot_vec = nn.Linear(c, 1, bias=False)
        self.tor_vec = nn.Linear(c, 1, bias=False)
        self.magnitude = mlp(8, c, 2)
        self.rank = mlp(2 * c, c, 1)

    def graph(self, d, fixed, ligand, t):
        cfg = self.cfg
        b = len(ligand)
        r, s = d["res_xyz"], d["surf_xyz"]
        nr, ns, nl = len(r), len(s), ligand.shape[1]
        n = nr + ns + nl
        xyz = torch.cat((r.expand(b, -1, -1), s.expand(b, -1, -1), ligand), dim=1).reshape(-1, 3)
        # Increase the geometric radius with the noise level.
        times = t
        cutoff = cfg["cross_min"] + cfg["cross_span"] * times[:, None, None]
        sr = (fixed["sr_dist"][None] <= cutoff).nonzero()
        ls = torch.cdist(ligand, s.expand(b, -1, -1), compute_mode="donot_use_mm_for_euclid_dist")
        sl = (ls <= cutoff).nonzero()
        offsets = torch.arange(b)[:, None, None] * n
        edges = [(idx[None] + offsets).reshape(-1, 2) for idx in fixed["intra"]]
        edges.append(torch.stack([sr[:, 2], nr + sr[:, 1]], 1) + n * sr[:, 0:1])
        edges.append(torch.stack([nr + ns + sl[:, 1], nr + sl[:, 2]], 1) + n * sl[:, 0:1])
        kind = torch.cat([e.new_full((len(e),), i) for i, e in enumerate(edges)])
        dst, src = torch.cat(edges).T
        delta = xyz[src] - xyz[dst]
        radius = delta.norm(dim=-1, keepdim=True)
        u = (delta / radius.clamp_min(1e-8))[:, None, :]
        gap = self.rbf_centers[1] - self.rbf_centers[0]
        rbf = torch.exp(-0.5 * ((radius - self.rbf_centers) / gap).square())
        phase = math.pi * times[:, None] * self.freq
        cond = torch.cat((phase.sin(), phase.cos()), -1)
        attrs = torch.cat((rbf, F.one_hot(kind, 6).to(xyz), cond[dst // n]), dim=-1)
        return (dst, src, u, attrs, kind), cond

    def forward(self, d, fixed, ligand, t):
        b, nl, _ = ligand.shape
        pool = self.pool_proj(fixed["pool"])
        res = self.res_proj(torch.cat((self.res(d["res_type"]), pool), dim=1))
        surf = self.surf(res[fixed["sr_dist"].argmin(1)])
        base = torch.cat((res, surf, self.atom(d["lig_z"])))
        h = base.repeat(b, 1)
        v = h.new_zeros(*h.shape, 3)
        graph, cond = self.graph(d, fixed, ligand, t)
        for block in self.layers:
            h, v = block(h, v, graph)
        h = h.view(b, -1, h.size(-1))[:, -nl:]
        v = v.view(b, -1, h.size(-1), 3)[:, -nl:]
        arm = ligand - ligand.mean(1, keepdim=True)
        tr_raw = vecmix(self.tr_vec, v).squeeze(-2).mean(1)
        rot_raw = torch.cross(arm, vecmix(self.rot_vec, v).squeeze(-2), dim=-1).mean(1)
        sigmas = sigma_at(t, self.cfg)
        mag = F.softplus(self.magnitude(cond))
        tr = F.normalize(tr_raw, dim=1, eps=1e-8) * mag[:, 0:1] / sigmas[:, 0:1]
        rot = F.normalize(rot_raw, dim=1, eps=1e-8) * mag[:, 1:2] / sigmas[:, 1:2]
        # Project the moment on the oriented bond, using atoms on the rotating side.
        force = vecmix(self.tor_vec, v).squeeze(-2)
        scores = []
        for k, (i, j) in enumerate(d["torsions"].tolist()):
            axis = F.normalize(ligand[:, j] - ligand[:, i], dim=1)
            mask = d["rotate_mask"][k]
            lever = ligand[:, mask] - ligand[:, i : i + 1]
            moment = torch.cross(lever, force[:, mask], dim=-1).sum(1)
            scores.append((moment * axis).sum(1))
        tor = torch.stack(scores, dim=1) / sigmas[:, 2:3] if scores else h.new_zeros(b, 0)
        confidence = self.rank(torch.cat((h.mean(1), v.norm(dim=-1).mean(1)), 1)).squeeze(1)
        return tr, rot, tor, confidence
