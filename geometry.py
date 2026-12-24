"""Rigid motions and internal rotations. Row-vector coordinates in the receptor frame."""

import torch
import torch.nn.functional as F


def rotation(w):
    """SO(3) exponential map, w = axis times angle in radians."""
    x, y, z = w.unbind(-1)
    zero = x * 0
    skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(-1, 3, 3)
    return torch.matrix_exp(skew)


def apply_motion(x, translation, rotvec, torsion, axes, mask):
    """Rotate one side of each bond, recenter, then apply a rigid update."""
    center = x.mean(1, keepdim=True)
    for k, (a, b) in enumerate(axes.tolist()):
        base = x[:, a : a + 1]
        axis = F.normalize(x[:, b] - x[:, a], dim=-1)
        r = rotation(axis * torsion[:, k : k + 1])
        turned = (x - base) @ r.transpose(-1, -2) + base
        x = torch.where(mask[k, :, None], turned, x)
    return (
        (x - x.mean(1, keepdim=True)) @ rotation(rotvec).transpose(-1, -2)
        + center
        + translation[:, None]
    )


def rmsd(x, reference, permutations):
    """Min over supplied full atom mappings. No ligand-only rigid fit."""
    diff = x[:, None] - reference[permutations][None]
    return diff.square().sum(-1).mean(-1).amin(1).sqrt()


def random_rotations(n, dtype):
    # Normalize random quaternions uniformly on S^3.
    q = F.normalize(torch.randn(n, 4, dtype=dtype), dim=-1)
    w, x, y, z = q.unbind(1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        1,
    ).view(-1, 3, 3)


def initial_poses(data, n, scale):
    """Only a ligand conformer and known pocket center enter initialization."""
    x = data["lig_xyz"].expand(n, -1, -1)
    x = (x - x.mean(1, keepdim=True)) @ random_rotations(n, x.dtype)
    t = data["center"] + torch.randn(n, 3, dtype=x.dtype) * scale
    tor = (torch.rand(n, len(data["torsions"]), dtype=x.dtype) * 2 - 1) * torch.pi
    return apply_motion(x, t, torch.zeros_like(t), tor, data["torsions"], data["rotate_mask"])
