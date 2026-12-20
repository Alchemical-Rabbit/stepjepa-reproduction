"""Training objectives (Eq. 1 and Sec. 2.2 / A.1)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

PAD = -100


def jepa_loss(zhat: torch.Tensor, z: torch.Tensor, step_mask: torch.Tensor) -> torch.Tensor:
    """L_JEPA = 1/(T K d) sum ||zhat - sg(z)||^2 over valid steps."""
    tgt = z.detach().float()
    pred = zhat.float()
    err = (pred - tgt).pow(2).mean(-1)  # [B,S,K]
    m = step_mask[:, :, None].float()
    denom = m.sum() * z.shape[2]
    return (err * m).sum() / denom.clamp(min=1.0)


def sigreg_loss(v: torch.Tensor, dirs: torch.Tensor, xi: torch.Tensor,
                wq: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Epps-Pulley characteristic-function regulariser (Sec. 2.2, SIGReg form).

    v: [N,d] embeddings, dirs: [Du,d] fixed random unit directions,
    xi: [G] quadrature nodes on [-4,4], wq: [G] quadrature weights.
    """
    v = v.float()
    if mask is not None:
        v = v[mask]
    if v.shape[0] < 2:
        return v.sum() * 0.0
    a = v @ dirs.t()  # [N,Du]
    ang = xi[:, None, None] * a[None, :, :]  # [G,N,Du]
    mc = ang.cos().mean(1)
    ms = ang.sin().mean(1)
    gauss = torch.exp(-xi.pow(2) / 2)[:, None]
    diff = (mc - gauss).pow(2) + ms.pow(2)
    return (wq[:, None] * gauss * diff).sum(0).mean()


def canvas_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """logits [N,L,V] predicting targets [N,L] (PAD ignored)."""
    V = logits.shape[-1]
    return F.cross_entropy(logits.reshape(-1, V).float(), targets.reshape(-1), ignore_index=PAD)


def halting_bce(p_done: torch.Tensor, n_steps: torch.Tensor, S: int) -> torch.Tensor:
    """y_done = 1[t == T]; steps indexed 1..S-1."""
    B = p_done.shape[0]
    t = torch.arange(1, S, device=p_done.device)[None]
    valid = t <= n_steps[:, None]
    y = (t == n_steps[:, None]).float()
    p = p_done[:, 1:].float().clamp(1e-6, 1 - 1e-6)
    loss = F.binary_cross_entropy(p, y, reduction="none")
    return (loss * valid).sum() / valid.sum().clamp(min=1)


def make_sigreg_constants(d: int, Du: int, G: int, device, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    u = torch.randn(Du, d, generator=g)
    u = u / u.norm(dim=-1, keepdim=True)
    xi = torch.linspace(-4, 4, G)
    dx = (xi[-1] - xi[0]) / (G - 1)
    wq = torch.full((G,), float(dx))
    wq[0] = wq[-1] = float(dx) / 2
    return u.to(device), xi.to(device), wq.to(device)
