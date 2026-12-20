"""Loss assembly for StepJEPA and the matched text baselines."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .losses import jepa_loss, sigreg_loss, canvas_ce, halting_bce, PAD
from .data.common import shift_ce_targets, canvas_targets


def step_mask(n_steps, S, device):
    t = torch.arange(S, device=device)[None]
    return t <= n_steps[:, None]  # includes s_0


def pred_mask(n_steps, S, device):
    t = torch.arange(S, device=device)[None]
    return (t >= 1) & (t <= n_steps[:, None])


def stepjepa_loss(model, b, out, cfg, sig_consts, ramp: float):
    sc = cfg.stepjepa
    B, S = b.B, b.S
    dev = b.prompt.device
    z = out["z"]
    sm = step_mask(b.n_steps, S, dev)
    pm = pred_mask(b.n_steps, S, dev)
    dirs, xi, wq = sig_consts

    terms = {}
    rec_tgt = canvas_targets(b.steps.reshape(B * S, -1), b.step_len.reshape(B * S))
    terms["rec"] = canvas_ce(out["rec_logits"], rec_tgt)
    terms["sig_z"] = sigreg_loss(z.reshape(-1, z.shape[-1]), dirs, xi, wq,
                                 sm.repeat_interleave(sc.K, dim=1).reshape(-1))

    ans_tgt = canvas_targets(b.answer, b.answer_len)
    pdec_tgt = canvas_targets(b.steps[:, 1:].reshape(B * (S - 1), -1),
                              b.step_len[:, 1:].reshape(B * (S - 1)))

    n_pass = len(out["passes"])
    j_sum, s_sum, d_sum, a_sum, p_sum = 0.0, 0.0, 0.0, 0.0, 0.0
    # Our causal control: keep the JEPA loss magnitude but destroy its transition
    # semantics by permuting the targets.  If JEPA matters because it teaches
    # step-to-step dynamics, this must hurt; if it only regularises, it will not.
    j_target = z
    if sc.jepa_shuffle == "step":
        perm = torch.argsort(torch.rand(B, S, device=dev), dim=1)
        j_target = torch.gather(z, 1, perm[:, :, None, None].expand_as(z))
    elif sc.jepa_shuffle == "batch":
        perm = torch.randperm(B, device=dev)
        j_target = z[perm]
    for (zhat, p_done, inter, pdec_logits, ans_logits) in out["passes"]:
        if sc.jepa_on:
            j_sum = j_sum + jepa_loss(zhat[:, 1:], j_target[:, 1:], pm[:, 1:])
        if sc.sigreg_on_pred:
            s_sum = s_sum + sigreg_loss(zhat.reshape(-1, z.shape[-1]), dirs, xi, wq,
                                        sm.repeat_interleave(sc.K, dim=1).reshape(-1))
        d_sum = d_sum + halting_bce(p_done, b.n_steps, S)
        a_sum = a_sum + canvas_ce(ans_logits, ans_tgt)
        p_sum = p_sum + canvas_ce(pdec_logits, pdec_tgt)
        if sc.w_ref > 0:
            for zi in inter:
                j_sum = j_sum + sc.w_ref * jepa_loss(zi[:, 1:], z[:, 1:], pm[:, 1:])
    terms["jepa"] = j_sum / n_pass
    terms["sig_p"] = s_sum / n_pass
    terms["done"] = d_sum / n_pass
    terms["ans"] = a_sum / n_pass
    terms["pdec"] = p_sum / n_pass

    total = (ramp * sc.lambda_J * terms["jepa"]
             + sc.w_sigreg * (terms["sig_z"] + terms["sig_p"])
             + sc.w_dec * (terms["rec"] + terms["pdec"])
             + terms["done"] + terms["ans"])

    if sc.w_cot > 0 and "cot" in out:
        logits, ids, valid, P, body = out["cot"]
        # logits[:, j] predicts ids[:, j+1]; supervise the continuation only
        keep = torch.arange(ids.shape[1], device=dev)[None] >= P
        tgt = ids.masked_fill(~(keep & valid), PAD)
        terms["cot"] = canvas_ce(logits[:, :-1], tgt[:, 1:])
        total = total + sc.w_cot * terms["cot"]
    terms["total"] = total
    return total, {k: float(v.detach()) if torch.is_tensor(v) else float(v)
                   for k, v in terms.items()}


def text_loss(model, b, method: str):
    """Explicit CoT / Direct Answer: plain teacher-forced causal LM on a packed
    [prompt | steps | answer] (or [prompt | answer]) sequence.  No role embeddings:
    these are standard fine-tuning baselines, not StepJEPA variants."""
    ids, lens, sup_start = b
    L = ids.shape[1]
    dev = ids.device
    pos = torch.arange(L, device=dev)[None].expand(ids.shape[0], L)
    valid = torch.arange(L, device=dev)[None] < lens[:, None]
    idx = torch.arange(L, device=dev)
    mask = ((idx[None, :] <= idx[:, None])[None] & valid[:, None, :])[:, None]
    h = model.backbone.forward(ids, pos, mask, use_dropout=True)
    logits = model.backbone.logits(h)
    tgt = ids.clone()
    keep = torch.arange(L, device=dev)[None] >= sup_start[:, None]
    tgt = tgt.masked_fill(~(keep & valid), PAD)
    loss = canvas_ce(logits[:, :-1], tgt[:, 1:])
    return loss, {"total": float(loss.detach())}
