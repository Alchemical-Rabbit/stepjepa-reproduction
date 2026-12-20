"""Matched latent baselines: CODI and SIM-CoT.

Implemented from the descriptions in arXiv 2611.40377 (Sec. 5, Appendix D) and the
cited method papers' abstracts as quoted there -- not from any author code.

CODI: one backbone, two jointly-trained tasks.  Teacher = explicit CoT text with
standard CE.  Student = a fixed budget of continuous thoughts (last hidden state
fed back as the next input embedding, Coconut-style) with CE on the answer only.
Self-distillation aligns the hidden state that predicts the first answer token
(L1).  SIM-CoT = CODI + a shared-backbone step-text decoder (L_CODI + L_step).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import Backbone, layer_norm_free
from .config import BackboneCfg
from .losses import canvas_ce, PAD
from .data.common import canvas_targets


class CODI(nn.Module):
    def __init__(self, bcfg: BackboneCfg, n_latent: int = 6, w_distill: float = 1.0,
                 step_decoder: bool = False, w_step: float = 1.0):
        super().__init__()
        self.backbone = Backbone(bcfg)
        self.n_latent = n_latent
        self.w_distill = w_distill
        self.step_decoder = step_decoder
        self.w_step = w_step
        self.lat_in = nn.Linear(bcfg.d_model, bcfg.d_model, bias=False)
        nn.init.eye_(self.lat_in.weight)

    def _causal(self, valid):
        L = valid.shape[1]
        ii = torch.arange(L, device=valid.device)
        return ((ii[None, :] <= ii[:, None])[None] & valid[:, None, :])[:, None]

    def forward_train(self, prompt, plen, cot, cot_len, cot_ans_start,
                      answer, alen, steps=None, step_len=None):
        B, P = prompt.shape
        dev = prompt.device
        d = self.backbone.cfg.d_model
        NL, La = self.n_latent, answer.shape[1]

        # ---- teacher: explicit CoT, standard CE ----
        Lc = cot.shape[1]
        pos_t = torch.arange(Lc, device=dev)[None].expand(B, Lc)
        valid_t = torch.arange(Lc, device=dev)[None] < cot_len[:, None]
        ht = self.backbone(cot, pos_t, self._causal(valid_t), use_dropout=True)
        lt = self.backbone.logits(ht)
        tgt = cot.clone().masked_fill(~valid_t, PAD)
        keep = torch.arange(Lc, device=dev)[None] >= plen[:, None]
        tgt = tgt.masked_fill(~keep, PAD)
        loss_t = canvas_ce(lt[:, :-1], tgt[:, 1:])
        h_teacher = ht[torch.arange(B, device=dev), cot_ans_start - 1]

        # ---- student: continuous thoughts, Coconut-style feedback ----
        valid_p = torch.arange(P, device=dev)[None] < plen[:, None]
        pos_p = torch.arange(P, device=dev)[None].expand(B, P)
        e_p = self.backbone.embed_tokens(prompt, pos_p)
        lat_emb = []
        cur_e, cur_pos, cur_valid = e_p, pos_p, valid_p
        for k in range(NL):
            h = self.backbone.forward_embeds(cur_e, cur_pos, self._causal(cur_valid),
                                             use_dropout=True)
            last = h[torch.arange(B, device=dev), plen - 1 + k]
            nk = self.lat_in(last)
            lat_emb.append(nk)
            cur_e = torch.cat([cur_e, nk[:, None]], dim=1)
            cur_pos = torch.cat([cur_pos, (plen + k)[:, None]], dim=1)
            cur_valid = torch.cat([cur_valid, torch.ones(B, 1, dtype=torch.bool, device=dev)], dim=1)
        # append answer tokens
        pos_a = (plen + NL)[:, None] + torch.arange(La, device=dev)[None]
        e_a = self.backbone.embed_tokens(answer, pos_a)
        full_e = torch.cat([cur_e, e_a], dim=1)
        full_pos = torch.cat([cur_pos, pos_a], dim=1)
        valid_a = torch.arange(La, device=dev)[None] < alen[:, None]
        full_valid = torch.cat([cur_valid, valid_a], dim=1)
        hs = self.backbone.forward_embeds(full_e, full_pos, self._causal(full_valid),
                                          use_dropout=True)
        ls = self.backbone.logits(hs[:, P + NL - 1: P + NL - 1 + La])
        loss_s = canvas_ce(ls, canvas_targets(answer, alen))
        h_student = hs[torch.arange(B, device=dev), plen + NL - 1]
        loss_d = F.l1_loss(h_student.float(), h_teacher.detach().float())

        total = loss_t + loss_s + self.w_distill * loss_d
        terms = {"cot_ce": float(loss_t.detach()), "ans": float(loss_s.detach()),
                 "distill": float(loss_d.detach())}

        if self.step_decoder and steps is not None:
            S = steps.shape[1]
            lat = torch.stack(lat_emb[:S - 1], dim=1)  # [B,S-1,d]
            terms["step"] = self._decode_steps(lat, steps[:, 1:], step_len[:, 1:], plen)
            total = total + self.w_step * terms["step"]
        terms["total"] = float(total.detach())
        return total, terms

    def _decode_steps(self, lat, step_ids, step_len, plen):
        B, T, d = lat.shape
        Ls = step_ids.shape[2]
        flat = lat.reshape(B * T, d)
        sid = step_ids.reshape(B * T, Ls)
        slen = step_len.reshape(B * T)
        pl = plen[:, None].expand(B, T).reshape(B * T)
        N, L = flat.shape[0], 1 + Ls
        dev = flat.device
        pos = torch.cat([pl[:, None], (pl + 1)[:, None] + torch.arange(Ls, device=dev)[None]], dim=1)
        valid = torch.ones((N, L), dtype=torch.bool, device=dev)
        valid[:, 1:] = torch.arange(Ls, device=dev)[None] < slen[:, None]
        e = torch.cat([self.lat_in(flat)[:, None], self.backbone.embed_tokens(sid, pos[:, 1:])], dim=1)
        h = self.backbone.forward_embeds(e, pos, self._causal(valid), use_dropout=True)
        lg = self.backbone.logits(h[:, :Ls])
        return canvas_ce(lg, canvas_targets(sid, slen))

    @torch.no_grad()
    def generate(self, prompt, plen, answer_len, max_new=None):
        B, P = prompt.shape
        dev = prompt.device
        NL = self.n_latent
        La = answer_len if max_new is None else max_new
        valid_p = torch.arange(P, device=dev)[None] < plen[:, None]
        pos_p = torch.arange(P, device=dev)[None].expand(B, P)
        cur_e = self.backbone.embed_tokens(prompt, pos_p)
        cur_pos, cur_valid = pos_p, valid_p
        for k in range(NL):
            h = self.backbone.forward_embeds(cur_e, cur_pos, self._causal(cur_valid),
                                             use_dropout=False)
            last = h[torch.arange(B, device=dev), plen - 1 + k]
            nk = self.lat_in(last)
            cur_e = torch.cat([cur_e, nk[:, None]], dim=1)
            cur_pos = torch.cat([cur_pos, (plen + k)[:, None]], dim=1)
            cur_valid = torch.cat([cur_valid, torch.ones(B, 1, dtype=torch.bool, device=dev)], dim=1)
        out = torch.zeros((B, La), dtype=torch.long, device=dev)
        eos = getattr(self, "eos_id", None)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        for i in range(La):
            e_a = self.backbone.embed_tokens(out[:, :i], (plen + NL)[:, None] + torch.arange(i, device=dev)[None]) if i else None
            fe = torch.cat([cur_e, e_a], dim=1) if i else cur_e
            fp = torch.cat([cur_pos, (plen + NL)[:, None] + torch.arange(i, device=dev)[None]], dim=1) if i else cur_pos
            fv = torch.cat([cur_valid, torch.ones(B, i, dtype=torch.bool, device=dev)], dim=1) if i else cur_valid
            h = self.backbone.forward_embeds(fe, fp, self._causal(fv), use_dropout=False)
            nxt = self.backbone.logits(h[torch.arange(B, device=dev), plen + NL + i - 1]).argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, eos if eos is not None else 0), nxt)
            out[:, i] = nxt
            if eos is not None:
                done = done | (nxt == eos)
            if bool(done.all()):
                break
        return out, NL + La
