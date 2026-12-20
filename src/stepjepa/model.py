"""StepJEPA: step-level joint-embedding prediction over a single causal backbone.

Independent implementation from arXiv 2611.40377v1 (Sec. 2.2, Appendix A.1,
Algorithm 1).  No author code was consulted.

Roles (all the same f_theta, distinguished by role embedding + mask + positions):
  E  encoder   : prompt + step text -> K pooled latent slots per step (targets z)
  P  predictor : prompt + committed latents + K private draft slots -> zhat, p_done
  D  decoder   : K latent slots + step text -> reconstruct that step
  R  readout   : prompt + predicted latents -> answer tokens
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import Backbone, layer_norm_free
from .config import BackboneCfg, StepJEPACfg

PAD = -100


@dataclass
class Batch:
    prompt: torch.Tensor  # [B,P]
    prompt_len: torch.Tensor  # [B]
    steps: torch.Tensor  # [B,S,Ls]  S = T_max+1, index 0 is s_0
    step_len: torch.Tensor  # [B,S]
    n_steps: torch.Tensor  # [B]  T (number of reasoning steps, excluding s_0)
    answer: torch.Tensor  # [B,La]
    answer_len: torch.Tensor  # [B]

    def to(self, device):
        return Batch(*(t.to(device) for t in (
            self.prompt, self.prompt_len, self.steps, self.step_len,
            self.n_steps, self.answer, self.answer_len)))

    @property
    def B(self):
        return self.prompt.shape[0]

    @property
    def S(self):
        return self.steps.shape[1]


def _ar(L, device):
    return torch.arange(L, device=device)


def _prompt_causal(valid, idx):
    return (idx[None, :] <= idx[:, None])[None] & valid[:, None, :] & valid[:, :, None]


class StepJEPA(nn.Module):
    def __init__(self, bcfg: BackboneCfg, scfg: StepJEPACfg):
        super().__init__()
        self.bcfg, self.scfg = bcfg, scfg
        self.backbone = Backbone(bcfg)
        d, K = bcfg.d_model, scfg.K
        self.W_in = nn.Linear(d, d, bias=False)
        self.W_out = nn.Linear(d, d, bias=False)
        self.pool_q = nn.Parameter(torch.randn(K, d) * 0.02)
        self.draft_u = nn.Parameter(torch.randn(K, d) * 0.02)
        self.halt_w = nn.Linear(d, 1)
        # role embeddings (Sec. 2.2)
        self.roles = nn.ParameterDict({
            name: nn.Parameter(torch.zeros(d))
            for name in ("prob", "step", "lat", "draft", "ans", "canv")
        })
        for p in self.roles.values():
            nn.init.normal_(p, std=0.02)
        nn.init.eye_(self.W_in.weight)
        nn.init.eye_(self.W_out.weight)

    # ---------------- helpers ----------------
    def _latent_base(self, prompt_len, t, delta):
        """Position of slot 0 of latent step t.  compact vs shared (Sec. 2.3)."""
        if self.scfg.latent_pos == "shared":
            return prompt_len + delta
        return prompt_len + t * self.scfg.K

    def _jitter(self, B, device):
        J = self.scfg.J
        if J <= 0:
            return torch.zeros(B, dtype=torch.long, device=device)
        return torch.randint(0, J + 1, (B,), device=device)

    # ---------------- E: encoder ----------------
    def encode(self, b: Batch):
        """One fused pass over prompt + all step texts (block-diagonal, no dropout)."""
        B, P = b.prompt.shape
        S, Ls = b.steps.shape[1], b.steps.shape[2]
        L = P + S * Ls
        dev = b.prompt.device
        ids = torch.cat([b.prompt, b.steps.reshape(B, S * Ls)], dim=1)
        blk = torch.full((B, L), -1, dtype=torch.long, device=dev)
        body = _ar(S * Ls, dev) // Ls
        blk[:, P:] = body[None].expand(B, -1)
        valid = torch.cat([
            _ar(P, dev)[None] < b.prompt_len[:, None],
            (_ar(S * Ls, dev)[None] % Ls) < b.step_len.repeat_interleave(Ls, dim=1),
        ], dim=1)
        # positions: prompt 0..len-1; each step block restarts at prompt_len
        pos = torch.zeros((B, L), dtype=torch.long, device=dev)
        pos[:, :P] = _ar(P, dev)[None].clamp(max=int(P - 1))
        step_pos = b.prompt_len[:, None] + (_ar(S * Ls, dev)[None] % Ls)
        pos[:, P:] = step_pos
        pos = pos.clamp(max=self.bcfg.max_pos - 1)

        idx = _ar(L, dev)
        causal = (idx[None, :] <= idx[:, None])[None]
        is_prompt = blk < 0
        m_prompt = causal & is_prompt[:, None, :] & is_prompt[:, :, None] & valid[:, None, :]
        sees_prompt = valid & is_prompt
        own = (blk[:, :, None] == blk[:, None, :]) & (blk[:, :, None] >= 0) & causal
        m_body = (sees_prompt[:, None, :] | own) & (~is_prompt)[:, :, None] & valid[:, None, :]
        mask = (m_prompt | m_body)[:, None]

        e = self.backbone.embed_tokens(ids, pos)
        e = e + torch.where(is_prompt[:, :, None], self.roles["prob"], self.roles["step"])
        h = self.backbone.forward_embeds(e, pos, mask, use_dropout=False)

        # attention pooling per step (parameter-free LN)
        hs = h[:, P:].reshape(B, S, Ls, -1)
        scores = torch.einsum("bsld,kd->bskl", hs.float(), self.pool_q.float()) / (hs.shape[-1] ** 0.5)
        step_valid = (_ar(Ls, dev)[None, None, :] < b.step_len[:, :, None])
        empty = b.step_len == 0  # padded step slots (variable-depth tasks)
        scores = scores.masked_fill(~step_valid[:, :, None, :], float("-inf"))
        scores = torch.where(empty[:, :, None, None], torch.zeros_like(scores), scores)
        alpha = scores.softmax(-1)
        alpha = torch.where(empty[:, :, None, None], torch.zeros_like(alpha), alpha)
        z = torch.einsum("bskl,bsld->bskd", alpha, hs.float())
        z = layer_norm_free(z).to(h.dtype)
        return z  # [B,S,K,d]

    # ---------------- P: predictor ----------------
    def predict(self, b: Batch, prefix: torch.Tensor, delta: torch.Tensor,
                draft_init: Optional[torch.Tensor] = None, use_dropout: bool = True):
        """Parallel-in-time predictor.

        prefix: [B,S,K,d] committed latents; step t is predicted from prefix[:, :t].
        Returns zhat [B,S,K,d] (index t>=1 valid) and p_done [B,S].
        """
        B, P = b.prompt.shape
        S, K, d = prefix.shape[1], self.scfg.K, self.bcfg.d_model
        dev = b.prompt.device
        n_comm = S  # committed slots for steps 0..S-1 (only < t are visible)
        L = P + n_comm * K + S * K
        ids = torch.zeros((B, L), dtype=torch.long, device=dev)
        ids[:, :P] = b.prompt
        pos = torch.zeros((B, L), dtype=torch.long, device=dev)
        pos[:, :P] = _ar(P, dev)[None]
        # segment layout: 0 prompt, 1 committed, 2 draft
        seg = torch.zeros((B, L), dtype=torch.long, device=dev)
        sidx = torch.zeros((B, L), dtype=torch.long, device=dev)
        c0 = P
        d0 = P + n_comm * K
        seg[:, c0:d0] = 1
        seg[:, d0:] = 2
        sidx[:, c0:d0] = _ar(n_comm * K, dev)[None] // K
        sidx[:, d0:] = _ar(S * K, dev)[None] // K
        valid = torch.ones((B, L), dtype=torch.bool, device=dev)
        valid[:, :P] = _ar(P, dev)[None] < b.prompt_len[:, None]
        step_ok = _ar(S, dev)[None] <= b.n_steps[:, None]  # steps 0..T exist
        valid[:, c0:d0] = step_ok.repeat_interleave(K, dim=1)
        valid[:, d0:] = step_ok.repeat_interleave(K, dim=1)

        for t in range(S):
            base = self._latent_base(b.prompt_len, t, delta)
            slot_pos = base[:, None] + _ar(K, dev)[None, :]
            pos[:, c0 + t * K: c0 + (t + 1) * K] = slot_pos
            pos[:, d0 + t * K: d0 + (t + 1) * K] = slot_pos
        pos = pos.clamp(max=self.bcfg.max_pos - 1)

        idx = _ar(L, dev)
        causal = (idx[None, :] <= idx[:, None])[None]
        kp = valid & (seg == 0)
        kc = valid & (seg == 1)
        kd = valid & (seg == 2)
        qp, qc, qd = (seg == 0), (seg == 1), (seg == 2)
        # prompt rows
        m = causal & qp[:, :, None] & kp[:, None, :]
        # committed rows: prompt + committed blocks with idx <= own (full inside block)
        le = sidx[:, None, :] <= sidx[:, :, None]
        same = sidx[:, None, :] == sidx[:, :, None]
        m = m | (qc[:, :, None] & kp[:, None, :])
        m = m | (qc[:, :, None] & kc[:, None, :] & (le | same))
        # draft rows: prompt + committed blocks with idx < own + own draft block
        lt = sidx[:, None, :] < sidx[:, :, None]
        m = m | (qd[:, :, None] & kp[:, None, :])
        m = m | (qd[:, :, None] & kc[:, None, :] & lt)
        m = m | (qd[:, :, None] & kd[:, None, :] & same)
        mask = m[:, None]

        # embeddings
        e = self.backbone.embed_tokens(ids, pos)
        e[:, :P] = e[:, :P] + self.roles["prob"]
        comm = self.W_in(prefix) + self.roles["lat"]
        e[:, c0:d0] = comm.reshape(B, n_comm * K, d)
        if draft_init is None:
            draft = self.draft_u[None, None].expand(B, S, K, d).reshape(B, S * K, d) + self.roles["draft"]
        else:
            draft = self.W_in(draft_init.reshape(B, S * K, d)) + self.roles["draft"]
        e[:, d0:] = draft

        h = self.backbone.forward_embeds(e, pos, mask, use_dropout=use_dropout)
        hd = h[:, d0:].reshape(B, S, K, d)
        zhat = layer_norm_free(self.W_out(hd))
        p_done = torch.sigmoid(self.halt_w(hd.mean(2).float()).squeeze(-1))
        return zhat, p_done

    def predict_refined(self, b: Batch, prefix: torch.Tensor, delta: torch.Tensor,
                        use_dropout: bool = True):
        """M weight-tied inner drafting passes (Sec. 2.2 P)."""
        zhat = None
        inter = []
        for m in range(self.scfg.M):
            zhat, p_done = self.predict(b, prefix, delta, draft_init=zhat, use_dropout=use_dropout)
            if m < self.scfg.M - 1:
                inter.append(zhat)
        return zhat, p_done, inter

    # ---------------- D: step decoder ----------------
    def decode(self, lat: torch.Tensor, step_ids: torch.Tensor, step_len: torch.Tensor,
               prompt_len: torch.Tensor, delta: torch.Tensor):
        """lat [N,K,d]; step_ids [N,Ls].  Returns logits [N,Ls,V]."""
        N, K, d = lat.shape
        Ls = step_ids.shape[1]
        dev = lat.device
        L = K + Ls
        pos = torch.zeros((N, L), dtype=torch.long, device=dev)
        base = prompt_len + delta
        pos[:, :K] = base[:, None] + _ar(K, dev)[None]
        pos[:, K:] = (base + K)[:, None] + _ar(Ls, dev)[None]
        pos = pos.clamp(max=self.bcfg.max_pos - 1)
        idx = _ar(L, dev)
        causal = idx[None, :] <= idx[:, None]
        both_lat = (idx[:, None] < K) & (idx[None, :] < K)
        valid = torch.ones((N, L), dtype=torch.bool, device=dev)
        valid[:, K:] = _ar(Ls, dev)[None] < step_len[:, None]
        # a query must still attend to something: keep self
        mask = ((causal | both_lat)[None] & valid[:, None, :])
        mask = mask | torch.eye(L, dtype=torch.bool, device=dev)[None]
        mask = mask[:, None]
        canv_role = self.roles["canv"] if self.scfg.sep_canv_role else self.roles["step"]
        e = torch.cat([self.W_in(lat) + self.roles["lat"],
                       self.backbone.embed_tokens(step_ids, pos[:, K:]) + canv_role], dim=1)
        h = self.backbone.forward_embeds(e, pos, mask, use_dropout=True)
        return self.backbone.logits(h[:, K - 1: K - 1 + Ls])

    # ---------------- R: answer readout ----------------
    def readout(self, b: Batch, lat: torch.Tensor, delta: torch.Tensor,
                p_drop: float = 0.0, answer_override: Optional[torch.Tensor] = None):
        B, P = b.prompt.shape
        S, K, d = lat.shape[1], self.scfg.K, self.bcfg.d_model
        La = b.answer.shape[1]
        dev = b.prompt.device
        L = P + S * K + La
        ids = torch.zeros((B, L), dtype=torch.long, device=dev)
        ids[:, :P] = b.prompt
        ans = b.answer if answer_override is None else answer_override
        ids[:, P + S * K:] = ans
        pos = torch.zeros((B, L), dtype=torch.long, device=dev)
        pos[:, :P] = _ar(P, dev)[None]
        for t in range(S):
            base = self._latent_base(b.prompt_len, t, delta)
            pos[:, P + t * K: P + (t + 1) * K] = base[:, None] + _ar(K, dev)[None]
        if self.scfg.latent_pos == "shared":
            ans_base = b.prompt_len + delta + K
        else:
            ans_base = b.prompt_len + S * K
        pos[:, P + S * K:] = ans_base[:, None] + _ar(La, dev)[None]
        pos = pos.clamp(max=self.bcfg.max_pos - 1)

        seg = torch.zeros((B, L), dtype=torch.long, device=dev)
        seg[:, P:P + S * K] = 1
        seg[:, P + S * K:] = 2
        sidx = torch.zeros((B, L), dtype=torch.long, device=dev)
        sidx[:, P:P + S * K] = _ar(S * K, dev)[None] // K
        valid = torch.ones((B, L), dtype=torch.bool, device=dev)
        valid[:, :P] = _ar(P, dev)[None] < b.prompt_len[:, None]
        # latent prefix is [z_0, zhat_1 .. zhat_T]: blocks 0..T inclusive are real
        step_ok = _ar(S, dev)[None] <= b.n_steps[:, None]
        valid[:, P:P + S * K] = step_ok.repeat_interleave(K, dim=1)
        valid[:, P + S * K:] = _ar(La, dev)[None] < b.answer_len[:, None]

        idx = _ar(L, dev)
        causal = (idx[None, :] <= idx[:, None])[None]
        kp, kl, ka = (seg == 0) & valid, (seg == 1) & valid, (seg == 2) & valid
        qp, ql, qa = seg == 0, seg == 1, seg == 2
        le = sidx[:, None, :] <= sidx[:, :, None]
        # Readout problem-dropout masks prompt keys *inside the readout*, i.e. for
        # every non-prompt query.  Masking only the answer queries would let the
        # latent positions re-read the prompt and relay it, defeating the purpose
        # (and contradicting the paper's p_drop=1.0 "query lost" collapse).
        keep_p = kp
        if p_drop > 0:
            drop = torch.rand((B, P), device=dev) < p_drop
            keep_p = kp.clone()
            keep_p[:, :P] = keep_p[:, :P] & ~drop
        m = causal & qp[:, :, None] & kp[:, None, :]
        m = m | (ql[:, :, None] & keep_p[:, None, :])
        m = m | (ql[:, :, None] & kl[:, None, :] & le)
        m = m | (qa[:, :, None] & keep_p[:, None, :])
        m = m | (qa[:, :, None] & kl[:, None, :])
        m = m | (qa[:, :, None] & ka[:, None, :] & causal)
        mask = m[:, None]

        e = self.backbone.embed_tokens(ids, pos)
        e[:, :P] = e[:, :P] + self.roles["prob"]
        e[:, P:P + S * K] = (self.W_in(lat) + self.roles["lat"]).reshape(B, S * K, d)
        e[:, P + S * K:] = e[:, P + S * K:] + self.roles["ans"]
        h = self.backbone.forward_embeds(e, pos, mask, use_dropout=True)
        return self.backbone.logits(h[:, P + S * K - 1: P + S * K - 1 + La])

    # ---------------- auxiliary explicit CoT ----------------
    def cot_logits(self, b: Batch):
        B, P = b.prompt.shape
        S, Ls = b.S, b.steps.shape[2]
        La = b.answer.shape[1]
        dev = b.prompt.device
        body = b.steps[:, 1:].reshape(B, (S - 1) * Ls)
        ids = torch.cat([b.prompt, body, b.answer], dim=1)
        L = ids.shape[1]
        pos = torch.zeros((B, L), dtype=torch.long, device=dev)
        pos[:, :P] = _ar(P, dev)[None]
        pos[:, P:P + body.shape[1]] = b.prompt_len[:, None] + _ar(body.shape[1], dev)[None]
        pos[:, P + body.shape[1]:] = (b.prompt_len + body.shape[1])[:, None] + _ar(La, dev)[None]
        pos = pos.clamp(max=self.bcfg.max_pos - 1)
        idx = _ar(L, dev)
        valid = torch.cat([
            _ar(P, dev)[None] < b.prompt_len[:, None],
            (_ar((S - 1) * Ls, dev)[None] % Ls) < b.step_len[:, 1:].repeat_interleave(Ls, dim=1),
            _ar(La, dev)[None] < b.answer_len[:, None],
        ], dim=1)
        mask = ((idx[None, :] <= idx[:, None])[None] & valid[:, None, :])[:, None]
        e = self.backbone.embed_tokens(ids, pos)
        is_p = idx < P
        is_a = idx >= P + body.shape[1]
        role = torch.where(is_p[:, None], self.roles["prob"],
                           torch.where(is_a[:, None], self.roles["ans"], self.roles["step"]))
        e = e + role[None]
        h = self.backbone.forward_embeds(e, pos, mask, use_dropout=True)
        return self.backbone.logits(h), ids, valid, P, body.shape[1]

    # ---------------- full training forward ----------------
    def forward_train(self, b: Batch):
        cfg = self.scfg
        B, S = b.B, b.S
        dev = b.prompt.device
        z = self.encode(b)  # [B,S,K,d] targets (no dropout)
        delta = self._jitter(B, dev)

        pass_outputs = []
        prefix = z
        for s in range(cfg.S_ro):
            if s > 0 and cfg.detach_rollout:
                prefix = prefix.detach()
            zhat, p_done, inter = self.predict_refined(b, prefix, delta)
            # Algorithm 1 line 10: D and R are run for every pass's predictions.
            pred_in = zhat[:, 1:].reshape(B * (S - 1), cfg.K, -1)
            if cfg.detach_decoder:
                pred_in = pred_in.detach()
            pdec = self.decode(
                pred_in, b.steps[:, 1:].reshape(B * (S - 1), -1),
                b.step_len[:, 1:].reshape(B * (S - 1)),
                b.prompt_len[:, None].expand(B, S - 1).reshape(B * (S - 1)),
                delta[:, None].expand(B, S - 1).reshape(B * (S - 1)),
            )
            lat = torch.cat([z[:, :1], zhat[:, 1:]], dim=1)
            if cfg.alpha_g > 0:
                use_gold = torch.rand(B, device=dev) < cfg.alpha_g
                lat = torch.where(use_gold[:, None, None, None], z, lat)
            if cfg.detach_readout:
                lat = lat.detach()
            ans_logits = self.readout(b, lat, delta, p_drop=cfg.p_drop)
            pass_outputs.append((zhat, p_done, inter, pdec, ans_logits))
            prefix = torch.cat([z[:, :1], zhat[:, 1:]], dim=1)

        out = {"z": z, "passes": pass_outputs, "delta": delta}

        # decoder on gold steps (all S), once
        step_ids = b.steps.reshape(B * S, -1)
        step_len = b.step_len.reshape(B * S)
        plen = b.prompt_len[:, None].expand(B, S).reshape(B * S)
        dl = delta[:, None].expand(B, S).reshape(B * S)
        gold_in = z.reshape(B * S, cfg.K, -1)
        if cfg.detach_decoder:
            gold_in = gold_in.detach()
        out["rec_logits"] = self.decode(gold_in, step_ids, step_len, plen, dl)

        if cfg.w_cot > 0:
            out["cot"] = self.cot_logits(b)
        return out

    # ---------------- adaptive inference ----------------
    @torch.no_grad()
    def generate(self, b: Batch, t_max: int = 24, threshold: Optional[float] = None,
                 force_steps: Optional[int] = None):
        """Algorithm 1 lines 11-17.  Returns answer ids, steps taken, nfe."""
        cfg = self.scfg
        threshold = cfg.halt_threshold if threshold is None else threshold
        B, P = b.prompt.shape
        dev = b.prompt.device
        K, d = cfg.K, self.bcfg.d_model
        z = self.encode(b)
        H = z[:, :1]  # [B,1,K,d]
        delta = self._jitter(B, dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        steps_taken = torch.zeros(B, dtype=torch.long, device=dev)
        nfe_pred = 0
        for t in range(1, t_max + 1):
            cur = self._seq_view(b, H, t)
            zhat = None
            for m in range(cfg.M):
                zhat, p_done = self._predict_single(cur, H, delta, zhat)
                nfe_pred += 1
            H = torch.cat([H, zhat[:, -1:]], dim=1)
            active = ~done
            steps_taken = torch.where(active, torch.full_like(steps_taken, t), steps_taken)
            done = done | (p_done[:, -1] > threshold)
            if force_steps is None and bool(done.all()):
                break
        if force_steps is not None:
            steps_taken = torch.full_like(steps_taken, force_steps)
        ans, n_ans = self._readout_generate(b, H, delta)
        return ans, steps_taken, 1 + nfe_pred + n_ans

    def _seq_view(self, b: Batch, H: torch.Tensor, t: int):
        """A Batch view whose step count matches the current latent history."""
        nb = Batch(b.prompt, b.prompt_len, b.steps, b.step_len,
                   torch.full_like(b.n_steps, t), b.answer, b.answer_len)
        return nb

    def _predict_single(self, b: Batch, H: torch.Tensor, delta, draft_init):
        """Predict step t = H.shape[1] from committed history H (length t)."""
        n = H.shape[1]
        pad = torch.zeros_like(H[:, :1])
        prefix = torch.cat([H, pad], dim=1)  # committed 0..n-1 plus unused slot n
        nb = Batch(b.prompt, b.prompt_len, b.steps[:, :n + 1], b.step_len[:, :n + 1],
                   torch.full_like(b.n_steps, n), b.answer, b.answer_len)
        if draft_init is not None:
            di = torch.cat([torch.zeros_like(prefix[:, :-1]), draft_init[:, -1:]], dim=1)
        else:
            di = None
        zhat, p_done = self.predict(nb, prefix, delta, draft_init=di)
        return zhat, p_done

    @torch.no_grad()
    def _readout_generate(self, b: Batch, H: torch.Tensor, delta, max_new: Optional[int] = None):
        La = b.answer.shape[1] if max_new is None else max_new
        B = b.B
        dev = b.prompt.device
        ans = torch.zeros((B, La), dtype=torch.long, device=dev)
        ans_len = torch.zeros(B, dtype=torch.long, device=dev)
        eos = getattr(self, "eos_id", None)
        finished = torch.zeros(B, dtype=torch.bool, device=dev)
        for i in range(La):
            nb = Batch(b.prompt, b.prompt_len, b.steps, b.step_len,
                       torch.full_like(b.n_steps, H.shape[1]), ans, ans_len.clamp(min=1))
            logits = self.readout(nb, H, delta, p_drop=0.0)
            nxt = logits[:, i].argmax(-1)
            ans[:, i] = nxt
            ans_len = torch.where(finished, ans_len, torch.full_like(ans_len, i + 1))
            if eos is not None:
                finished = finished | (nxt == eos)
            if bool(finished.all()):
                break
        return ans, La
