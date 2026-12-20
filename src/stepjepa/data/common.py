"""Tokenisation and batching shared by every method."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

PAD = -100
_TOK = None


def get_tokenizer(cache_dir: str = "data/tokenizer"):
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        os.makedirs(cache_dir, exist_ok=True)
        try:
            tk = AutoTokenizer.from_pretrained(cache_dir)
        except Exception:
            tk = AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
            tk.save_pretrained(cache_dir)
        _TOK = tk
    return _TOK


@dataclass
class TensorSplit:
    prompt: torch.Tensor
    prompt_len: torch.Tensor
    steps: torch.Tensor
    step_len: torch.Tensor
    n_steps: torch.Tensor
    answer: torch.Tensor
    answer_len: torch.Tensor
    answers_text: list[str]
    prompts_text: list[str]
    steps_text: list[list[str]]
    cot: torch.Tensor = None  # packed [prompt|steps|answer] for text baselines
    cot_len: torch.Tensor = None
    cot_ans_start: torch.Tensor = None
    direct: torch.Tensor = None  # packed [prompt|answer]
    direct_len: torch.Tensor = None
    direct_ans_start: torch.Tensor = None

    def __len__(self):
        return self.prompt.shape[0]

    def index(self, idx):
        from ..model import Batch
        return Batch(self.prompt[idx], self.prompt_len[idx], self.steps[idx],
                     self.step_len[idx], self.n_steps[idx], self.answer[idx],
                     self.answer_len[idx])

    def texts(self, idx):
        return [self.answers_text[i] for i in idx]


def _pad(seqs, width, pad_id=0):
    out = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    lens = torch.zeros(len(seqs), dtype=torch.long)
    for i, s in enumerate(seqs):
        s = s[:width]
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        lens[i] = len(s)
    return out, lens


def tokenize_problems(problems, L_s: int, L_a: int, max_prompt: int = 320,
                      cache_dir: str = "data/tokenizer") -> TensorSplit:
    tk = get_tokenizer(cache_dir)
    eos = tk.eos_token_id
    bos = tk.bos_token_id
    prompts, steps, answers = [], [], []
    for p in problems:
        pid = [bos] + tk.encode(p.prompt, add_special_tokens=False)
        prompts.append(pid[:max_prompt])
        s0 = tk.encode(p.s0, add_special_tokens=False) + [eos]
        st = [s0] + [tk.encode(s, add_special_tokens=False) + [eos] for s in p.steps]
        steps.append(st)
        answers.append(tk.encode(p.answer, add_special_tokens=False) + [eos])
    P = max(len(x) for x in prompts)
    prompt, prompt_len = _pad(prompts, P)
    S = max(len(x) for x in steps)
    n_steps = torch.tensor([len(st) - 1 for st in steps], dtype=torch.long)
    # pad the step axis for examples with fewer steps (variable-depth tasks)
    steps = [st + [[] for _ in range(S - len(st))] for st in steps]
    flat = [s for st in steps for s in st]
    st_pad, st_len = _pad(flat, L_s)
    steps_t = st_pad.view(len(steps), S, L_s)
    step_len = st_len.view(len(steps), S)
    answer, answer_len = _pad(answers, L_a)
    # packed sequences for the text baselines (no inter-step padding).
    # Strip each step's trailing EOS: keeping it would terminate greedy generation
    # after the first step, so only the final answer carries EOS.
    cots, directs, ca, da = [], [], [], []
    for i, p in enumerate(problems):
        body = [t for s in steps[i][1:] for t in s[:-1]]
        c = prompts[i] + body + answers[i]
        cots.append(c)
        ca.append(len(prompts[i]) + len(body))
        d = prompts[i] + answers[i]
        directs.append(d)
        da.append(len(prompts[i]))
    cot, cot_len = _pad(cots, max(len(x) for x in cots))
    direct, direct_len = _pad(directs, max(len(x) for x in directs))
    return TensorSplit(prompt, prompt_len, steps_t, step_len, n_steps, answer, answer_len,
                       [p.answer for p in problems], [p.prompt for p in problems],
                       [[p.s0] + p.steps for p in problems],
                       cot, cot_len, torch.tensor(ca), direct, direct_len, torch.tensor(da))


def collate(split: TensorSplit, idx):
    from ..model import Batch
    prompt = split.prompt[idx]
    plen = split.prompt_len[idx]
    steps = split.steps[idx]
    slen = split.step_len[idx]
    ans = split.answer[idx]
    alen = split.answer_len[idx]
    # Canvases are upper bounds; trim to what this batch actually uses.  Every
    # mask is built from the length tensors, so this is purely an efficiency win.
    pm = int(plen.max())
    sm = int(slen.max())
    am = int(alen.max())
    return Batch(prompt[:, :pm], plen, steps[:, :, :sm], slen, split.n_steps[idx],
                 ans[:, :am], alen)


def shift_ce_targets(ids: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    """Next-token targets inside a canvas; PAD elsewhere."""
    tgt = torch.full_like(ids, PAD)
    L = ids.shape[-1]
    for i in range(ids.shape[0]):
        n = int(lens[i])
        if n > 1:
            tgt[i, :n - 1] = ids[i, 1:n]
    return tgt


def canvas_targets(ids: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    """Targets for canvases whose logits are already next-token aligned
    (decoder / readout prepend the latent slots, so logits[:, j] predicts ids[:, j])."""
    tgt = ids.clone()
    L = ids.shape[-1]
    tgt = tgt.masked_fill(torch.arange(L, device=ids.device)[None] >= lens[:, None], PAD)
    return tgt
