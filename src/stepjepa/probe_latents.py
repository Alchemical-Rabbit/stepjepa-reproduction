"""Mechanistic diagnostic: do StepJEPA's latents carry the answer at all?

Hypothesis H1 (ours, not the paper's): on ProntoQA the encoded step targets z_t
are *query-independent* -- the gold forward chain is identical for a True and a
False item built on the same ontology.  L_JEPA pulls zhat toward those targets,
so the latent prefix cannot determine True/False; the readout must read the query
out of the prompt.  That would explain the paper's p_drop inverted-U as an
information-routing effect rather than a regularisation effect.

Measurements
  1. linear probe: latent prefix -> True/False (no prompt access)
  2. matched-pair latent distance: same chain, different queried concept
  3. readout accuracy with the prompt fully masked at test time (p_drop=1)
  4. step-decoding fidelity of predicted latents

Usage: python -m stepjepa.probe_latents --run runs/pq_canonical_s0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import Config
from .model import StepJEPA
from .data import common as C
from .train import build_data


@torch.no_grad()
def collect(model, split, cfg, device, n=800):
    model.eval()
    zs, zh, ys, prompts = [], [], [], []
    for s in range(0, min(n, len(split)), 64):
        idx = list(range(s, min(s + 64, n, len(split))))
        b = C.collate(split, idx).to(device)
        z = model.encode(b)
        delta = model._jitter(b.B, device)
        zhat, _, _ = model.predict_refined(b, z, delta, use_dropout=False)
        zs.append(z.reshape(b.B, -1).float().cpu())
        zh.append(zhat.reshape(b.B, -1).float().cpu())
        ys += [1.0 if split.answers_text[i] == "True" else 0.0 for i in idx]
        prompts += [split.prompts_text[i] for i in idx]
    return (torch.cat(zs), torch.cat(zh), torch.tensor(ys), prompts)


def ridge_probe(X, y, lam=1e-2):
    """Closed-form ridge classification; report train/test accuracy on a split."""
    n = X.shape[0]
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(n, generator=g)
    tr, te = perm[: n // 2], perm[n // 2:]
    Xtr = torch.cat([X[tr], torch.ones(len(tr), 1)], 1).double()
    Xte = torch.cat([X[te], torch.ones(len(te), 1)], 1).double()
    ytr, yte = y[tr].double(), y[te].double()
    A = Xtr.T @ Xtr + lam * torch.eye(Xtr.shape[1], dtype=torch.float64)
    w = torch.linalg.solve(A, Xtr.T @ ytr)
    acc_tr = ((Xtr @ w > 0.5).double() == ytr).double().mean().item()
    acc_te = ((Xte @ w > 0.5).double() == yte).double().mean().item()
    return 100 * acc_tr, 100 * acc_te


@torch.no_grad()
def readout_no_prompt(model, split, cfg, device, n=400):
    """Test-time ablation: hide the whole prompt from the answer query."""
    model.eval()
    correct = 0
    tot = 0
    tk = C.get_tokenizer()
    for s in range(0, min(n, len(split)), 64):
        idx = list(range(s, min(s + 64, n, len(split))))
        b = C.collate(split, idx).to(device)
        z = model.encode(b)
        delta = model._jitter(b.B, device)
        zhat, _, _ = model.predict_refined(b, z, delta, use_dropout=False)
        lat = torch.cat([z[:, :1], zhat[:, 1:]], dim=1)
        logits = model.readout(b, lat, delta, p_drop=1.0)
        got = logits.argmax(-1)
        for j, gi in enumerate(idx):
            L = int(b.answer_len[j])
            text = tk.decode(got[j, :L].tolist(), skip_special_tokens=True).strip()
            correct += int(text.lower().startswith(split.answers_text[gi].lower()))
            tot += 1
    return 100.0 * correct / max(1, tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    rd = Path(args.run)
    cfg = Config.load(str(rd / "config.json"))
    device = torch.device(args.device)
    data = build_data(cfg)
    model = StepJEPA(cfg.backbone, cfg.stepjepa).to(device)
    ck = torch.load(rd / args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eos_id = C.get_tokenizer().eos_token_id

    Z, ZH, y, prompts = collect(model, data["test"], cfg, device, args.n)
    res = {"run": str(rd), "ckpt": args.ckpt, "epoch": ck.get("epoch"), "n": len(y)}
    res["probe_gold_latent_train"], res["probe_gold_latent_test"] = ridge_probe(Z, y)
    res["probe_pred_latent_train"], res["probe_pred_latent_test"] = ridge_probe(ZH, y)
    # prompt-only probe baseline: bag of prompt token ids
    res["readout_acc_prompt_hidden"] = readout_no_prompt(model, data["test"], cfg, device)

    # matched pairs: same rule chain + fact, different queried concept
    def chain_key(p):
        return p.split(" Q: ")[0]

    groups = {}
    for i, p in enumerate(prompts):
        groups.setdefault(chain_key(p), []).append(i)
    pairs = [(v[0], v[1]) for v in groups.values() if len(v) > 1
             and y[v[0]] != y[v[1]]]
    res["n_matched_pairs"] = len(pairs)
    if pairs:
        a = torch.tensor([p[0] for p in pairs])
        bb = torch.tensor([p[1] for p in pairs])
        za, zb = ZH[a], ZH[bb]
        cos = torch.nn.functional.cosine_similarity(za, zb, dim=-1)
        res["matched_pair_latent_cos_mean"] = float(cos.mean())
        res["matched_pair_latent_cos_min"] = float(cos.min())
        # how often does the model give the same answer for both?
        res["matched_pair_identical_latent_frac"] = float((cos > 0.999).float().mean())
    out = rd / "latent_probe.json"
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
