"""Direct test of H1: are StepJEPA's predicted latents query-independent?

Constructs matched twins -- identical rule set, identical fact, identical gold
step chain, only the queried concept differs (flipping True/False) -- and measures
  * cosine similarity of the predicted latent trajectories,
  * whether the model's answer actually flips,
  * answer accuracy with the prompt fully hidden from the readout.

If the latents are (near-)identical while the gold answers differ, the latent
chain provably cannot carry the answer, and any correct answer must be routed
from the prompt through the readout.

Usage: python -m stepjepa.probe_query_independence --run runs/pq_canonical_s0
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import Config
from .model import StepJEPA
from .data import common as C
from .data import prontoqa as PQ
from .train import build_data


def make_twins(n, depth, seed=777):
    """Same ontology + fact + rule order; only the queried concept changes."""
    rng = random.Random(seed)
    pairs = []
    for _ in range(n):
        chain = rng.sample(PQ.CONCEPTS, depth + 1)
        rules = [(chain[i], chain[i + 1]) for i in range(depth)]
        pool = [c for c in PQ.CONCEPTS if c not in set(chain)]
        rng.shuffle(pool)
        distractors = [(chain[rng.randrange(depth + 1)], pool[i]) for i in range(2)]
        all_rules = rules + distractors
        rng.shuffle(all_rules)
        name = rng.choice(PQ.NAMES)
        rule_text = " ".join(f"Every {a} is a {b}." for a, b in all_rules)
        head = f"{rule_text} {name} is a {chain[0]}."
        steps = [f"{name} is a {chain[i]}." for i in range(1, depth + 1)]
        pos = PQ.Problem(f"{head} Q: {name} is a {chain[-1]}. A:", steps, "True", depth)
        neg = PQ.Problem(f"{head} Q: {name} is a {distractors[0][1]}. A:", steps, "False", depth)
        pairs.append((pos, neg))
    return pairs


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="last.pt")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    rd = Path(args.run)
    cfg = Config.load(str(rd / "config.json"))
    dev = torch.device(args.device)
    model = StepJEPA(cfg.backbone, cfg.stepjepa).to(dev)
    ck = torch.load(rd / args.ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eos_id = C.get_tokenizer().eos_token_id
    model.eval()
    tk = C.get_tokenizer()

    pairs = make_twins(args.n, cfg.data.depth)
    flat = [p for pr in pairs for p in pr]
    sp = C.tokenize_problems(flat, cfg.stepjepa.L_s, cfg.stepjepa.L_a)

    cos_all, flips, acc_full, acc_hidden = [], 0, 0, 0
    for s in range(0, len(flat), 64):
        idx = list(range(s, min(s + 64, len(flat))))
        b = C.collate(sp, idx).to(dev)
        z = model.encode(b)
        delta = torch.zeros(b.B, dtype=torch.long, device=dev)  # no jitter: clean comparison
        zh, _, _ = model.predict_refined(b, z, delta, use_dropout=False)
        lat = torch.cat([z[:, :1], zh[:, 1:]], dim=1)
        lg_full = model.readout(b, lat, delta, p_drop=0.0)
        lg_hid = model.readout(b, lat, delta, p_drop=1.0)
        pf = lg_full.argmax(-1)
        ph = lg_hid.argmax(-1)
        for j, gi in enumerate(idx):
            L = int(b.answer_len[j])
            gold = sp.answers_text[gi]
            tf = tk.decode(pf[j, :L].tolist(), skip_special_tokens=True).strip()
            th = tk.decode(ph[j, :L].tolist(), skip_special_tokens=True).strip()
            acc_full += int(tf.lower().startswith(gold.lower()))
            acc_hidden += int(th.lower().startswith(gold.lower()))
        for k in range(0, len(idx), 2):
            a, c = idx[k], idx[k + 1]
            ja, jc = k, k + 1
            va = zh[ja, 1:int(b.n_steps[ja]) + 1].reshape(-1)
            vc = zh[jc, 1:int(b.n_steps[jc]) + 1].reshape(-1)
            cos_all.append(float(F.cosine_similarity(va[None], vc[None]).item()))
            ta = tk.decode(pf[ja, :int(b.answer_len[ja])].tolist(), skip_special_tokens=True).strip()
            tc = tk.decode(pf[jc, :int(b.answer_len[jc])].tolist(), skip_special_tokens=True).strip()
            flips += int(ta.lower() != tc.lower())

    n_pairs = len(cos_all)
    res = {
        "run": str(rd), "ckpt": args.ckpt, "epoch": ck.get("epoch"),
        "n_pairs": n_pairs,
        "matched_pair_pred_latent_cos_mean": sum(cos_all) / n_pairs,
        "matched_pair_pred_latent_cos_min": min(cos_all),
        "frac_pairs_cos_gt_0.99": sum(c > 0.99 for c in cos_all) / n_pairs,
        "frac_pairs_answer_flips": flips / n_pairs,
        "acc_prompt_visible": 100.0 * acc_full / len(flat),
        "acc_prompt_hidden": 100.0 * acc_hidden / len(flat),
    }
    (rd / "query_independence.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
