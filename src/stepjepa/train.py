"""Training / evaluation driver for the independent StepJEPA reproduction.

Usage:
  python -m stepjepa.train --preset prontoqa --run-name p0 --set train.seed=0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from .config import Config, prontoqa_scratch, igsm_scratch
from .model import StepJEPA, Batch
from .losses import make_sigreg_constants
from .objectives import stepjepa_loss, text_loss
from .data import common as C
from .data import prontoqa as PQ

PRESETS = {"prontoqa": prontoqa_scratch, "igsm": igsm_scratch}


def build_data(cfg: Config):
    d = cfg.data
    if d.task == "prontoqa":
        splits = PQ.generate_dataset(d.data_seed, d.n_train, d.n_val, d.n_test, d.depth,
                                     s0_mode=d.s0_mode)
    else:
        from .data import igsm
        depths = tuple(int(x) for x in d.train_depths.split(","))
        splits = igsm.generate_dataset(d.data_seed, d.n_train, d.n_val, d.n_test,
                                       train_depths=depths, n_decoy=d.n_decoy)
    out = {}
    for name, probs in splits.items():
        out[name] = C.tokenize_problems(probs, cfg.stepjepa.L_s, cfg.stepjepa.L_a)
    return out


def lr_at(step, total, cfg):
    t = cfg.train
    if step < t.warmup_steps:
        return t.lr * (step + 1) / max(1, t.warmup_steps)
    p = (step - t.warmup_steps) / max(1, total - t.warmup_steps)
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return t.lr * (t.min_lr_frac + (1 - t.min_lr_frac) * cos)


@torch.no_grad()
def evaluate(model, split, cfg, device, max_n=None, force_steps=None, t_max=24):
    model.eval()
    tk = C.get_tokenizer()
    n = len(split) if max_n is None else min(max_n, len(split))
    bs = 64
    correct = 0
    steps_hist = {}
    nfe_total = 0
    dec_exact = 0
    dec_total = 0
    preds_out = []
    for s in range(0, n, bs):
        idx = list(range(s, min(s + bs, n)))
        b = C.collate(split, idx).to(device)
        if cfg.method in ("cot", "direct"):
            words, nfe, full = generate_text(model, split, idx, cfg.method, device=device)
            steps_taken = torch.zeros(len(idx), dtype=torch.long, device=device)
            gold = [split.answers_text[i] for i in idx]
            for j, gi in enumerate(idx):
                ok = words[j].lower() == gold[j].lower()
                correct += int(ok)
                # chain fidelity: did it emit every gold step verbatim, in order?
                chain = split.steps_text[gi][1:]
                chain_ok = all(s.strip() in full[j] for s in chain)
                preds_out.append({"gold": gold[j], "pred": words[j], "ok": ok,
                                  "steps": 0, "gen": full[j], "chain_ok": chain_ok})
            nfe_total += nfe * len(idx)
            continue
        if cfg.method in ("codi", "simcot"):
            ans, nfe = model.generate(b.prompt, b.prompt_len, int(b.answer_len.max()))
            steps_taken = torch.zeros(b.B, dtype=torch.long, device=device)
            gold = [split.answers_text[i] for i in idx]
            for j in range(b.B):
                L = int(b.answer_len[j])
                got = tk.decode(ans[j, :L].tolist(), skip_special_tokens=True).strip()
                ok = got.lower().startswith(gold[j].lower())
                correct += int(ok)
                preds_out.append({"gold": gold[j], "pred": got, "ok": ok, "steps": 0})
            nfe_total += nfe * b.B
            continue
        ans, steps_taken, nfe = model.generate(b, t_max=t_max, force_steps=force_steps)
        gold = [split.answers_text[i] for i in idx]
        for i in range(b.B):
            L = int(b.answer_len[i])
            got = tk.decode(ans[i, :L].tolist(), skip_special_tokens=True).strip()
            ok = got.lower().startswith(gold[i].lower())
            correct += int(ok)
            preds_out.append({"gold": gold[i], "pred": got, "ok": ok,
                              "steps": int(steps_taken[i])})
            k = int(steps_taken[i])
            steps_hist[k] = steps_hist.get(k, 0) + 1
        nfe_total += nfe * b.B
        if cfg.method not in ("cot", "direct"):
            de, dt = step_decoding_accuracy(model, b, split, idx, tk, device)
            dec_exact += de
            dec_total += dt
    model.train()
    return {
        "acc": 100.0 * correct / n,
        "n": n,
        "steps_hist": steps_hist,
        "nfe": nfe_total / n,
        "step_dec_acc": 100.0 * dec_exact / max(1, dec_total),
        "preds": preds_out,
    }


@torch.no_grad()
def step_decoding_accuracy(model, b, split, idx, tk, device):
    """Verbatim reconstruction of predicted latents D(zhat_t) vs gold step text."""
    z = model.encode(b)
    delta = model._jitter(b.B, device)
    zhat, p_done, _ = model.predict_refined(b, z, delta, use_dropout=False)
    S = b.S
    exact = tot = 0
    for t in range(1, S):
        sel = (b.n_steps >= t).nonzero(as_tuple=True)[0]
        if sel.numel() == 0:
            continue
        lat = zhat[sel, t]
        ids = b.steps[sel, t]
        lens = b.step_len[sel, t]
        logits = model.decode(lat, ids, lens, b.prompt_len[sel], delta[sel])
        got = logits.argmax(-1)
        for j in range(sel.numel()):
            gi = int(idx[sel[j]])
            gold_text = split.steps_text[gi][t]
            n = int(lens[j])
            text = tk.decode(got[j, :n].tolist(), skip_special_tokens=True).strip()
            exact += int(text == gold_text.strip())
            tot += 1
    return exact, tot


def packed_batch(split, idx, method):
    if method == "cot":
        # Explicit CoT must supervise the STEP tokens as well as the answer;
        # supervising only the answer leaves generation of the chain untrained.
        ids, lens = split.cot[idx], split.cot_len[idx]
        sup = split.prompt_len[idx]
    else:
        ids, lens = split.direct[idx], split.direct_len[idx]
        sup = split.direct_ans_start[idx]
    m = int(lens.max())
    return ids[:, :m], lens, sup


@torch.no_grad()
def generate_text(model, split, idx, method: str, device=None, max_new=96):
    """Greedy autoregressive continuation for the text baselines; the answer is
    the final word of the continuation."""
    tk = C.get_tokenizer()
    dev = device or split.prompt.device
    plen = split.prompt_len[idx].to(dev)
    B = len(idx)
    P = int(plen.max())
    # left-pad so every prompt ends at the same index and generation is contiguous
    prompt = torch.zeros((B, P), dtype=torch.long, device=dev)
    for j in range(B):
        n = int(plen[j])
        prompt[j, P - n:] = split.prompt[idx[j], :n].to(dev)
    left = (P - plen)[:, None]
    pos_prompt = (torch.arange(P, device=dev)[None] - left).clamp(min=0)
    valid_prompt = torch.arange(P, device=dev)[None] >= left
    eos = tk.eos_token_id
    gen = torch.full((B, max_new), eos, dtype=torch.long, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    nfe = 0
    for i in range(max_new):
        cur = torch.cat([prompt, gen[:, :i]], dim=1) if i else prompt
        if i:
            pos = torch.cat([pos_prompt, plen[:, None] + torch.arange(i, device=dev)[None]], dim=1)
            valid = torch.cat([valid_prompt, torch.ones(B, i, dtype=torch.bool, device=dev)], dim=1)
        else:
            pos, valid = pos_prompt, valid_prompt
        L = cur.shape[1]
        ii = torch.arange(L, device=dev)
        mask = ((ii[None, :] <= ii[:, None])[None] & valid[:, None, :])[:, None]
        h = model.backbone.forward(cur, pos, mask, use_dropout=False)
        nxt = model.backbone.logits(h[:, -1]).argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, eos), nxt)
        gen[:, i] = nxt
        done = done | (nxt == eos)
        nfe += 1
        if bool(done.all()):
            break
    out = []
    full = []
    for j in range(B):
        toks = gen[j].tolist()
        if eos in toks:
            toks = toks[:toks.index(eos)]
        text = tk.decode(toks, skip_special_tokens=True).strip()
        full.append(text)
        words = text.replace(".", " ").split()
        out.append(words[-1] if words else "")
    return out, nfe, full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="prontoqa")
    ap.add_argument("--config", default=None)
    ap.add_argument("--run-name", default="run")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--eval-only", default=None)
    args = ap.parse_args()

    cfg = Config.load(args.config) if args.config else PRESETS[args.preset]()
    ov = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        ov[k] = v
    cfg.override(ov)
    cfg.run_name = args.run_name
    out_dir = Path(cfg.out_dir) / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(str(out_dir / "config.json"))

    torch.manual_seed(cfg.train.seed)
    device = torch.device(cfg.train.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.train.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data = build_data(cfg)
    train_split = data["train"]
    if cfg.method in ("codi", "simcot"):
        from .baselines import CODI
        model = CODI(cfg.backbone, n_latent=6, w_distill=1.0,
                     step_decoder=(cfg.method == "simcot")).to(device)
    else:
        model = StepJEPA(cfg.backbone, cfg.stepjepa).to(device)
    model.eos_id = C.get_tokenizer().eos_token_id
    n_non = model.backbone.n_non_embedding()
    n_tot = sum(p.numel() for p in model.parameters())
    print(f"[params] non-embedding={n_non/1e6:.2f}M total={n_tot/1e6:.2f}M", flush=True)

    sig_consts = make_sigreg_constants(cfg.backbone.d_model, cfg.stepjepa.sigreg_dirs,
                                       cfg.stepjepa.sigreg_grid, device)
    if cfg.train.wd_scope == "matrices":
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            if p.ndim < 2 or "embed" in n or "norm" in n or "ln" in n or "roles" in n \
                    or "pool_q" in n or "draft_u" in n or "halt_w" in n:
                no_decay.append(p)
            else:
                decay.append(p)
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.train.wd},
                                 {"params": no_decay, "weight_decay": 0.0}],
                                lr=cfg.train.lr, betas=(0.9, cfg.train.beta2))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                                weight_decay=cfg.train.wd, betas=(0.9, cfg.train.beta2))
    accum = max(1, cfg.train.batch_size // cfg.train.micro_batch)
    steps_per_epoch = math.ceil(len(train_split) / cfg.train.batch_size)
    total_steps = steps_per_epoch * cfg.train.epochs
    log_path = out_dir / "metrics.jsonl"
    logf = open(log_path, "a")
    gstep = 0
    t0 = time.time()
    best_val = -1.0
    history = []

    for epoch in range(cfg.train.epochs):
        model.train()
        perm = torch.randperm(len(train_split)).tolist()
        ep_terms = {}
        nb = 0
        for s in range(0, len(perm), cfg.train.micro_batch):
            idx = perm[s:s + cfg.train.micro_batch]
            ramp = min(1.0, (gstep + 1) / max(1, cfg.stepjepa.ramp_steps))
            if cfg.method in ("cot", "direct"):
                ids, lens, sup = packed_batch(train_split, idx, cfg.method)
                pb = (ids.to(device), lens.to(device), sup.to(device))
                loss, terms = text_loss(model, pb, cfg.method)
            elif cfg.method in ("codi", "simcot"):
                b = C.collate(train_split, idx).to(device)
                loss, terms = model.forward_train(
                    b.prompt, b.prompt_len, train_split.cot[idx].to(device),
                    train_split.cot_len[idx].to(device),
                    train_split.cot_ans_start[idx].to(device),
                    b.answer, b.answer_len, b.steps, b.step_len)
            else:
                b = C.collate(train_split, idx).to(device)
                out = model.forward_train(b)
                loss, terms = stepjepa_loss(model, b, out, cfg, sig_consts, ramp)
            (loss / accum).backward()
            for k, v in terms.items():
                ep_terms[k] = ep_terms.get(k, 0.0) + v
            nb += 1
            if (s // cfg.train.micro_batch + 1) % accum == 0 or s + cfg.train.micro_batch >= len(perm):
                for g in opt.param_groups:
                    g["lr"] = lr_at(gstep, total_steps, cfg)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1
        ep_terms = {k: v / max(1, nb) for k, v in ep_terms.items()}
        rec = {"epoch": epoch, "step": gstep, "train": ep_terms,
               "lr": lr_at(gstep, total_steps, cfg), "wall_s": time.time() - t0}
        if (epoch + 1) % cfg.train.eval_every == 0 or epoch == cfg.train.epochs - 1:
            va = evaluate(model, data["val"], cfg, device, max_n=200)
            te = evaluate(model, data["test"], cfg, device)
            rec["val_acc"] = va["acc"]
            rec["test_acc"] = te["acc"]
            rec["test_nfe"] = te["nfe"]
            rec["test_step_dec"] = te["step_dec_acc"]
            rec["test_steps_hist"] = te["steps_hist"]
            for extra in ("test8", "test10"):
                if extra in data:
                    ex = evaluate(model, data[extra], cfg, device, max_n=300, t_max=16)
                    rec[f"{extra}_acc"] = ex["acc"]
                    rec[f"{extra}_steps_hist"] = ex["steps_hist"]
            history.append({"epoch": epoch, "val": va["acc"], "test": te["acc"]})
            if va["acc"] > best_val:
                best_val = va["acc"]
                torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(),
                            "epoch": epoch}, out_dir / "best.pt")
            with open(out_dir / "test_preds.json", "w") as f:
                json.dump(te["preds"], f)
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        print(f"[ep {epoch:3d}] loss={ep_terms.get('total',0):.4f} "
              f"val={rec.get('val_acc',float('nan')):.2f} test={rec.get('test_acc',float('nan')):.2f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(), "epoch": cfg.train.epochs - 1},
               out_dir / "last.pt")
    summary = {"run": cfg.run_name, "method": cfg.method, "seed": cfg.train.seed,
               "best_val": best_val, "final_test": history[-1]["test"] if history else None,
               "peak_test": max((h["test"] for h in history), default=None),
               "history": history, "params_non_emb": n_non, "params_total": n_tot,
               "wall_s": time.time() - t0}
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logf.close()
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
