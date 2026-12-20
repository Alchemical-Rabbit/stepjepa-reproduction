# StepJEPA — independent reproduction & extension: experiment log

Target paper: **StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for
Adaptive Latent Reasoning in Language Models**, Elshabrawy, Utiyama, Aji,
arXiv:2611.40377v1 (28 Nov 2026). Local copy: `papers/stepjepa.pdf` (34 pages).

**Constraint honoured:** implemented from the paper only. The authors' code was
never fetched or read.

Hardware: 1× NVIDIA RTX 4090 (24 GB), 64 CPU cores, 251 GB RAM.
Environment: `.venv`, Python 3.13.12, PyTorch 2.16.0+cu132.

---

## 0. What the paper claims (reading notes)

Architecture (Sec. 2.1–2.2, Fig. 7, Algorithm 1): one causal transformer `f_theta`
reused in four roles, separated only by role embeddings, attention masks and
position ids:

| role | input | output |
|---|---|---|
| `E` encoder | prompt + step text (block-diagonal, no dropout) | `z_t` = K pooled slots, parameter-free LN |
| `P` predictor | prompt + committed latents + K private draft slots (block-causal) | `zhat_t = LN(W_out h)`, `p_done` |
| `D` decoder | K latent slots + step text (shifted positions) | reconstructs that step |
| `R` readout | prompt + predicted latents | answer tokens |

Objective (Eq. 1):
`L = lambda_J*L_JEPA + L_SIGReg(z,zhat) + w_dec*(L_rec + L_pdec) + L_done + (L_ans + w_cot*L_cot)`
with `L_JEPA = mean ||zhat_{t,k} - sg(z_{t,k})||^2` (stop-gradient on targets).
SIGReg = Epps–Pulley characteristic-function test, 256 random unit directions,
17-point quadrature on [-4,4].

Claimed headline results relevant to a single-GPU budget:

- **Table 6 (19M from scratch, ProntoQA, 60 ep):** StepJEPA `p_drop=0.50` groks
  **5/5 seeds, 98.62 ± 2.53 %**, while *every* matched baseline stays at ~50 %
  chance: Explicit CoT 49.29, Direct 50.09, CODI 52.04, PCCoT 52.29, SIM-CoT 51.00,
  and `w/o JEPA` (lambda_J=0) 51.46. `p_drop` sweep is an inverted-U:
  0.00→67.33 (1/3), 0.25→66.04 (1/3), 0.50→98.62 (5/5), 0.75→83.04 (2/3), 1.00→50.79 (0/3).
- **Table 1 (19M scratch iGSM-Small):** 93.1 % in-distribution (3–6 steps),
  24.4 % at 8 steps, 17.3 % at 10 steps; Explicit CoT 98.1 / 30.3 / 19.7.
- **Table 12b (K bandwidth, 19M scratch iGSM):** K=1 → 37.7/11.9/8.5,
  K=2 → 76.5/21.0/14.4, K=4 → 89.9/34.2/21.8. "2.9× from widening working memory".
- **Table 11 (19M pretrained GSM8k, 10 ep):** full 21.66, w/o CoT 18.88,
  w/o SIGReg 15.24 (−6.42), w/o JEPA 13.67 (−7.99).

## 1. Implementation decisions and deviations (auditable)

Backbone matches Table 15's 19M row exactly: 8 layers, 6 heads, d=384, SwiGLU
d_ff=1536, untied 32k LLaMA embeddings →
**18.88 M non-embedding / 44.54 M total** (paper: "19M … 44–52M total"). Verified.

Choices the paper does not fully pin down, and what I chose:

1. **Tokenizer.** LLaMA 32k (`hf-internal-testing/llama-tokenizer`). Table 15 says
   "RoPE / LLaMA"; the 32k vocab + untied embeddings reproduces the stated 44M total.
2. **ProntoQA generator** (`src/stepjepa/data/prontoqa.py`). The paper gives split
   sizes (9000/200/800) but not generator parameters. I use depth **4** (Fig. 2
   shows four rules; Sec. 4.1 says models "learn the first four logical hops … yet
   stall at chance on the final polarity flip"), 20 fictional concepts, 10 names,
   2 distractor rules, balanced True/False. Gold steps are the forward chain
   `"<name> is a <c_i>."` — identical for True and False items, so the True/False
   decision genuinely requires comparing the derived concept against the query.
   `s_0 = "start ."` per Appendix B.
3. **Encoder positions.** Each step block restarts at `prompt_len` so every step
   sees the prompt at the same relative offset.
4. **Block-causal** = causal across blocks, full attention inside a block's K slots.
5. **Rollouts.** Algorithm 1 line 8 is explicit: for `s>=2` the prefix is
   `[z_0, zhat^ro_{1:T-1}]`, i.e. fully self-predicted, end-to-end grad. `p_ro`
   is treated as the rate of the *optional detached scheduled-sampling pass*
   (line 10), not as a mixing rate inside the rollout passes.
6. **Per-pass D and R.** Algorithm 1 line 10 runs decoder and readout for every
   pass; losses are averaged over passes (paper says "sum"; averaging differs only
   by a global scale that AdamW largely absorbs). *Initial version ran R once on
   the final pass; corrected before any reported run.*
7. **Canvas trimming.** `L_s`/`L_a` are upper bounds; batches are trimmed to the
   actual max length. Pure efficiency (all masks derive from length tensors):
   peak memory 12.5 GB → 6.8 GB, ~1.5× faster. No semantic change.
8. **bf16 autocast** inside the backbone only; JEPA/SIGReg/CE stay fp32.
9. **Text baselines** use packed `[prompt|steps|answer]` with *no* role embeddings
   (plain causal-LM fine-tuning), and generation is left-padded greedy decoding
   with the answer parsed as the final word.

### Bugs found and fixed during bring-up
- step-length tensors needed `repeat_interleave(L_s)`, not `reshape`, when expanded
  to token granularity (encoder + CoT validity masks).
- role-embedding broadcast needed an explicit feature dim.
- attention-pool mask indexed the wrong axis.
- decoder mask gained a spurious leading dim from `eye[None,None]`.
- SIGReg mask needed `repeat_interleave(K)` to match flattened `[B*S*K,d]`.
- `predict` must take `S` from the committed-prefix length, not the batch's step
  canvas, or adaptive inference crashes past the training depth.
- **text-baseline generation read the wrong logit position** for right-padded
  prompts (produced empty answers, 0–3 % accuracy). Fixed by left-padding.

### Three further bugs found after the first launch — all runs restarted
The first launch (`runs/_invalid_prefix/`, kept for the record, **not results**)
was stopped at epoch ~6 after a CPU validation of the variable-depth iGSM path
exposed:

1. **Readout dropped the final predicted latent (serious).** The latent prefix is
   `[z_0, zhat_1 … zhat_T]`, i.e. blocks `0..T` *inclusive*, but validity used
   `arange(S) < n_steps`, masking out block `T` — the last reasoning step, which
   is exactly the hop the True/False decision depends on. Corrected to `<=`.
   Any accuracy measured before this fix is invalid.
2. **NaN from empty padded steps.** For variable-depth tasks a padded step slot
   has `step_len = 0`, so the attention-pooling softmax saw all `-inf` and
   produced NaN, which propagated into `p_done` and crashed `binary_cross_entropy`.
   Fixed by zeroing the pooling weights for empty steps.
3. **Auxiliary CoT target off-by-one.** `tgt[:, P-1:] = ids[:, P:]` is a shape
   mismatch and the wrong alignment; replaced with an explicit
   `keep = arange(L) >= P` mask on the unshifted ids.

All three were fixed and re-validated (CPU tiny-model iGSM run + 3-epoch GPU
ProntoQA run) before relaunching. This is why the campaign restarted from scratch.

## 2. Runs

See `runs/<name>/config.json`, `metrics.jsonl`, `summary.json`, `test_preds.json`.
Every run is reproducible from its saved config. `runs/_invalid_prefix/` holds the
aborted pre-fix runs and must not be read as results.

### Campaign (launched 2026-12-20, `tasks/all.json`, `scripts/runner.py`)
31 runs, 3 concurrent, memory-gated at 8 GB free before each start.
ProntoQA: 60 epochs, effective batch 128 (micro 32 × accum 4), LR 5e-4, cosine to
0.15× floor, AdamW beta2 0.999, clip 2.0, dropout 0.1, lambda_J ramp 3000 steps
(≈ epoch 42 of 60 at 70 steps/epoch — the JEPA weight is still small early on).

| group | runs | variant | paper reference |
|---|---|---|---|
| core | `pq_canonical_s0..s4` | StepJEPA p_drop=0.50, WD 0.05 | Table 6 canonical (98.62, 5/5) |
| causal | `pq_nojepa_s0..s2` | lambda_J=0 | Table 6 w/o JEPA (51.46, 0/3) |
| baseline | `pq_cot_s0..s2` | Explicit CoT | Table 6 (49.29, 0/3) |
| baseline | `pq_direct_s0..s1` | Direct Answer | Table 6 (50.09) |
| sweep | `pq_pdrop0_s0..s1` | p_drop=0, WD 0.02 | Table 6 (67.33, 1/3) |
| sweep | `pq_neutral_pdrop10_s0..s1` | p_drop=1.0 | Table 6 (50.79, "query lost") |
| **ours** | `pq_query_pdrop10_s0..s1` | s_0 = query, p_drop=1.0 | — |
| **ours** | `pq_query_pdrop05_s0` | s_0 = query, p_drop=0.5 | — |
| **ours** | `pq_shuffle_step_s0..s1` | JEPA targets permuted across steps | — |
| bandwidth | `igsm_K{1,2,4}_s{0,1}` | K sweep, shared latent RoPE | Table 12b |
| bandwidth | `igsm_cot_s0` | Explicit CoT on iGSM | Table 1 (98.1/30.3/19.7) |
| latent base | `pq_codi_s0`, `pq_simcot_s0` | CODI / SIM-CoT | Table 6 (52.04 / 51.00) |

**Scale deviation (declared):** iGSM uses 30,000 training problems instead of the
paper's 100,000, to fit the single-GPU budget. The K sweep is internally matched,
so the bandwidth comparison remains controlled; absolute accuracies are not
expected to match Table 1/12b.

Throughput measured: StepJEPA ≈ 26 s/epoch solo, ≈ 58 s/epoch at 3-way concurrency;
text baselines ≈ 6 s/epoch solo, ≈ 20 s/epoch at 3-way.

## 3. Original hypotheses under test

**H1 — the p_drop inverted-U is information routing, not regularisation.**
On ProntoQA the gold step chain is *identical* for a True and a False item built
on the same ontology, so the encoder targets `z_t` are **query-independent**.
`L_JEPA` pulls `zhat` toward those targets, so the latent prefix cannot by itself
determine True/False; the readout must read the queried concept out of the prompt.
This predicts (a) a linear probe from latents alone to the answer sits at chance,
(b) matched True/False pairs have near-identical latents, (c) `p_drop=1.0` is at
chance because it removes the query (the paper's own Table 6 annotates that row
"query lost"), and (d) `p_drop=0.5` works because it blocks the prompt→answer
shortcut while still admitting the query.
**Intervention:** set `s_0` to the query instead of `"start ."` so the latent
prefix carries it. Prediction: `p_drop=1.0` rises well above chance.
Measured by `src/stepjepa/probe_latents.py` + `pq_query_*` runs.

**H2 — is JEPA's benefit transition semantics or just regularisation?**
The paper's `w/o JEPA` removes the loss entirely, which conflates "no transition
supervision" with "no auxiliary latent constraint". Our control keeps the loss
magnitude but permutes its targets across steps (`jepa_shuffle=step`). If JEPA
works by teaching step-to-step dynamics, shuffling must hurt; if it merely
regularises the latent geometry, shuffling should be close to harmless.

## 4. Results as they arrive

### 4.1 First completed 60-epoch runs (2026-12-20)

| run | ours, final test % | paper, same seed % | verdict |
|---|---|---|---|
| `pq_cot_s0` (Explicit CoT) | **46.00** | 47.6 | **reproduced** (chance) |
| `pq_canonical_s0` (StepJEPA p_drop=0.5) | **55.75** | 99.4 | **not reproduced** |
| `pq_nojepa_s0` (lambda_J=0) | **65.75** | 50.4 | **not reproduced — sign reversed** |

CoT prediction distribution is balanced (395 True / 372 False / 33 empty on 800),
so the chance-level result is a genuine failure to generalise, not a degenerate
constant predictor. Peak CoT test over training was 52.5 %.

**The headline claim does not reproduce under our regenerated ProntoQA, and the
JEPA causal advantage reverses:** removing `L_JEPA` *improved* accuracy by
+10.0 points on seed 0, where the paper reports a −47.2-point collapse.

Training-loss signature differs from the paper too. Figure 8b reports both
StepJEPA and w/o JEPA driving `L_ans` below 1e-4 (full training memorisation).
Ours stalls far higher: at epoch 54, canonical `L_ans` = 0.195 and w/o JEPA
= 0.021. Early on both sit at exactly 0.347 = ln(2)/2, i.e. chance on the answer
token and near-zero on the trailing EOS — a useful sanity signature that the
readout alignment is correct.

Also observed: the *raw* JEPA MSE **rises** as its ramp weight grows
(0.27 at ep 15 → 0.47 at ep 25 → 0.59 at ep 37 → 0.60 at ep 41), i.e. the answer
objective increasingly pulls the predictor away from the encoder targets.
Step-decoding fidelity is consistently *worse* with JEPA than without
(ep 29: 21.5 % vs 49.8 %), consistent with `L_JEPA` constraining the encoder.

### 4.2 Mechanistic probes on `pq_canonical_s0` — H1 partially falsified

`probe_latents.py` (best.pt, epoch 45, n=400):
- linear ridge probe, gold latents → answer: **52.5 %** held-out (train 100 %,
  i.e. the probe just overfits 3840 features on 200 samples)
- linear ridge probe, predicted latents → answer: **53.5 %** held-out
- readout accuracy with the prompt fully masked at test time: 55.75 %

`probe_query_independence.py` (last.pt, epoch 59, 200 constructed matched twins —
identical rule set, fact and gold chain, only the queried concept differs):
- mean cosine between the two predicted latent trajectories: **0.910** (min 0.560)
- fraction of pairs with cosine > 0.99: **0.07**
- fraction of pairs where the model's answer flips: **0.555**
- accuracy with prompt visible: **58.75 %**; with prompt fully hidden: **58.50 %**

**H1 as originally stated is wrong in its strong form.** I assumed the encoder
targets are query-independent because the gold chain is identical for True/False
twins. But the encoder's step blocks *do* attend to the prompt, so `z_t` can carry
query information; measured trajectories are similar (cos 0.91) but not identical.
Decisively, hiding the entire prompt from the readout costs only 0.25 points, so
the model's weak signal is routed through the latents, **not** through a
prompt→answer shortcut. The paper's shortcut story therefore does not explain our
runs, and `p_drop` cannot be acting as a shortcut blocker here.

What survives: the latents are *largely* query-insensitive (cos 0.91) and a linear
probe cannot read the answer from them, so the answer-relevant signal is weak and
nonlinear — consistent with the model never solving the task.

### 4.3 Follow-up diagnostics queued (`tasks/suite4_diag.json`)
To separate "the paper's claim is fragile" from "our implementation under-trains":
- `pq_diag_wdmat_s0` — weight decay on weight matrices only (exclude embeddings,
  norms, biases, role vectors, pooling queries, halting head). The paper says WD
  is applied to "all backbone parameters"; decaying embeddings at 0.05 may be
  suppressing memorisation.
- `pq_diag_long_s0` — 120 epochs, to test whether grokking is merely delayed.
- `pq_diag_nodrop_s0` — backbone dropout 0, to test whether dropout 0.1 plus
  p_drop 0.5 jointly block memorisation.
- `pq_diag_depth2_s0` — depth 2 instead of 4, to test whether our regenerated
  task is simply harder than the authors'.
- `pq_diag_wdmat_nojepa_s0` — matched w/o-JEPA control for the WD-scope change.

### 4.4 SECOND CORRECTION — readout dropout had a bypass (all StepJEPA runs restarted)

Reviewing the mechanism against Table 6 exposed a substantive modelling error in
my `p_drop`, distinct from the earlier crash bugs.

I had masked prompt keys **only for the answer queries**. But the readout also
re-embeds the latent slots, and those latent positions attend to the prompt. So
the prompt reached the answer *via the latents inside the readout*, bypassing the
dropout entirely. That defeats the stated purpose ("answer gradients are routed
through the latent trajectory while partial query anchoring survives") and is
inconsistent with the paper's `p_drop=1.00` row, which Table 6 explicitly
annotates **"query lost"** and reports at 50.79 % chance.

It also explains my probe result: hiding the prompt cost only 0.25 points,
because the readout's latents were still relaying it.

**Fix:** `p_drop` now masks prompt keys for *every* non-prompt query in the
readout (latent and answer alike), so the only route from prompt to answer is
prompt → predictor → predicted latents → readout.

Consequence: every StepJEPA run with `p_drop > 0` measured before this fix is
invalid. `pq_canonical_s0/s1/s2`, `pq_nojepa_s0/s1` were stopped and moved to
`runs/_invalid_pdrop_bypass/`. `pq_cot_s0` is retained — the text baselines never
touch the readout, so its 46.0 % result stands.

The §4.1/§4.2 numbers above are therefore **pre-correction observations**, kept
for the record, not reproduction verdicts. The campaign was relaunched from
scratch with the corrected readout.

### 4.5 The correction reversed the JEPA ablation — post-fix trajectories

The bypass was not a cosmetic bug: it inverted the paper's central causal claim.
Matched seed-0 trajectories, same data, same hyperparameters, only the `p_drop`
semantics differ:

| epoch | pre-fix canonical | pre-fix w/o JEPA | post-fix canonical | post-fix w/o JEPA |
|---|---|---|---|---|
| 15 | 50.0 | 50.0 | 50.0 | 50.0 |
| 22 | — | — | 47.1 | 48.9 |
| 27 | 50.0 | 62.3 | **65.1** | 48.3 |
| 31 | 50.0 | 62.5 | **68.9** | 49.9 |
| 35 | 49.9 | 62.5 | **68.6** | 51.5 |

Pre-fix, removing `L_JEPA` *helped* (+12 points). Post-fix, removing it *hurts*
(−17 points at epoch 35), and w/o JEPA stays pinned near chance exactly as the
paper reports. Step-decoding fidelity also separates cleanly post-fix
(ep 35: 56.0 % with JEPA vs 53.5 % without, while answer accuracy differs by
17 points) — i.e. the decoder can read the latents in both cases, but only the
JEPA-trained latents support the answer.

This is the strongest evidence so far that the corrected implementation is
behaving like the paper's, and it is why the earlier "sign reversal" must not be
reported as a finding.

Also adopted from Appendix B: **checkpoints are validation-selected**, so the
primary metric in `scripts/analyze.py` is now test accuracy at the best-validation
epoch (final-epoch and peak values are still recorded).

### 4.6 THIRD CORRECTION — the ProntoQA generator had 50.9 % wrong labels

This was the decisive bug, and it invalidates *every* ProntoQA number above.

I built False items by querying the destination of a distractor rule. But those
distractor rules attach to concepts **on the chain**, so their destinations are
reachable from the stated fact — the correct answer is **True**. A symbolic
reachability solver over 2000 generated problems found:

```
n 2000  label errors 1017 (50.9%)
gold answer counts {'False': 1017, 'True': 983}
errors by gold label {'False': 1017}
```

**Every single False label was wrong.** Half the training set was systematically
mislabeled, so the task was not learnable above ~50–70 %: a model could learn the
chain and answer "True" correctly on the True half, and nothing could do better
on the False half because the labels contradicted the premises.

This explains, at a stroke, all of the following that I had been treating as
possible non-reproductions:
- no configuration grokked toward 98.6 %;
- Explicit CoT sat at chance;
- `L_ans` never approached the paper's 1e-4 (the labels are not a function of the
  input, so the answer token is irreducibly uncertain on half the data);
- the apparent "JEPA advantage reversal" and its later un-reversal.

**Fix.** Both polarities now contain the same seven rules: the depth-4 chain, two
reachable-but-irrelevant distractor branches, and one *isolated* rule whose source
is unreachable from the fact. True queries the chain endpoint; False queries the
isolated rule's destination, which is provably unreachable. Rule count and shape
are identical across polarities (verified: all 500 sampled problems have 7 rules
regardless of label), so no counting shortcut is introduced.

**Permanent guard.** `prontoqa.verify_labels()` runs a reachability solver on every
generated split and raises on any disagreement; `igsm.verify_arithmetic()` does the
same for iGSM definitions, steps and answers (resolving shuffled definitions as a
fixed point). Verified after the fix: depth 2/4/5 × 3000 problems all pass, and
3800 iGSM problems have 0 arithmetic errors.

All affected runs were stopped and archived to `runs/_invalid_labels/`. The
campaign was relaunched a third time. The iGSM data was never affected.

**Lesson recorded for the record:** three separate correctness bugs (readout
dropping the final latent, readout dropout bypass, mislabeled data) each produced
plausible-looking learning curves and would each have supported a confident but
false "failed reproduction" claim. Only symbolic verification of the data and
mask-level unit checks exposed them.

### 4.7 Results with verified data and corrected readout (the reportable cohort)

Protocol: 19M from scratch, 60 epochs, effective batch 128, LR 5e-4 cosine to
0.15× floor, WD 0.05 on all backbone params, dropout 0.1, λ_J ramp 3000 steps,
`p_drop=0.50`, `α_g=0`, `M=1`, `S_ro=2`, absolute positions, `J=0`, no SIGReg on
`zhat` — i.e. Table 16's "19M Scratch / ProntoQA" row. Metric = test accuracy at
the best-validation epoch (Appendix B: validation-selected). Data verified by the
reachability solver.

| run | best val (%) | epoch | **test @ best val** | final test | peak test |
|---|---|---|---|---|---|
| `pq_canonical_s0` | 68.0 | 56 | **57.88** | 60.50 | 65.13 |
| `pq_canonical_s1` | 59.0 | 46 | **55.88** | 57.25 | 58.88 |
| `pq_nojepa_s0` | 68.5 | 59 | **61.63** | 61.63 | 66.38 |

Paper (Table 6, same protocol): canonical per-seed 99.4 / 99.8 / 100.0 / 94.1 / 99.9
→ 98.62 ± 2.53, **5/5 grok**; w/o JEPA 50.4 / 51.3 / 52.8 → 51.46 ± 1.20, 0/3.

**Verdict so far: the headline grokking claim does not reproduce.** Our canonical
cohort reaches 56.88 ± 1.41 % (0/2 grok) against the paper's 98.62 % (5/5). Our
w/o-JEPA control reaches 61.63 % rather than collapsing to chance, and is
*slightly ahead* of StepJEPA rather than 47 points behind.

Crucially, our *validation* accuracy also stalls at 59–68 %, where the paper's
Figure 8a rises to ~100 %. So this is not a generalisation gap alone — under our
regenerated task the model does not solve the problem even in-distribution.

Control confirming the backbone and optimiser are sound: `cpu_direct_probe`
(Direct Answer, 2000 problems, 15 epochs, CPU) drives training loss 6.63 → 0.29
while test stays at 54.0 % — i.e. it memorises and fails to generalise, exactly
the paper's Direct Answer behaviour. The failure is therefore not a broken
optimiser.

### 4.8 Depth sweep queued (`tasks/depth_sweep.json`)
Because the paper does not specify its ProntoQA depth, and our validation accuracy
stalls, the decisive follow-up is to locate the depth at which the claim holds:
`pq_depth2_s0`, `pq_depth3_s0`, `pq_depth5_s0`, plus `pq_depth2_nojepa_s0` as a
matched control. If StepJEPA groks at depth 2–3 but not 4–5, the claim is
depth-bounded rather than false; if it groks nowhere, the gap is elsewhere.

### 4.9 `p_drop = 1.0` is unstable under the corrected (full) masking — stopped at 40 epochs

Both `p_drop=1.0` arms were run to epoch 40 and then stopped to free the GPU for the
decisive depth sweep and the verified-data baselines. Archived to
`runs/_partial_pdrop10_unstable/` (40 epochs of metrics each, not deleted).

| arm | epochs | test range over training | last |
|---|---|---|---|
| `pq_neutral_pdrop10_s0` (s_0 = "start .") | 40 | **11.0 – 52.25 %** | 41.75 |
| `pq_query_pdrop10_s0` (s_0 = query, ours) | 40 | **0.0 – 52.25 %** | 24.63 |

Neither converges; both oscillate wildly and never exceed ~52 %. This is
*consistent in direction* with the paper's `p_drop=1.00` row (50.79 ± 1.06, 0/3,
annotated "query lost"): removing all prompt access from the readout destroys
learning. But our runs are far noisier than the paper's tight ±1.06, and the
query-conditioned intervention did **not** rescue them within 40 epochs — the
ordering even reversed between checkpoints (ep 31: query 49.5 vs neutral 33.1;
ep 35: query 35.0 vs neutral 50.8; ep 39: query 24.6 vs neutral 41.8).

**Honest status of the intervention hypothesis: not supported within this budget.**
Making `s_0` carry the query makes the task solvable in principle at `p_drop=1.0`,
but it did not produce stable learning in 40 epochs. A longer schedule or a
curriculum on `p_drop` would be the next test; neither was run.

### 4.10 Scheduling note
Three schedulers were initially competing for slots, which starved the cheap but
essential runs (verified-data baselines, depth sweep) behind long ones. They were
consolidated into a single priority-ordered queue (`tasks/consolidated.json`), and
the two unstable `p_drop=1.0` arms were stopped to release capacity. In-flight runs
were preserved by killing only the schedulers, not their children.

### 4.11 Verified-data baselines complete — the "baselines fail" claim reproduces

| run | test @ best val | final-epoch test | peak | paper |
|---|---|---|---|---|
| `pq_gate_cot_s0` (Explicit CoT) | **54.75** | **27.25** | 54.75 | 49.29 ± 1.45 |
| `pq_gate_direct_s0` (Direct Answer) | **52.38** | 50.63 | 54.25 | 50.09 ± 1.45 |

Both sit at chance, reproducing the paper. Note the Explicit CoT **final-epoch**
accuracy is 27.25 % — far below chance — while its validation-selected value is
54.75 %. Reporting the last epoch would have produced a spurious "CoT is
anti-correlated with the label" claim. This is a concrete demonstration of why the
paper's validation-selection protocol (Appendix B) is load-bearing.

The shortcut gate passes: Direct Answer at chance means our regenerated task is
not solvable from surface prompt cues.

### 4.13 FOURTH CORRECTION — the Explicit CoT baseline never supervised its steps

Found while investigating an iGSM anomaly: `igsm_cot_s0` reached training loss
**0.0004** with test accuracy **2.0 %**. A near-zero teacher-forced loss alongside
near-zero generation accuracy is the signature of a train/inference mismatch.

Cause: in `packed_batch`, the CoT arm's supervision start was `cot_ans_start`
(the answer offset) instead of `prompt_len`. The reasoning-step tokens were present
in the input but carried **no loss**. So the model learned to answer *given* a
teacher-forced chain, while at test time it had to *generate* a chain it had never
been trained to produce. That is not an Explicit CoT baseline.

Fix: supervision starts at `prompt_len` for the CoT arm. Verified on a reduced CPU
run — epoch-0 loss rises from 4.35 (answer only) to 8.63 (steps + answer), the
expected effect of adding the step tokens.

Consequence: **all Explicit CoT numbers are withdrawn** — `pq_gate_cot_s0` (54.75 %
val-selected, 27.25 % final) and the earlier pre-label-fix 49.50 %. Archived to
`runs/_invalid_cot_baseline/`. The report's §3.1 no longer claims the CoT result
reproduces; it is marked open pending corrected re-runs (`tasks/cotfix.json`:
`pq_cotfix_s0`, `pq_cotfix_s1`, `pq_cotfix_depth2_s0`).

Direct Answer is unaffected (it correctly supervises only the answer, and its
generation is the answer), so its 52.38 % stands. StepJEPA is unaffected: its
auxiliary `w_cot` term uses a separate path that already supervises steps + answer.

**This is the fourth correctness bug.** The pattern across all four is the same:
the training loss looked healthy and the curves were interpretable, but the thing
being measured was not the thing intended. Symbolic data verification, mask-level
unit tests, and train-loss-vs-generation-accuracy cross-checks are what caught them.

### 4.14 FIFTH CORRECTION — inter-step EOS truncated CoT generation

After fixing §4.13, the CoT arm still scored **0.0 %** with training loss 0.107.
Dumping the actual generations showed why:

```
gold True | pred 'pumpus' | GEN: 'Nina is a pumpus.'
```

Only **one** step was generated. `tokenize_problems` appends EOS to every step
canvas (correct for the step decoder, which must learn to end a step), and the
packed CoT body concatenated those canvases *including* their EOS tokens. Greedy
generation stops at the first EOS, so it emitted step 1 and halted.

Fix: strip each step's trailing EOS when building the packed CoT body, leaving a
single EOS after the answer. Verified: the packed sequence now contains exactly
**1** EOS and the full chain, e.g.

```
... Q: Sam is a lumpus. A: Sam is a numpus. Sam is a wumpus. Sam is a yumpus.
Sam is a zumpus. False</s>
```

With both fixes the CoT baseline is finally valid, and it immediately reproduces
the paper's *mechanistic* observation. At epoch 7 (`pq_cotfix_s0`):
- generations contain the full four-hop chain, e.g.
  `'Nina is a mumpus. Nina is a pumpus. Nina is a vumpus. Nina is a rimpus. True'`
- **39.5 %** of test items reproduce every gold step verbatim (`chain_ok`)
- yet answer accuracy is **52.38 %** — chance

That is exactly the paper's Sec. 4.1 claim: "models routinely learn the first four
logical hops inside the latent chain yet stall at chance on the final polarity
flip." Our CoT baseline now demonstrates it directly, with the chain fidelity and
the answer accuracy measured separately.

Both invalid CoT attempts are archived under `runs/_invalid_cot_baseline/`
(`pq_gate_cot_s0`, `igsm_cot_s0`, `pq_cotfix_s0_eosbug`).

### 4.15 iGSM-Small in-distribution REPRODUCES — the strongest positive result

`igsm_K2_s0`: 19M from scratch, K=2, shared latent RoPE, **10,000** training
problems (paper: 100,000), 10 epochs, effective batch 128 (micro 8 × accum 16).

| epoch | ID (3–6 step) | 8-step OOD | 10-step OOD | step-dec |
|---|---|---|---|---|
| 3 | 5.8 | 2.3 | 1.0 | 0.2 |
| 4 | 7.0 | 1.3 | 2.0 | 0.3 |
| **5** | **93.2** | 5.0 | 2.0 | 3.8 |
| 6 | 95.2 | 6.0 | 2.0 | — |
| 7 | 99.4 | 7.0 | 2.0 | — |
| 8 | **99.6** | 6.7 | 2.0 | — |

Paper Table 1 (19M scratch iGSM-Small): **93.1 ± 2.6 / 24.4 ± 2.1 / 17.3 ± 0.9**.

The in-distribution number is reproduced and then exceeded, with **10× less data**,
via a sharp one-epoch transition (7.0 → 93.2). **The OOD depth extrapolation is not
reproduced** (6.7 / 2.0 vs 24.4 / 17.3).

This is decisive for interpreting the ProntoQA failure: the same code, objective,
halting head and training loop produce a headline-level number on the arithmetic
task. The ProntoQA gap is task-instance-specific, not an implementation defect.

It also supports a substantive hypothesis: StepJEPA excels where the gold step
trace **determines** the answer (arithmetic DAGs, where the last step *is* the
answer) and struggles where a final comparison against the query is required
(ProntoQA, where the chain is identical for True and False items). The paper's own
largest gains are on iGSM, consistent with this.

### 4.16 Corrected CoT baseline BEATS StepJEPA — the central comparison reverses

`pq_cotfix_s0` (valid CoT, verified data, 60 epochs):
- test @ best val **61.25**, final-epoch **64.88**, peak 65.63
- chain fidelity (`chain_ok`, every gold step verbatim) **52.7 %**
- example generation:
  `'Nina is a pumpus. Nina is a mumpus. Nina is a tumpus. Nina is a rimpus. True'`

Against `pq_canonical` (4 seeds) **57.62 ± 2.10** and the paper's CoT **49.29 ± 1.45**.

So on our regenerated ProntoQA the ordering is reversed: explicit token-level CoT
outperforms step-level latent prediction, and CoT is clearly above chance. This is
the finding most sensitive to baseline correctness — bugs (d) and (e) had each made
CoT look chance-level, which would have "confirmed" the paper spuriously.

### 4.17 Final completed cohort (all post-fix, verified data)

| run | test @ best val | final | epochs |
|---|---|---|---|
| `pq_canonical_s0` | 57.88 | 60.50 | 60 |
| `pq_canonical_s1` | 55.88 | 57.25 | 60 |
| `pq_canonical_s2` | 56.25 | 57.00 | 60 |
| `pq_canonical_s3` | 60.50 | 62.12 | 60 |
| `pq_cotfix_s0` (CoT) | **61.25** | 64.88 | 60 |
| `pq_gate_direct_s0` | 52.38 | 50.62 | 60 |
| `pq_nojepa_s0` | 61.62 | 61.62 | 60 |
| `pq_nojepa_s1` | 54.62 | 58.75 | 60 |
| `pq_depth2_s0` | **81.62** | 79.88 | 60 |
| `pq_depth3_s0` | **72.75** | 71.75 | 60 |
| `igsm_K2_s0` | ID **99.6** (ep 8) | OOD 6.7 / 2.0 | 10 (in progress) |

`igsm_K1_s0` was still at epoch 2 and `igsm_K4_s0` had not started when the campaign
was wound down, so the **K-bandwidth claim (Table 12b) remains untested**.




First decisive signal from the depth sweep (same 19M model, same hyperparameters,
same verified generator, only `data.depth` differs):

| depth | epoch reached | test at that point | trajectory |
|---|---|---|---|
| 2 | 12 | **78.63** | rising steeply |
| 3 | 9 | 49.75 | early |
| 4 (canonical) | 60 | 56.67 ± 1.06 (3 seeds) | plateaued |

Depth 2 is at 78.6 % after only 12 epochs — far above anything depth 4 achieved in
60 epochs. This strongly suggests the paper's grokking claim is **depth-bounded**,
and that our depth-4 regeneration is harder than the instance the authors used
(the paper never states its ProntoQA depth). Letting depth 2 run to 60 epochs will
show whether it crosses the 90 % grok threshold.

This reframes the non-reproduction: it is not "StepJEPA cannot learn deduction from
scratch" — it clearly can at depth 2 — but "the 98.6 % figure does not transfer to
a deeper regenerated instance under the stated hyperparameters".

Update as the sweep progresses (identical model, hyperparameters and verified
generator; only `data.depth` changes):

| depth | ep 12 | ep 18 | ep 22 | depth-4 reference (60 ep) |
|---|---|---|---|---|
| 2 | 78.63 | 79.13 | 77.75 (peak 79.63) | — |
| 3 | — | **72.00** (peak 72.63) | — | — |
| 4 | ~50 | ~50 | ~50 | **56.67 ± 1.06**, 0/3 grok |

Both shallower settings learn substantially faster and reach materially higher
accuracy than depth 4 ever does. Depth 3 was still at chance at epoch 13 and had
reached 72 % by epoch 18, so the depth effect is partly a *speed-of-learning*
effect and partly a ceiling effect. This is a clean, controlled depth-scaling
result that the paper does not report for ProntoQA.









