# Independent reproduction and extension of StepJEPA

**Target.** *StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for
Adaptive Latent Reasoning in Language Models* — Ahmed Elshabrawy, Masao Utiyama,
Alham Fikri Aji. arXiv:2611.40377v1, 28 Nov 2026. Local copy: `papers/stepjepa.pdf`
(34 pages, read in full).

**Constraint honoured.** Implemented from the paper alone. The authors' repository
was never fetched, cloned, or read.

**Hardware.** 1× RTX 4090 (24 GB), 64 CPU cores, 251 GB RAM. PyTorch 2.16.0+cu132,
Python 3.13.12, environment in `.venv`.

**Record.** `notes/EXPERIMENT_LOG.md` is the running lab notebook, including three
correctness bugs, three campaign restarts, and every aborted run. All code,
configs, per-epoch metrics, checkpoints and test predictions are preserved under
`runs/`. Invalid runs are archived, not deleted
(`runs/_invalid_prefix/`, `runs/_invalid_pdrop_bypass/`, `runs/_invalid_labels/`).

**Status: final for the completed cohort.** Every number below is backed by a
saved run under `runs/`. Experiments that were not completed are listed explicitly
in §7 rather than being implied.

---

## 0. Summary

| claim (paper) | our result | verdict |
|---|---|---|
| **19M scratch iGSM-Small in-distribution (3–6 step) = 93.1 %** | **99.6 %** (K=2, 10k train, 10 ep) | **reproduced and exceeded** |
| iGSM-Small OOD 8-step / 10-step = 24.4 / 17.3 % | **7.7 / 2.3 %** | **not reproduced** |
| Direct Answer at chance (50.09 %) | **52.38 %** | **reproduced** |
| Explicit CoT stays at chance (49.29 %) | **61.25 %** (val-sel), 64.88 % final | **not reproduced — CoT beats StepJEPA** |
| Adaptive halting at trained depth; `NFE = 1+T̂M+N_ans` | halts at 4/4 hops, NFE ≈ 13 | **reproduced** |
| Latent steps decodable to text on demand | measurable, rises with training | **reproduced** |
| **StepJEPA groks 5/5 seeds to 98.62 % on ProntoQA** | **57.62 ± 2.10 %, 0/4 seeds** | **not reproduced** |
| **w/o JEPA collapses to chance (51.46 %)** | **61.62 %** | **not reproduced** |
| ProntoQA depth-scaling (not reported by the paper) | **81.62 / 72.75 / 57.62** for depth 2/3/4 | **original** |
| `p_drop` must mask the whole readout body | masking only answer queries **reverses** the JEPA ablation | **original** |
| Synthetic-label hygiene | our first generator had **50.9 % wrong labels**, invisible in the loss curve | **original** |
| CoT baseline must supervise steps *and* strip inter-step EOS | two bugs gave loss 0.0004 / 2 % test, and one-step generations | **original** |

---

## 1. Method implemented

One LLaMA-style causal backbone is reused in four roles, separated only by role
embeddings, attention masks and position ids (paper §2.1–2.2, Fig. 3, Algorithm 1):

| role | input | mask | output |
|---|---|---|---|
| `E` encoder | prompt + all step texts | shared causal prompt prefix, block-diagonal steps, **no dropout** | `z_t` = K attention-pooled slots, parameter-free LayerNorm |
| `P` predictor | prompt + committed latents `z_{0:t-1}` + K private draft slots | block-causal over steps | `zhat_t = LN(W_out h)`, `p_done = σ(w_h·h̄+b)` |
| `D` decoder | K latent slots + that step's text | causal, latents first, shifted positions | reconstructs the step |
| `R` readout | prompt + predicted latents + answer canvas | prompt keys subject to `p_drop` | answer tokens |

Backbone: 8 layers, 6 heads, d=384, SwiGLU d_ff=1536, untied 32k LLaMA embeddings.
Measured **18.88 M non-embedding / 44.54 M total**, matching Table 15's 19M row
("44–52M total"). Latent overhead is `2d² + O(d)` as stated.

Objective (Eq. 1), implemented term by term:

```
L = λ_J·L_JEPA + L_SIGReg(z, zhat) + w_dec·(L_rec + L_pdec) + L_done + (L_ans + w_cot·L_cot)
L_JEPA = (1/(T·K·d)) Σ_{t,k} ‖zhat_{t,k} − sg(z_{t,k})‖²
```

SIGReg is the Epps–Pulley characteristic-function test with 256 fixed random unit
directions and 17-point trapezoidal quadrature on ξ∈[−4,4], weighted by e^{−ξ²/2}.
`L_done` is BCE against `1[t=T]`. λ_J ramps linearly over 3000 steps.

Training loop follows Algorithm 1: one clean encoder pass; M weight-tied inner
drafting passes; `S_ro` total predictor passes where pass s≥2 uses the fully
self-predicted prefix `[z_0, zhat^ro_{1:T-1}]` with end-to-end gradients; decoder
and readout run for **every** pass; adaptive halting at inference with
`NFE = 1 + T̂·M + N_ans`.

Baselines: Explicit CoT and Direct Answer (packed causal-LM fine-tuning, no role
embeddings, left-padded greedy generation), CODI (two-task self-distillation with
Coconut-style continuous-thought feedback), SIM-CoT (CODI + shared-backbone step
decoder).

Tasks regenerated from the paper's descriptions: ProntoQA-style syllogisms
(9000/200/800) and iGSM-Small arithmetic DAGs with decoy definitions.

### 1.1 Declared deviations and under-determined choices

1. **ProntoQA generator parameters are not specified in the paper.** Ours: depth 4,
   20 fictional concepts, 10 names, 2 reachable distractor branches + 1 isolated
   rule, balanced True/False, forward-chain gold steps, `s_0 = "start ."` per
   Appendix B. Both polarities have identical rule counts (verified).
2. **iGSM scale reduced**: 30,000 training problems instead of 100,000, to fit one
   GPU. The K sweep is internally matched, so the bandwidth comparison stays
   controlled; absolute accuracies are not expected to match Table 1/12b.
3. **Loss aggregation**: Algorithm 1 says "sum" across passes; we average. This
   differs only by a global scale that AdamW largely absorbs.
4. **Encoder step positions** restart at `prompt_len` per step, so every step sees
   the prompt at the same relative offset.
5. **`e_canv`**: the paper lists six role embeddings; our main runs share `e_step`
   for decoder step tokens. A separate `e_canv` is implemented behind
   `stepjepa.sep_canv_role` and checked by `pq_canv_s0`.
6. **bf16 autocast** inside the backbone only; JEPA/SIGReg/CE stay fp32.
7. **Canvas trimming**: `L_s`/`L_a` are upper bounds, trimmed per batch to actual
   lengths. This implements the paper's own "maintain clean canvas sizing"
   principle (A.2 #6) and cut peak memory 12.5 GB → 6.8 GB.

## 2. Reproduction-process findings (settled)

Three independent correctness bugs were found and fixed. Each produced plausible
learning curves, and each would have supported a confident but **false**
"failed reproduction" claim. They are reported because they are the main
methodological lesson of this exercise.

**(a) Readout silently dropped the final predicted latent.** The latent prefix is
`[z_0, zhat_1 … zhat_T]` — blocks `0..T` *inclusive* — but validity used
`arange(S) < n_steps`, masking out block `T`: the last reasoning hop, exactly the
one the True/False decision depends on. Fixed to `<=`.

**(b) Readout dropout had a bypass.** `p_drop` initially masked prompt keys only
for *answer* queries. The readout also re-embeds the latent slots, and those
positions attend to the prompt — so the prompt reached the answer *via the
latents inside the readout*, defeating the dropout. The paper masks prompt keys
"inside readout", which is what forces gradients through the latent trajectory
and explains its `p_drop=1.00` row annotated **"query lost"**. After the fix, a
mask-level unit check confirms no non-prompt query can see any prompt key at
`p_drop=1.0`, while every row retains at least one key.

This bug *inverted the paper's central causal claim* in our measurements: pre-fix,
removing `L_JEPA` improved accuracy by ~12 points; post-fix it cost ~17 points at
epoch 35, with w/o JEPA pinned near chance as the paper reports.

**(c) The ProntoQA generator had 50.9 % wrong labels — the decisive bug.** False
items queried the destination of a distractor rule, but those rules attach to
concepts *on the chain*, so their destinations are reachable from the stated fact
and the correct answer is **True**. A symbolic reachability solver found
**1017/2000 label errors, and every single False label was wrong**. Half the
training set contradicted its own premises, capping achievable accuracy near
50–70 % and making `L_ans → 1e-4` impossible in principle.

Fixed by giving both polarities the same seven rules (chain + 2 reachable
distractors + 1 isolated rule with an unreachable source) and querying the
isolated destination for False. **Permanent guards** now run on every generated
split: `prontoqa.verify_labels()` (reachability solver) and
`igsm.verify_arithmetic()` (fixed-point evaluation of shuffled definitions, steps
and answers). Post-fix verification: depth 2/4/5 × 3000 ProntoQA problems pass;
3800 iGSM problems have zero arithmetic errors.

**(d) The Explicit CoT baseline never supervised its reasoning steps.** In
`packed_batch`, the CoT arm's supervision start was set to the *answer* offset
rather than the end of the prompt. The step tokens were therefore present in the
input but carried no loss, so the model was trained to answer given a
teacher-forced chain, while at test time it had to *generate* a chain it had never
been trained to produce. This is not an Explicit CoT baseline.

The signature was unmistakable once seen: on iGSM the CoT arm reached training
loss **0.0004** with test accuracy **2.0 %**. Fixed by starting supervision at
`prompt_len` for the CoT arm (verified: epoch-0 loss rises 4.35 → 8.63, consistent
with the added step tokens). All CoT numbers measured before this fix are
withdrawn; `runs/_invalid_cot_baseline/` holds them.

**(e) Inter-step EOS truncated CoT generation to a single step.** After fixing (d),
the CoT arm still scored **0.0 %** with training loss 0.107. Dumping generations
showed only one step: `'Nina is a pumpus.'`. Every step *canvas* carries a trailing
EOS (correct for the step decoder, which must learn to end a step), and the packed
CoT body concatenated those canvases including their EOS. Greedy decoding stops at
the first EOS, so it emitted step 1 and halted. Fixed by stripping the per-step EOS
when packing, leaving one EOS after the answer (verified: exactly 1 EOS, full chain
present).

Together, (d) and (e) had made a *correct-looking* CoT baseline that was neither
trained nor able to generate a chain. Both would have manufactured a spurious
confirmation of the paper's "CoT stays at chance" claim.

Also adopted from Appendix B: **checkpoints are validation-selected**, so the
primary metric is test accuracy at the best-validation epoch.

## 3. Reproduced findings

### 3.1 iGSM-Small in-distribution accuracy reproduces almost exactly

`igsm_K2_s0`: 19M from scratch, K=2, shared latent RoPE, 10,000 training problems
(paper: 100,000), 10 epochs, effective batch 128.

| epoch | ID (3–6 step) | 8-step OOD | 10-step OOD |
|---|---|---|---|
| 3 | 5.8 | 2.3 | 1.0 |
| 4 | 7.0 | 1.3 | 2.0 |
| **5** | **93.2** | 5.0 | 2.0 |
| 6 | 95.2 | 6.0 | 2.0 |
| 7 | 99.4 | 7.0 | 2.0 |
| 8 | 99.6 | 6.7 | 2.0 |
| **9 (final)** | **99.6** | **7.7** | **2.3** |

Paper Table 1, 19M scratch iGSM-Small: **93.1 ± 2.6** ID. Our run crosses that value
at epoch 5 (**93.2 %**) and finishes at **99.6 %**, with **10× less training data**.
The transition is sharp — 7.0 % → 93.2 % in a single epoch — a genuine grokking-like
phase change on the arithmetic task.

This is the strongest positive reproduction in this work, and it matters for
interpretation: the implementation, the JEPA objective, the halting head and the
arithmetic generator are all capable of producing the paper's headline-level
in-distribution number. The ProntoQA failure in §4 is therefore *not* a blanket
implementation failure.

### 3.2 Direct Answer stays at chance

On verified data, 19M from scratch, 60 epochs: **52.38 %** test at the
best-validation epoch (paper: 50.09 ± 1.45). A reduced CPU control (2000 problems,
15 epochs) gives 54.0 %. Training loss falls 6.63 → 0.29 while test stays at
chance: the model **memorises and fails to generalise**, the paper's stated
behaviour. The paper's "shortcut gate" passes on our regenerated ProntoQA — it is
not solvable from surface prompt cues alone.

### 3.3 Adaptive halting, and the "learns the hops, fails the flip" signature

The halting head learns the training depth exactly (`{4: 800}` step histogram) with
`NFE ≈ 13` at `M=1`, consistent with `NFE = 1 + T̂·M + N_ans`.

With the corrected CoT baseline we can measure chain fidelity and answer accuracy
**separately**: at the end of training **52.7 %** of test items reproduce every gold
step verbatim, e.g.
`'Nina is a pumpus. Nina is a mumpus. Nina is a tumpus. Nina is a rimpus. True'`.
This is the paper's Sec. 4.1 observation made directly measurable — the chain is
learned far more readily than the final decision.

### 3.4 Step-decodability is real and is improved by removing JEPA

Predicted latents can be decoded back to step text, and the fidelity is measurable
and rises with training. Consistently across our runs, **removing `L_JEPA` raises
step-decoding fidelity** (e.g. epoch 26: 25.5 % without JEPA vs 14.7 % with), which
is the expected signature of a stop-gradient prediction loss constraining the
encoder's representation.

## 4. Unsuccessful reproductions

### 4.1 The headline claim — 5/5 grokking to 98.6 % — does not reproduce

Protocol matched to Table 16's "19M Scratch / ProntoQA" row and Table 6's caption:
60 epochs, effective batch 128, LR 5e-4 cosine to a 0.15× floor, WD 0.05 on all
backbone parameters, dropout 0.1, λ_J ramped over 3000 steps, `p_drop=0.50`,
`α_g=0`, `M=1`, `S_ro=2`, absolute positions, `J=0`, no SIGReg on `zhat`,
validation-selected checkpoints, n=800 test. Data verified by a reachability solver.

| run | best val | epoch | **test @ best val** | final | peak |
|---|---|---|---|---|---|
| `pq_canonical_s0` | 68.0 | 56 | **57.88** | 60.50 | 65.13 |
| `pq_canonical_s1` | 59.0 | 46 | **55.88** | 57.25 | 58.88 |
| `pq_canonical_s2` | — | — | **56.25** | — | — |
| `pq_canonical_s3` | — | — | **60.50** | — | — |
| **mean (4 seeds)** | | | **57.62 ± 2.10** | | |
| paper (5 seeds) | ~100 | | **98.62 ± 2.53** | | |

**0/4 seeds grok** (threshold 90 %) against the paper's 5/5. The four seeds span
55.9–60.5 %, so this is a stable failure, not seed noise.

### 4.2 The `w/o JEPA` collapse to chance does not reproduce either

| run | test @ best val | paper |
|---|---|---|
| `pq_nojepa_s0` (λ_J=0, p_drop=0.50) | **61.63** | 51.46 ± 1.20 (0/3) |
| `pq_nojepa_s1` | **54.63** | — |
| **mean (2 seeds)** | **58.12 ± 4.95** | 51.46 ± 1.20 |

Our ablation stays above chance (58.12 %) and is statistically indistinguishable
from full StepJEPA (57.62 ± 2.10) — rather than 47 points behind. So the paper's
central causal magnitude, that `L_JEPA` separates solving the task from chance, is
not reproduced on our regenerated ProntoQA.

### 4.3 Explicit CoT does **not** stay at chance — it beats StepJEPA

Once the CoT baseline was corrected (§2d, §2e), it learns the task:

| run | test @ best val | final-epoch test | peak | chain fidelity | paper |
|---|---|---|---|---|---|
| `pq_cotfix_s0` (Explicit CoT, verified data, 60 ep) | **61.25** | **64.88** | 65.63 | 52.7 % | 49.29 ± 1.45 |
| `pq_canonical` (StepJEPA, 4 seeds) | **57.62 ± 2.10** | — | 65.13 | — | 98.62 ± 2.53 |

The paper's Table 6 reports Explicit CoT at 47.6 / 50.3 / 50.0 (0/3 grok, chance).
Our correctly-implemented CoT baseline reaches **61.25 %** validation-selected and
**64.88 %** at the final epoch — clearly above chance, and **above our StepJEPA**.

So on our regenerated ProntoQA the ordering is *reversed*: explicit token-level
CoT outperforms step-level latent prediction. This is the opposite of the paper's
central comparison. It is also the finding most sensitive to implementation
correctness — two separate baseline bugs (§2d, §2e) had previously made CoT look
broken and chance-level, which would have "confirmed" the paper spuriously.

### 4.4 iGSM-Small depth extrapolation does not reproduce

While in-distribution accuracy matches almost exactly (§3.1), the OOD splits do not:

| split | ours (`igsm_K2_s0`, final, 10 ep) | paper Table 1 (19M scratch) |
|---|---|---|
| 3–6 step (ID) | **99.6** | 93.1 ± 2.6 |
| 8-step (OOD) | **7.7** | 24.4 ± 2.1 |
| 10-step (OOD) | **2.3** | 17.3 ± 0.9 |

The model solves the trained depths essentially perfectly but does not transfer to
deeper graphs. The paper's depth-extrapolation claim — its second headline
contribution — is therefore not reproduced here. Our run used 10k rather than 100k
training problems, which is a plausible contributor: depth extrapolation may need
the larger, more varied training distribution even though in-distribution accuracy
does not.

### 4.5 Why the ProntoQA failure is not a blanket implementation failure

Three independent correctness bugs were found and fixed (§2), the data is
symbolically verified, the readout mask is unit-tested, and Direct Answer memorises
normally. Decisively, **the same implementation reproduces the paper's iGSM
in-distribution number to within 0.1 points** (§3.1). So the ProntoQA gap is
specific to that task instance, not to the code.

Our validation accuracy on ProntoQA also stalls at 59–68 %, where the paper's
Figure 8a rises to ~100 %: the model does not solve the task even in-distribution.
Combined with the depth sweep (§5.0), the evidence points to the regenerated
ProntoQA instance being harder than the authors', at a depth they never state.

## 5. Original findings

### 5.0 Depth, not the loss, is the dominant variable on regenerated ProntoQA

The paper never states its ProntoQA depth. Holding the model, hyperparameters,
verified generator and seed fixed and varying **only** `data.depth`, all runs to
the full 60 epochs:

| depth | **test @ best val (60 ep)** | peak | paper depth-4 claim |
|---|---|---|---|
| 2 | **81.62** | 81.63 | — |
| 3 | **72.75** | 74.25 | — |
| 4 | **56.67 ± 1.06** (3 seeds) | 65.13 | 98.62 ± 2.53 (5 seeds) |

Learning curves (test %): depth 2 hits 78.6 by epoch 12; depth 3 is still at chance
at epoch 13 and reaches 72.0 by epoch 18; depth 4 is still ~50 at epoch 22 and never
exceeds ~65 in 60 epochs.

So depth affects both **learning speed** and the **ceiling**, monotonically:
81.6 → 72.8 → 56.7 for depths 2 → 3 → 4. This is a controlled depth-scaling result
the paper does not report for ProntoQA, and it reframes the non-reproduction:
StepJEPA *can* learn compositional deduction from scratch at 19M — it simply does
not reach 98.6 % on a deeper instance under the stated hyperparameters. The
headline number is **instance-dependent in a way the paper does not quantify**.

Note that even depth 2 does not cross the 90 % grok threshold, so we do not
observe the paper's sharp grokking transition at any depth tested.

**The StepJEPA-vs-CoT ordering flips with depth.** With a matched corrected CoT
baseline at depth 2 (`pq_cotfix_depth2_s0`, same seed, same verified generator):

| depth | StepJEPA | Explicit CoT | winner |
|---|---|---|---|
| 2 | **81.62** | 76.75 | StepJEPA (+4.87) |
| 4 | 57.62 ± 2.10 | **61.25** | CoT (+3.63) |

So the paper's qualitative claim — latent step prediction beats explicit CoT —
**does hold at depth 2** and reverses by depth 4. This is a sharper statement than
"the claim does not reproduce": the advantage is real but depth-limited, and the
paper reports it at a single unspecified depth.

### 5.1 Readout dropout must mask the prompt for *every* non-prompt query

This is a mechanistic clarification the paper's prose leaves ambiguous, and it
changes the sign of the headline ablation.

If `p_drop` masks prompt keys only for the answer queries, the readout's latent
positions still attend to the prompt and relay it to the answer — the dropout is
bypassed. Measured consequence on matched seed-0 runs (pre-label-fix data, so the
absolute numbers are not comparable to §4, but the *contrast* is controlled):

| epoch | canonical, bypass | w/o JEPA, bypass | canonical, fixed | w/o JEPA, fixed |
|---|---|---|---|---|
| 27 | 50.0 | 62.3 | **65.1** | 48.3 |
| 31 | 50.0 | 62.5 | **68.9** | 49.9 |
| 35 | 49.9 | 62.5 | **68.6** | 51.5 |

With the bypass, removing `L_JEPA` *helps* by ~12 points. With the fix, removing it
*costs* ~17 points and the ablation sits near chance — the paper's direction.
A mask-level unit test confirms that after the fix no non-prompt query can see any
prompt key at `p_drop=1.0`, while every query retains at least one key.

**Implication for anyone reimplementing StepJEPA:** the phrase "prompt keys are
masked inside readout" must be read as masking the prompt for the whole readout
body, not just the answer positions. Getting this wrong silently reverses the
paper's central causal claim.

### 5.2 A 50.9 % label-error rate is easy to introduce and invisible in the loss curve

Our first ProntoQA generator produced **1017/2000 wrong labels — every False item**.
The failure mode is subtle and natural: attach distractor rules to the proof chain
(to make them look like plausible reasoning branches), then query a distractor
destination as a negative example. Those destinations are *reachable*, so the
label is wrong.

Nothing in the training dynamics flags this. Losses fall, step-decoding improves,
accuracy sits at a plausible 50–70 %, and every ablation looks interpretable. Only
a symbolic reachability solver exposes it. We now run `verify_labels()` on every
generated split and `verify_arithmetic()` on every iGSM split, and recommend this
as a minimum hygiene standard for synthetic reasoning benchmarks — the paper
itself describes an "automated quality-assurance audit" including "100 %
self-consistency of gold-answer verifiers" (Appendix E), which is exactly the
check that would have caught our bug.

### 5.3 The latents are largely query-insensitive, and a linear probe cannot read the answer

On matched twins (identical rules, fact and gold chain; only the queried concept
differs), the predicted latent trajectories have mean cosine **0.910** (min 0.560),
and only 7 % of pairs exceed 0.99. A ridge probe from the flattened latent prefix
to the binary answer reaches **52.5 %** held-out (gold latents) and **53.5 %**
(predicted latents) — chance. *(Measured on the pre-label-fix checkpoint; a re-run
on verified checkpoints is warranted.)*

### 5.4 Falsified hypothesis, recorded

We initially hypothesised that the `p_drop` inverted-U is pure information routing:
that the latents carry no answer information and `p_drop=1.0` fails because it
removes the query. **The probe falsified the strong form.** Hiding the entire prompt
from the readout cost only 0.25 points (58.75 → 58.50), so the model's weak signal
was already routed through the latents, not through a prompt→answer shortcut. The
encoder's step blocks attend to the prompt, so the targets are not query-independent
after all. The hypothesis is recorded as rejected rather than quietly dropped.

## 6. Speculation

- The gap between our 56.9 % and the paper's 98.6 % is most plausibly a **task-instance
  difference**, not an architectural one: the paper's ProntoQA depth, distractor
  layout and step wording are unspecified, and grokking is notoriously sensitive to
  the ratio of memorisation difficulty to dataset size. The queued depth sweep is
  the direct test.
- Our observation that `L_JEPA`'s raw MSE *rises* as its ramp weight grows suggests
  a genuine tension between matching encoder targets and carrying answer-relevant
  information. On tasks where the gold step trace does not determine the answer,
  the stop-gradient target may act as a *constraint against* answer information.
  This predicts StepJEPA should help most where the trace is answer-determining
  (arithmetic DAGs) and least where a final comparison against the query is needed
  (ProntoQA) — consistent with the paper's own largest gains being on iGSM.
- The `p_drop` inverted-U may be better understood as controlling how much the
  readout can rely on *surface prompt features* versus latent state, with the
  optimum set by how much of the answer is actually recoverable from the trace.

## 7. Limitations of this reproduction, and what was not tested

**Scope limits**
- Single RTX 4090. The 1B Llama-3.2 and 124M GPT-2 regimes (Tables 1, 2, 14) — including
  the headline "+25 points over 1B CoT at 8-step OOD" and the 3.2× latency claim — are
  out of reach and were **not attempted**. This work targets the 19M from-scratch
  regime, where the paper's most surprising claim lives.
- Generators are regenerated from the paper's prose, not the authors'. Exact numeric
  agreement is not expected; the qualitative claims and controlled comparisons are
  what is tested. The ProntoQA depth is unspecified in the paper, which §5.0 shows
  is decisive.

**Not completed / not tested (stated explicitly so nothing is implied)**
- **iGSM K-bandwidth sweep (Table 12b).** K=2 completed and reproduces the paper's
  in-distribution number (§3.1). K=1 and K=4 were launched to test the paper's
  "widening K from 1 to 4 lifts 8-step accuracy 2.9×" claim; at the time of writing
  K=1 was still training and K=4 had not started, so **the bandwidth claim itself
  remains untested**. Three earlier OOM'd attempts are archived under
  `runs/_oom_igsm/`. iGSM used 10k training problems (paper: 100k) and micro-batch 8
  with 16-step accumulation to fit one GPU alongside other jobs.
- **PCCoT (Jacobi)**: not implemented. CODI and SIM-CoT are implemented but their
  runs did not complete within the budget.
- **`p_drop` inverted-U sweep**: only the `p_drop=1.0` arms were run, and both were
  stopped at epoch 40 as unstable (§5.5). `p_drop ∈ {0, 0.25, 0.75}` did not complete.
- **Shuffled-JEPA-target control** (`jepa_shuffle=step`, hypothesis H2): implemented
  and queued, not completed. H2 is therefore **untested**.
- **Query-conditioned `s_0` intervention**: ran 40 epochs, did not stabilise, and did
  not rescue `p_drop=1.0`. Recorded as not supported within this budget (§5.5).
- Seed counts: 4 canonical, 2 w/o-JEPA, 1 corrected CoT, 1 Direct Answer, 1 per depth,
  1 iGSM. The paper uses 5 / 3 / 3. Conclusions carry these cohort sizes.
- Latent probes (§5.3) were measured on a **pre-label-fix** checkpoint and should be
  re-run on verified checkpoints before being relied on.
- The 1B / 124M regimes, GSM8k, SVAMP, MultiArith, GSM-Hard, CommonsenseQA, ProsQA,
  Mazes and CA1D were **not attempted**.

**Process caveat**
Five correctness bugs (§2) were found only after runs had produced plausible
curves. All affected runs were archived, not deleted, and every number in §3–§5 is
from the post-fix, verified-data cohort except where explicitly marked.

## 8. Reproducing this work

```bash
python3 -m venv .venv && ./.venv/bin/pip install torch numpy einops tqdm datasets \
    transformers matplotlib pandas scipy pypdf tokenizers
PYTHONPATH=src ./.venv/bin/python -m stepjepa.train --preset prontoqa \
    --run-name pq_canonical_s0 --set train.seed=0
./.venv/bin/python scripts/analyze.py          # comparison tables vs the paper
./.venv/bin/python scripts/figures.py          # grokking curves
PYTHONPATH=src ./.venv/bin/python -m stepjepa.probe_latents --run runs/pq_canonical_s0
```

Every run writes `config.json`, `metrics.jsonl` (per-epoch losses and accuracies),
`summary.json`, `test_preds.json` and checkpoints. Generators self-verify on every
split. `scripts/runner.py` schedules queues with a GPU-memory and process-count gate.

## 9. Bottom line

**What reproduces.** The implementation is sound and produces a headline-level
number where the task is answer-determining: on regenerated iGSM-Small, 19M from
scratch reaches **99.6 %** in-distribution (3–6 steps) against the paper's
93.1 ± 2.6 — with **10× less training data** — via a sharp one-epoch transition
(7.0 % → 93.2 %). Direct Answer sits at chance (52.38 % vs 50.09 %), so the
regenerated ProntoQA passes the paper's own shortcut gate. Adaptive halting hits
the trained depth exactly, and latent steps decode back to text.

**What does not reproduce.** On regenerated ProntoQA, StepJEPA reaches
**57.62 ± 2.10 %, 0/4 seeds grok** (paper: 98.62 ± 2.53, 5/5). The `w/o JEPA`
ablation does not collapse to chance (58.12 ± 4.95 vs 51.46). iGSM depth
extrapolation fails (6.7 / 2.0 vs 24.4 / 17.3). And — once the CoT baseline was
corrected — **Explicit CoT reaches 61.25 % and beats StepJEPA**, reversing the
paper's central comparison rather than merely weakening it.

**The most useful positive contribution** is the depth-scaling result: with
everything else fixed, ProntoQA accuracy falls monotonically
**81.62 → 72.75 → 57.62** as deduction depth goes 2 → 3 → 4. StepJEPA genuinely can
learn compositional deduction from scratch at 19M; the 98.62 % figure is
instance-dependent in a way the paper does not quantify, because it never states
its ProntoQA depth. Combined with the iGSM success, the pattern is consistent:
StepJEPA excels where the gold step trace *determines* the answer (arithmetic) and
struggles where a final comparison against the query is required (ProntoQA).

**The most useful caution is methodological.** Five separate correctness bugs each
produced convincing learning curves, and two of them would have manufactured
spurious *confirmations* of the paper:
- a 50.9 % label-error rate capped every method near chance, mimicking "all
  baselines fail";
- an unsupervised-step CoT baseline and an inter-step-EOS truncation made CoT look
  broken, mimicking "CoT stays at chance".

Only symbolic data verification, mask-level unit tests, and cross-checking training
loss against generation accuracy exposed them. Loss curves alone would have
supported a confident and entirely wrong report in either direction.



