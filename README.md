# StepJEPA — independent reproduction and extension

Independent reimplementation of **StepJEPA: Step-Level Joint-Embedding Prediction as
a Paradigm for Adaptive Latent Reasoning in Language Models**
([arXiv:2611.40377v1](https://arxiv.org/abs/2611.40377), Elshabrawy, Utiyama, Aji),
built **from the paper alone** — the authors' code was never fetched or read.

Run on a single RTX 4090 (24 GB), so this targets the paper's **19M from-scratch**
regime, where its most surprising claim lives. The 1B / 124M regimes were not attempted.

> **Start here → [`notes/REPORT.md`](notes/REPORT.md)** — the final research report.
> Running lab notebook, including every bug and restart → [`notes/EXPERIMENT_LOG.md`](notes/EXPERIMENT_LOG.md).

---

## Results at a glance

Test accuracy at the **best-validation epoch** (the paper's own checkpoint-selection
protocol), on generators verified by a symbolic solver.

| claim | paper | ours | verdict |
|---|---|---|---|
| iGSM-Small in-distribution (3–6 step), 19M scratch | 93.1 ± 2.6 | **99.6** | **reproduced & exceeded** (10× less data) |
| Direct Answer at chance | 50.09 ± 1.45 | **52.38** | **reproduced** |
| Adaptive halting, `NFE = 1+T̂M+N_ans` | — | halts 4/4 hops, NFE ≈ 13 | **reproduced** |
| Latent steps decodable on demand | — | chain fidelity 52.7 % | **reproduced** |
| **ProntoQA grokking, 5/5 seeds** | 98.62 ± 2.53 | **57.62 ± 2.10, 0/4** | **not reproduced** |
| `w/o JEPA` collapses to chance | 51.46 ± 1.20 | **58.12 ± 4.95** | **not reproduced** |
| Explicit CoT stays at chance | 49.29 ± 1.45 | **61.25** | **not reproduced** |
| iGSM OOD 8-/10-step | 24.4 / 17.3 | **7.7 / 2.3** | **not reproduced** |

**Original findings** (detail in report §5):

- **Depth is the dominant variable.** Everything else fixed, ProntoQA accuracy falls
  monotonically **81.62 → 72.75 → 57.62** for depth 2 → 3 → 4. The paper never states
  its ProntoQA depth.
- **The StepJEPA-vs-CoT ordering flips with depth**: at depth 2 StepJEPA wins
  (81.62 vs 76.75); by depth 4 CoT wins (61.25 vs 57.62). The paper's advantage is
  real but depth-limited.
- **`p_drop` must mask the prompt for every non-prompt readout query.** Masking only
  answer queries lets the readout's latents relay the prompt, and **reverses the sign
  of the JEPA ablation**.
- **A 50.9 % label-error rate is invisible in the loss curve**, and two CoT baseline
  bugs would each have manufactured a *spurious confirmation* of the paper.

---

## Navigation

| I want… | go to |
|---|---|
| the final report (reproduced / not reproduced / original / speculation) | [`notes/REPORT.md`](notes/REPORT.md) |
| the chronological notebook: bugs, restarts, hypothesis changes | [`notes/EXPERIMENT_LOG.md`](notes/EXPERIMENT_LOG.md) |
| aggregated comparison tables vs the paper | [`notes/results_snapshot.json`](notes/results_snapshot.json) |
| figures | [`notes/figs/grokking_curves.png`](notes/figs/grokking_curves.png), [`notes/figs/bandwidth.png`](notes/figs/bandwidth.png) |
| the model (4 roles, JEPA, SIGReg, halting, rollouts) | [`src/stepjepa/model.py`](src/stepjepa/model.py) |
| the shared causal backbone | [`src/stepjepa/backbone.py`](src/stepjepa/backbone.py) |
| loss assembly (Eq. 1) | [`src/stepjepa/objectives.py`](src/stepjepa/objectives.py), [`src/stepjepa/losses.py`](src/stepjepa/losses.py) |
| hyperparameter presets traced to paper tables | [`src/stepjepa/config.py`](src/stepjepa/config.py) |
| task generators **with self-verification guards** | [`src/stepjepa/data/prontoqa.py`](src/stepjepa/data/prontoqa.py), [`src/stepjepa/data/igsm.py`](src/stepjepa/data/igsm.py) |
| baselines (CoT, Direct, CODI, SIM-CoT) | [`src/stepjepa/baselines.py`](src/stepjepa/baselines.py), `text_loss` in [`objectives.py`](src/stepjepa/objectives.py) |
| training / evaluation driver | [`src/stepjepa/train.py`](src/stepjepa/train.py) |
| mechanistic probes | [`src/stepjepa/probe_latents.py`](src/stepjepa/probe_latents.py), [`probe_query_independence.py`](src/stepjepa/probe_query_independence.py) |
| a specific experiment's config + metrics | `runs/<name>/` (see below) |
| the paper itself | [`papers/stepjepa.pdf`](papers/stepjepa.pdf) (34 pages) |

### Report map

| § | contents |
|---|---|
| 0 | summary table |
| 1 | method implemented; **1.1 declared deviations** |
| 2 | the five correctness bugs and how each was caught |
| 3 | **reproduced** findings |
| 4 | **unsuccessful** reproductions |
| 5 | **original** findings (incl. 5.4 a falsified hypothesis) |
| 6 | **speculation** |
| 7 | limitations and an explicit **not-tested** list |
| 8–9 | reproduction commands, bottom line |

---

## Repository layout

```
src/stepjepa/        implementation (model, backbone, losses, objectives, train, probes)
src/stepjepa/data/   ProntoQA + iGSM generators, tokenisation/batching, verify guards
scripts/             analyze.py (tables), figures.py (plots), runner.py (GPU-gated queue)
tasks/               experiment queues as JSON, in the order they were run
notes/               REPORT.md, EXPERIMENT_LOG.md, figures, results snapshot
papers/              the target paper (PDF + HTML)
runs/<name>/         config.json, metrics.jsonl, summary.json, test_preds.json
runs/_*/             ARCHIVED invalid / failed / incomplete runs — not results
logs/                stdout per run and per queue
```

**Every run is reproducible from its own `runs/<name>/config.json`.** Checkpoints
(`best.pt`, `last.pt`), `.venv/` and the tokenizer cache are gitignored, so the repo
carries code, configs, measurements and notes rather than weights.

### Archived runs are kept, not deleted

Five correctness bugs were found *after* runs had produced plausible curves. Those
runs are preserved so the record shows what was measured and why it was discarded:

| directory | why invalid |
|---|---|
| `runs/_invalid_prefix/` | readout dropped the final predicted latent; crash bugs |
| `runs/_invalid_pdrop_bypass/` | `p_drop` masked only answer queries (bypass) |
| `runs/_invalid_labels/` | generator had 50.9 % wrong labels |
| `runs/_invalid_cot_baseline/` | CoT steps unsupervised; inter-step EOS truncated generation |
| `runs/_oom_igsm/` | iGSM OOM attempts at larger micro-batches |
| `runs/_partial_pdrop10_unstable/` | `p_drop=1.0` arms, stopped at 40 epochs (unstable) |
| `runs/_restarted_priority/`, `runs/_stopped_at_winddown/` | scheduling restarts / incomplete at wind-down |

---

## Quickstart

```bash
python3 -m venv .venv
./.venv/bin/pip install torch numpy einops tqdm datasets transformers \
    matplotlib pandas scipy pypdf tokenizers

# one run (ProntoQA, 19M from scratch, Table 16 protocol)
PYTHONPATH=src ./.venv/bin/python -m stepjepa.train \
    --preset prontoqa --run-name pq_canonical_s0 --set train.seed=0

# comparison tables and figures
./.venv/bin/python scripts/analyze.py
./.venv/bin/python scripts/figures.py

# mechanistic probes on a trained checkpoint
PYTHONPATH=src ./.venv/bin/python -m stepjepa.probe_latents --run runs/pq_canonical_s0
PYTHONPATH=src ./.venv/bin/python -m stepjepa.probe_query_independence --run runs/pq_canonical_s0

# a whole queue, gated on free GPU memory and process count
./.venv/bin/python scripts/runner.py tasks/priority.json --concurrency 3 --need-mb 8000
```

Any config field is overridable: `--set stepjepa.K=4 data.depth=2 train.epochs=120`.
Presets: `--preset prontoqa` (Table 16 "19M Scratch / ProntoQA") and `--preset igsm`.

Measured cost on one RTX 4090: StepJEPA ≈ 26 s/epoch solo (≈ 58 s at 3-way
concurrency, ~7 GB each); text baselines ≈ 6 s/epoch. A 60-epoch ProntoQA run is
~30 min solo.

---

## Caveats worth knowing before reading the numbers

- **Generators are regenerated from the paper's prose, not the authors'.** ProntoQA
  depth, distractor layout and step wording are unspecified in the paper; §5.0 shows
  depth is decisive. Exact numeric agreement is not expected — the controlled
  comparisons are what this tests.
- **iGSM used 10k training problems** (paper: 100k) and micro-batch 8 with 16-step
  accumulation, to fit one GPU. In-distribution accuracy still matched; OOD did not.
- **Not tested:** the K-bandwidth sweep (Table 12b — K=2 done, K=1/K=4 incomplete),
  PCCoT, the shuffled-JEPA-target control, `p_drop ∈ {0, 0.25, 0.75}`, and all 1B/124M
  benchmarks. Report §7 lists these explicitly.
- **Seed counts** are below the paper's (4 canonical, 2 ablation, 1 per baseline/depth).
  Conclusions carry those cohort sizes.
- Latent probes in §5.3 were measured on a pre-label-fix checkpoint and should be
  re-run before being relied on.
