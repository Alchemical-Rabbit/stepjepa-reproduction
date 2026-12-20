#!/usr/bin/env bash
# Queue A: canonical StepJEPA ProntoQA cohort (Table 6, p_drop=0.50, WD 0.05, 60 ep)
cd /data/repos/qwen4-research/stepjepa
export PYTHONPATH=src
for s in 0 1 2 3 4; do
  ./.venv/bin/python -m stepjepa.train --preset prontoqa \
    --run-name pq_canonical_s$s --set train.seed=$s \
    > logs/pq_canonical_s$s.log 2>&1
done
echo QUEUE_A_DONE
