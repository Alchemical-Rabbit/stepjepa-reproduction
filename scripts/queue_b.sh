#!/usr/bin/env bash
# Queue B: causal ablation (lambda_J=0) and the p_drop=0 control cohort
cd /data/repos/qwen4-research/stepjepa
export PYTHONPATH=src
for s in 0 1 2; do
  ./.venv/bin/python -m stepjepa.train --preset prontoqa \
    --run-name pq_nojepa_s$s --set train.seed=$s stepjepa.jepa_on=false \
    > logs/pq_nojepa_s$s.log 2>&1
done
for s in 0 1 2; do
  ./.venv/bin/python -m stepjepa.train --preset prontoqa \
    --run-name pq_pdrop0_s$s --set train.seed=$s stepjepa.p_drop=0.0 train.wd=0.02 \
    > logs/pq_pdrop0_s$s.log 2>&1
done
echo QUEUE_B_DONE
