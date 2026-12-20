#!/usr/bin/env bash
# Queue C: matched text baselines (Explicit CoT, Direct Answer)
cd /data/repos/qwen4-research/stepjepa
export PYTHONPATH=src
for s in 0 1 2; do
  ./.venv/bin/python -m stepjepa.train --preset prontoqa \
    --run-name pq_cot_s$s --set train.seed=$s method=cot \
    > logs/pq_cot_s$s.log 2>&1
done
for s in 0 1 2; do
  ./.venv/bin/python -m stepjepa.train --preset prontoqa \
    --run-name pq_direct_s$s --set train.seed=$s method=direct \
    > logs/pq_direct_s$s.log 2>&1
done
echo QUEUE_C_DONE
