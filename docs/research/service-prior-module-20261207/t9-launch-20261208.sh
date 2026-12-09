#!/bin/bash
W=/home/u2024110110/Code/Repos/interface-health-runs/prior-module-a868974
S=/home/u2024110110/Code/Repos/interface-health/outputs/service
PREP=$S/model-task9-prepared-20261208-v3-refilter
PY=/home/u2024110110/miniconda3/envs/interface/bin/python
L=$W/outputs/service/t9-launch-20261208
cd $W
declare -A CFG=( [a0]=tt_temporal_prior_gpu_b_v1 [b1]=tt_temporal_prior_gru_gaf_gpu_b_v1 [b2]=tt_temporal_prior_gru_gaf_const_gpu_b_v1 [c1]=tt_temporal_prior_gru_gpg_h_gpu_b_v1 [c2]=tt_temporal_prior_gru_gpg_c_gpu_b_v1 [c3]=tt_temporal_prior_gru_gpg_random_gpu_b_v1 )
for seed in 1 2 42; do
 for arm in a0 b1 b2 c1 c2 c3; do
  OUT=$W/outputs/service/t9-$arm-seed$seed-20261208-a
  echo "[$(date -Is)] START $arm seed$seed" >> $L/progress.log
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$W $PY scripts/service_temporal_model.py --config configs/service/${CFG[$arm]}.json --prepared $PREP --output $OUT --tracking-uri sqlite:///$L/mlflow-t9.db --method gru --seed $seed > $L/$arm-seed$seed.log 2>&1
  RC=$?
  echo "[$(date -Is)] END $arm seed$seed exit=$RC" >> $L/progress.log
 done
done
echo "[$(date -Is)] ALL_DONE" >> $L/progress.log
