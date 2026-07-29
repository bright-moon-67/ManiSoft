export CUDA_VISIBLE_DEVICES=0

glo=1.0
rela=0.15
thre=0.3
weight=1.0
work_dir=work_dirs/rl_train/glo${glo}_rela${rela}_thre${thre}_weight${weight}
mkdir -p ${work_dir}
python scripts/rl_train/main.py \
    --work-dir ${work_dir} \
    --config configs/train/rl_train.yaml \
    --overwrite_configs environment.global_weight=${glo},environment.relative_weight=${rela},environment.reward_change_threshold=${thre},environment.reward_change_weight=${weight} \
    --env-parallel-num 128 \
    --total-timesteps 160000000 \
