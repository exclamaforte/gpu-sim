#!/bin/bash
cd /home/gabe/Documents/gpu-sim/.lab/wt/gpu-s2vc/experiments/gpu-sim-s2vc
unset CUDA_VISIBLE_DEVICES
export NCCL_MULTI_RANK_GPU_ENABLE=1 LAB_SPEC=b300_8x8.json RANKS=8
./run.sh > .lab_tmp_run8f.log 2>&1
echo "real_rc=$?" >> .lab_tmp_run8f.log
