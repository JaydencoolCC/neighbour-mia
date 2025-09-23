# export CUDA_VISIBLE_DEVICES=0
export CUDA_VISIBLE_DEVICES=0,1

python attack.py --model bert \
    --dataset s1.1K_split \
    --model_name s1.1-14B-0.8
