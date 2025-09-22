# export CUDA_VISIBLE_DEVICES=0
export CUDA_VISIBLE_DEVICES=1,2

python attack.py --model bert \
    --dataset s1K_split \
    --model_name s1-14B-0.8
