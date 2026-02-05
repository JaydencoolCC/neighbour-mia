# export CUDA_VISIBLE_DEVICES=0
export CUDA_VISIBLE_DEVICES=3,4,5,6
export HF_ENDPOINT=https://hf-mirror.com

python attack.py --model bert \
    --dataset s1K_paraphrased \
    --model_name s1-32B-0.8



