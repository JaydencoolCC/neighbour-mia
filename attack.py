from transformers import BertForMaskedLM, BertTokenizer, GPT2LMHeadModel, GPT2Tokenizer, DistilBertForMaskedLM, DistilBertTokenizer, RobertaForMaskedLM, RobertaTokenizer
import torch
import pandas as pd
from tqdm import tqdm
import math
import operator
from heapq import nlargest
import argparse
import pickle
import time
from datasets import load_dataset, load_from_disk, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import json


parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default='bert', choices=['bert', 'distilbert', 'roberta'])
parser.add_argument('--dataset', type=str, default='limo_split')
parser.add_argument('--model_name', type=str, default='limo-7B-0.8')
args = parser.parse_args()

model_path_dict = {
    "s1-32B-0.9": "/mnt/sharedata/ssd_large/users/zhanghx/models/reasoner/32B/s1K-32B-0.9/model",
    "s1-32B-0.8": "/mnt/sharedata/hdd/users/zhanghx/ssd_large/users/zhanghx/models/reasoner/32B/s1K-32B-0.8/model",
    "s1-32B-0.7": "/mnt/sharedata/ssd_large/users/zhanghx/models/reasoner/32B/s1K-32B-0.7/model",
    "s1-32B-0.6": "/mnt/sharedata/ssd_large/users/zhanghx/models/reasoner/32B/s1K-32B-0.6/model",
    "s1.1-32B-0.8": "/mnt/sharedata/ssd_large/users/zhanghx/models/reasoner/32B/s1.1K-32B-0.8/model",
    "limo-32B-0.8": "/mnt/sharedata/ssd_large/users/zhanghx/models/reasoner/32B/limo-32B-0.8/model",
    "s1-14B-0.8": "/mnt/sharedata/hdd/users/zhanghx/ssd_large/users/zhanghx/models/reasoner/different-sized/Qwen2.5-14B-Instruct/s1K/model",
    "s1-7B-0.8": "/mnt/sharedata/hdd/users/zhanghx/ssd_large/users/zhanghx/models/reasoner/different-sized/Qwen2.5-7B-Instruct/s1K/model",
    "limo-14B-0.8":"/mnt/sharedata/hdd/zhanghx/reason/limo_14B",
    "s1.1-14B-0.8":"/mnt/sharedata/hdd/zhanghx/reason/s1.1k_14B",
    "limo-7B-0.8": "/mnt/sharedata/hdd/zhanghx/reason/7B_new/limo_7B",
    "s1-7B-0.8": "/mnt/sharedata/hdd/users/zhanghx/ssd_large/users/zhanghx/models/reasoner/different-sized/Qwen2.5-7B-Instruct/s1K/model",
    "s1-gemma-0.8" : "/mnt/sharedata/ssd_large/users/zhanghx/2026iclr/models/s1_gemma/model",
    "s1-llama-0.8": "/mnt/sharedata/ssd_large/users/zhanghx/2026iclr/models/s1_llama/model",
    # "s1_Phi-0.8": "/mnt/sharedata/ssd_large/users/zhanghx/2026iclr/models/s1_Phi/model",
    "s1_Phi-0.8": "/mnt/sharedata/ssd_large/users/zhanghx/2026iclr/models/s1_Phi/new",
    "s1_Phi3-0.8": "/mnt/sharedata/ssd_large/users/zhanghx/2026iclr/models/s1_Phi3/model",
    "s1-qwen7b-epoch3": "/mnt/sharedata/ssd_large/users/zhanghx/2026iclr/models/Qwen2.5-7B-Instruct/epoch_3",
    "s1-qwen7b-epoch4": "/mnt/sharedata/ssd_large/users/zhanghx/2026iclr/models/Qwen2.5-7B-Instruct/epoch_4",
    "s1-qwen7b-lr3": "/mnt/sharedata/ssd_large/users/zhanghx/2026iclr/models/Qwen2.5-7B-Instruct/lr_3/model",
    "s1-qwen7b-lr4": "/mnt/sharedata/ssd_large/users/zhanghx/2026iclr/models/Qwen2.5-7B-Instruct/lr_4",
    # "s1-qwen7b-lr6": "/mnt/sharedata/ssd_large/users/zhanghx/2026iclr/models/Qwen2.5-7B-Instruct/lr_6",
    "s1-qwen7b-lr6": "/mnt/sharedata/ssd_large/users/zhanghx/2026iclr/models/Qwen2.5-7B-Instruct/learn6/model",
    "s1-mistral-0.8": "/mnt/sharedata/ssd_large/users/zhanghx/2026iclr/models/s1-mistral/model",
    "s1-lora-7B": "/mnt/sharedata/ssd_large/users/zhanghx/2026iclr/models/s1-qwen-lora/merged"
    }

# "s1K_split", "s1.1K_split", "limo_split"
def load_reasoning_data(dataset_name):
        """Load and preprocess custom reasoning dataset."""
        print(f"Loading reasoning dataset from: {dataset_name}")
        data_config = {
            "s1K_split": "/mnt/sharedata/hdd/users/zhanghx/ssd2/zhanghx/dataset/s1K_tokenized",
            "s1.1K_split": "/mnt/sharedata/hdd/users/zhanghx/ssd2/zhanghx/dataset/s1K-1.1_tokenized",
            "limo_split": "/mnt/sharedata/hdd/users/zhanghx/ssd2/zhanghx/dataset/LIMO_tokenized",
            "s1K_paraphrased": "/mnt/sharedata/hdd/users/zhanghx/ssd2/zhanghx/dataset/s1K_tokenized_paraphrased"
        }
        dataset = load_from_disk(data_config[dataset_name])
        print("dataset_name: ", data_config[dataset_name])
        
        if dataset_name in ["s1K_split", "s1.1K_split", "s1K_paraphrased"]:
            dataset = dataset['train']
        
        train_test_split = dataset.train_test_split(train_size=0.8, seed=42, shuffle=True)
        train_dataset = train_test_split['train']
        test_dataset =  train_test_split['test']
        print(f"train dataset: {len(train_dataset)} test_dataset: {len(test_dataset)}")
        member = train_dataset
        non_member = test_dataset
        sample_num = len(non_member)
        # choose first sample_num from member
        # member = member.select(range(sample_num))
        
        data_dic_list = []
        for i in range(sample_num):
            member_ex = member[i]
            # non_member_ex = non_member[i]
            data_dic_list.append({
                "input": member_ex['question'],
                "label": 1
            })
        for i in range(sample_num):
            non_member_ex = non_member[i]
            data_dic_list.append({
                "input": non_member_ex['question'],
                "label": 0
            })
        # Convert to list of dictionaries
        # data = DataProcessor.convert_huggingface_data_to_list_dic(dataset)
        
        data = data_dic_list
        print(f"Loaded {len(data)} samples from reasoning dataset")
        return data

attack_model = AutoModelForCausalLM.from_pretrained(
    model_path_dict[args.model_name],
    torch_dtype="bfloat16",
    device_map="auto",
)
try:
    attack_tokenizer = AutoTokenizer.from_pretrained(
        model_path_dict[args.model_name]
    )
except Exception as exc:
    print(f"Fast tokenizer load failed, falling back to slow tokenizer: {exc}")
    attack_tokenizer = AutoTokenizer.from_pretrained(
        model_path_dict[args.model_name],
        use_fast=False,
        trust_remote_code=True,
    )
attack_tokenizer.pad_token = attack_tokenizer.eos_token
attack_model.eval()
print("model path: ", model_path_dict[args.model_name])
    
if args.model == 'bert':
    # search_tokenizer = BertTokenizer.from_pretrained('google-bert/bert-base-uncased', trust_remote_code=True)
    # search_model = BertForMaskedLM.from_pretrained('google-bert/bert-base-uncased', trust_remote_code=True)
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    search_tokenizer = AutoTokenizer.from_pretrained(
        'google-bert/bert-base-uncased',
        trust_remote_code=True,
    )
    search_model = AutoModelForMaskedLM.from_pretrained(
        'google-bert/bert-base-uncased',
        trust_remote_code=True,
    )
    # if torch.cuda.is_available():
    search_model = search_model.to('cuda')
    
print(search_model)


token_dropout = torch.nn.Dropout(p=0.7)


# if args.dataset == 'limo':
#     dataset = load_from_disk("/mnt/sharedata/hdd/users/zhanghx/ssd2/zhanghx/dataset/LIMO_tokenized")
#     train_test_split = dataset.train_test_split(train_size=0.8, seed=42, shuffle=True)
#     train_dataset = train_test_split['train']
#     test_dataset =  train_test_split['test']
#     print(f"train dataset: {len(train_dataset)} test_dataset: {len(test_dataset)}")
#     members = train_dataset
#     non_members = test_dataset
    
dataset = load_reasoning_data(args.dataset)

def generate_neighbours(text, num_word_changes=1):
    # text_tokenized = search_tokenizer(text, padding = True, truncation = True, max_length = 512, return_tensors='pt').input_ids.to('cuda:1')
    text_tokenized = search_tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors='pt'
    ).input_ids
    model_device = next(search_model.parameters()).device
    text_tokenized = text_tokenized.to(model_device)
    
    # text_tokenized = search_tokenizer(text, padding = True, return_tensors='pt').input_ids
    
    original_text = search_tokenizer.batch_decode(text_tokenized)[0]

    candidate_scores = dict()
    replacements = dict()

    for target_token_index in list(range(len(text_tokenized[0,:])))[1:]:

        target_token = text_tokenized[0,target_token_index]
        embeds = search_model.bert.embeddings(text_tokenized)
        embeds = torch.cat((embeds[:,:target_token_index,:], token_dropout(embeds[:,target_token_index,:]).unsqueeze(dim=0), embeds[:,target_token_index+1:,:]), dim=1)
        
        token_probs = torch.softmax(search_model(inputs_embeds=embeds).logits, dim=2)

        original_prob = token_probs[0,target_token_index, target_token]

        top_probabilities, top_candidates = torch.topk(token_probs[:,target_token_index,:], 10, dim=1)

        for cand, prob in zip(top_candidates[0], top_probabilities[0]):
            if not cand == target_token:
                alt = torch.cat(
                    (
                        text_tokenized[:,:target_token_index],
                        torch.LongTensor([cand]).unsqueeze(0).to(text_tokenized.device),
                        text_tokenized[:,target_token_index+1:],
                    ),
                    dim=1,
                )
                alt_text = search_tokenizer.batch_decode(alt)[0]
                candidate_scores[alt_text] = prob/(1-original_prob)
                replacements[(target_token_index, cand)] = prob/(1-original_prob)    
    highest_scored_texts = nlargest(100, candidate_scores, key = candidate_scores.get)

    return highest_scored_texts


def get_logprob(text):
    # text_tokenized = attack_tokenizer(text, padding = True, truncation = True, max_length = 512, return_tensors='pt').input_ids.to('cuda:0')
    text_tokenized = attack_tokenizer(text, padding = True, return_tensors='pt').input_ids.to(attack_model.device) 
    logprob = - attack_model(text_tokenized, labels=text_tokenized).loss.item()
    return logprob


def get_logprob_batch(text):
    text_tokenized = attack_tokenizer(text, padding = True, truncation = True, max_length = 512, return_tensors='pt').input_ids.to('cuda:0')

    ce_loss = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=attack_tokenizer.pad_token_id)
    logits = attack_model(text_tokenized, labels=text_tokenized).logits[:,:-1,:].transpose(1,2)
    manual_logprob = - ce_loss(logits, text_tokenized[:,1:])
    mask = manual_logprob!=0
    manual_logprob_means = (manual_logprob*mask).sum(dim=1)/mask.sum(dim=1)
    return manual_logprob_means.tolist()

all_sample = []



# 预处理：提前对所有文本进行 tokenization 和 decoding
dataset_list = list(dataset)  # 转换为列表
preprocessed_data = []

for data in dataset_list:
    text = data['input']
    tok_orig = search_tokenizer(text, padding=True, return_tensors='pt', truncation=True, max_length=512).input_ids
    orig_dec = search_tokenizer.batch_decode(tok_orig)[0].replace(" [SEP]", " ").replace("[CLS] ", " ")
    preprocessed_data.append((data, tok_orig, orig_dec))


for data, tok_orig, orig_dec in tqdm(preprocessed_data):
    attack_model.eval()
    search_model.eval()
    text=data['input']

    # # tok_orig = search_tokenizer(text, padding = True, truncation = True, max_length = 512, return_tensors='pt').input_ids.to('cuda:1')
    # tok_orig = search_tokenizer(text, padding = True, return_tensors='pt', truncation = True, max_length = 512).input_ids
    # orig_dec = search_tokenizer.batch_decode(tok_orig)[0].replace(" [SEP]", " ").replace("[CLS] ", " ")

    scores = dict()
    # scores[f'original_text: {orig_dec}'] = get_logprob(orig_dec)
    scores["original_text"] = get_logprob(orig_dec)

    with torch.no_grad():
        neighbours = generate_neighbours(text)
        # for n in neighbours:
        #     n = n.replace(" [SEP]", " ").replace("[CLS] ", " ")
        #     scores[n] = get_logprob(n)
        
        # 批量字符串替换
        cleaned_neighbours = [n.replace(" [SEP]", " ").replace("[CLS] ", " ") for n in neighbours]
        
        # 逐个计算得分（保持原逻辑）
        for n in cleaned_neighbours:
            scores[n] = get_logprob(n)

    # all_scores.append(scores)
    all_sample.append({
        "scores": scores,
        "label": data['label'],
        "input": data['input']
    })
    
with open(f'all_scores_{args.dataset}_{args.model_name}.json', 'w') as file:
    json.dump(all_sample, file, ensure_ascii=False)

