import json

data_config = {
    "limo-7B-0.8": "data/all_scores_limo_split_limo-7B-0.8.json",
    "limo-14B-0.8": "data/all_scores_limo_split_limo-14B-0.8.json",
    "limo-32B-0.8": "data/all_scores_limo_split_limo-32B-0.8.json",
    "s1-7B-0.8": "data/all_scores_s1K_split_s1-7B-0.8.json",
    "s1-14B-0.8": "data/all_scores_s1K_split_s1-14B-0.8.json",
    "s1-32B-0.8": "data/all_scores_s1K_split_s1-32B-0.8.json",
    "s1.1-7B-0.8": "data/all_scores_s1.1K_split_s1.1-7B-0.8.json",
    "s1.1-14B-0.8": "data/all_scores_s1.1K_split_s1.1-14B-0.8.json",
    "s1.1-32B-0.8": "data/all_scores_s1.1K_split_s1.1-32B-0.8.json",
    "s1-gemma-0.8": "data/all_scores_s1K_split_s1-gemma-0.8.json",
    "s1-llama-0.8": "data/all_scores_s1K_split_s1-llama-0.8.json",
    "s1-mistral-0.8": "data/all_scores_s1K_split_s1-mistral-0.8.json", 
    "s1K_paraphrased_s1-7B-0.8": "data/all_scores_s1K_paraphrased_s1-7B-0.8.json",
    "s1K_paraphrased_s1-14B-0.8": "data/all_scores_s1K_paraphrased_s1-14B-0.8.json",
    "s1K_paraphrased_s1-32B-0.8": "data/all_scores_s1K_paraphrased_s1-32B-0.8.json"
}


data_path = data_config["s1K_paraphrased_s1-32B-0.8"]

data = json.load(open(data_path, "r"))

# input, label, scores

# get auc and tpr at fpr 1%
def compute_auc_tpr_fpr(labels, scores, fpr_threshold=0.01):
    from sklearn.metrics import roc_curve, auc
    import numpy as np

    fpr, tpr, thresholds = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)

    # find tpr at given fpr threshold
    if np.max(fpr) < fpr_threshold:
        tpr_at_fpr = tpr[-1]
    else:
        tpr_at_fpr = tpr[np.where(fpr <= fpr_threshold)[0][-1]]

    return roc_auc, tpr_at_fpr


neighbors_scores = []
labels = []

for item in data:
    labels.append(item['label'])
    #compute neighbors score
    scores = item['scores']
    orignal_score = scores['original_text']
    sample_neighbors = [v for k, v in scores.items() if k != 'original_text']
    mean_neighbor_score = sum(sample_neighbors) / len(sample_neighbors)
    neighbors_scores.append(orignal_score - mean_neighbor_score)

roc_auc, tpr_at_fpr = compute_auc_tpr_fpr(labels, [-s for s in neighbors_scores])
print(f"ROC AUC: {roc_auc:.3f}, TPR at FPR 1%: {tpr_at_fpr:.3f}")
# import pdb; pdb.set_trace()