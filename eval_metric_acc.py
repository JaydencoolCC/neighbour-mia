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

# import pdb; pdb.set_trace()
# construct val set with 50 members and 50 non-members
# randomly sample 50 members and 50 non-members
import random
random.seed(42)
member_indices = [i for i, label in enumerate(labels) if label == 1]
non_member_indices = [i for i, label in enumerate(labels) if label == 0]
val_member_indices = random.sample(member_indices, 50)
val_non_member_indices = random.sample(non_member_indices, 50)
val_indices = val_member_indices + val_non_member_indices
val_labels = [labels[i] for i in val_indices]
val_scores = [neighbors_scores[i] for i in val_indices]

test_indices = [i for i in range(len(labels)) if i not in val_indices]
test_labels = [labels[i] for i in test_indices]
test_scores = [neighbors_scores[i] for i in test_indices]
# test_scores = [neighbors_scores[i] for i in range(len(labels)) if i not in val_indices]
# test_labels = [labels[i] for i in range(len(labels)) if i not in val_indices]

# import pdb; pdb.set_trace()
# get best threshold on val set by maximizing the best accuracy
best_acc = 0
best_threshold = 0
val_scores = [-s for s in val_scores]
for threshold in val_scores:
    preds = [1 if s >= threshold else 0 for s in val_scores]
    acc = sum([1 if p == l else 0 for p, l in zip(preds, val_labels)]) / len(val_labels)
    if acc > best_acc:
        best_acc = acc
        best_threshold = threshold
print(f"Best threshold on val set: {best_threshold:.3f}, Best accuracy: {best_acc:.3f}")

# evaluate on the test set        
preds = [1 if -s >= best_threshold else 0 for s in test_scores]
test_acc = sum([1 if p == l else 0 for p, l in zip(preds, test_labels)]) / len(test_labels)
FPR = sum([1 if p == 1 and l == 0 else 0 for p, l in zip(preds, test_labels)]) / sum([1 if l == 0 else 0 for l in test_labels])
TPR = sum([1 if p == 1 and l == 1 else 0 for p, l in zip(preds, test_labels)]) / sum([1 if l == 1 else 0 for l in test_labels])
print(f"Test accuracy: {test_acc:.3f}")
print(f"Test FPR: {FPR:.3f}, Test TPR: {TPR:.3f}")




# roc_auc, tpr_at_fpr = compute_auc_tpr_fpr(labels, [-s for s in neighbors_scores])
# print(f"ROC AUC: {roc_auc:.3f}, TPR at FPR 1%: {tpr_at_fpr:.3f}")
# import pdb; pdb.set_trace()