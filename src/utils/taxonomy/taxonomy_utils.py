import os
import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def load_normalized_taxonomy(path):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj["intents"]

def extract_model_id(filename):
    stem = os.path.basename(filename)
    stem = stem.replace("taxonomy_10_", "")
    stem = stem.replace("taxonomy_32_", "")
    stem = stem.replace("taxonomy_", "")
    stem = stem.split("_run")[0]
    return stem

def extract_run_id(filename):
    stem = os.path.basename(filename)
    run_part = stem.split("_run")[-1]
    run_id = run_part.split("_")[0]
    return int(run_id)

def jaccard_similarity(labels_a, labels_b):
    a = set(labels_a)
    b = set(labels_b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return np.nan
    return len(a & b) / len(a | b)


def mean_best_match_cosine(defs_a, defs_b, embedder):
    """
    Embed two definition sets, compute cosine similarity matrix,
    then for each definition in A take best match in B and average.
    Symmetrize by averaging A->B and B->A.
    """

    if len(defs_a) == 0 or len(defs_b) == 0:
        return np.nan

    emb_a = embedder.encode(defs_a, convert_to_numpy=True)
    emb_b = embedder.encode(defs_b, convert_to_numpy=True)

    sim = cosine_similarity(emb_a, emb_b)

    a_to_b = sim.max(axis=1).mean()
    b_to_a = sim.max(axis=0).mean()

    return float((a_to_b + b_to_a) / 2.0)

def remove_placeholders(intents):
    return [
        x for x in intents
        if not str(x.get("intent_name", "")).startswith("placeholder")
    ]