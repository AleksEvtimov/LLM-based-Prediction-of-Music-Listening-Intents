import os
import json
import itertools
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from .taxonomy_utils import (
    load_normalized_taxonomy,
    extract_model_id,
    extract_run_id,
    jaccard_similarity,
    mean_best_match_cosine,
    remove_placeholders
)

def compute_within_model_consistency(
    in_dir,
    embedder,
    drop_placeholders=True,
    min_real_intents=2,
):
    """
    Computes pairwise intra-model agreement across runs:
    - Jaccard on canonical labels
    - cosine similarity on canonical labels
    - cosine similarity on definitions
    """
    files = [
        os.path.join(in_dir, f)
        for f in os.listdir(in_dir)
        if f.endswith("_normalized.json")
    ]

    if not files:
        raise ValueError(f"No normalized taxonomy files found in {in_dir}")

    rows = []

    grouped = {}
    for f in files:
        try:
            tax = load_normalized_taxonomy(f)
            if not isinstance(tax, list):
                continue
        except Exception:
            continue
        model_id = extract_model_id(f)
        grouped.setdefault(model_id, []).append(f)

    for model_id, model_files in grouped.items():
        model_files = sorted(model_files, key=extract_run_id)

        for file_a, file_b in itertools.combinations(model_files, 2):
            run_a = extract_run_id(file_a)
            run_b = extract_run_id(file_b)

            tax_a = load_normalized_taxonomy(file_a)
            tax_b = load_normalized_taxonomy(file_b)

            if drop_placeholders:
                tax_a = remove_placeholders(tax_a)
                tax_b = remove_placeholders(tax_b)

            labels_a = [
                x["intent_name_canon"]
                for x in tax_a
                if str(x.get("intent_name_canon", "")).strip()
            ]
            labels_b = [
                x["intent_name_canon"]
                for x in tax_b
                if str(x.get("intent_name_canon", "")).strip()
            ]

            defs_a = [
                x["definition"]
                for x in tax_a
                if str(x.get("definition", "")).strip()
            ]
            defs_b = [
                x["definition"]
                for x in tax_b
                if str(x.get("definition", "")).strip()
            ]

            if len(defs_a) < min_real_intents or len(defs_b) < min_real_intents:
                continue

            jacc = jaccard_similarity(labels_a, labels_b)
            cos_labels = mean_best_match_cosine(labels_a, labels_b, embedder)
            cos_def = mean_best_match_cosine(defs_a, defs_b, embedder)

            rows.append({
                "model_id": model_id,
                "run_a": run_a,
                "run_b": run_b,
                "real_intents_a": len(defs_a),
                "real_intents_b": len(defs_b),
                "jaccard_labels": jacc,
                "cosine_labels": cos_labels,
                "cosine_definitions": cos_def,
            })

    df_pairs = pd.DataFrame(rows)

    if df_pairs.empty:
        return df_pairs, pd.DataFrame()

    df_pairs = df_pairs.sort_values(["model_id", "run_a", "run_b"], ignore_index=True)

    df_summary = (
        df_pairs
        .groupby("model_id", as_index=False)
        .agg(
            mean_jaccard_labels=("jaccard_labels", "mean"),
            mean_cosine_labels=("cosine_labels", "mean"),
            mean_cosine_definitions=("cosine_definitions", "mean"),
            std_jaccard_labels=("jaccard_labels", "std"),
            std_cosine_labels=("cosine_labels", "std"),
            std_cosine_definitions=("cosine_definitions", "std"),
            mean_real_intents_a=("real_intents_a", "mean"),
            mean_real_intents_b=("real_intents_b", "mean"),
            n_pairs=("jaccard_labels", "count"),
        )
        .sort_values("mean_jaccard_labels", ignore_index=True)
    )

    return df_pairs, df_summary