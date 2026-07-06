import itertools
import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from .taxonomy_utils import (
    extract_model_id,
    load_normalized_taxonomy,
    remove_placeholders,
    extract_run_id,
    jaccard_similarity,
    mean_best_match_cosine
)

def compute_taxonomy_size_divergence(
    dir_tax10,
    dir_tax32,
    embedder,
    drop_placeholders=True,
    min_real_intents=2,
    match_runs=True,
):
    """
    Compare taxonomy-10 vs taxonomy-32 for the same model.

    If match_runs=True:
        compare run i in tax10 only with run i in tax32

    If match_runs=False:
        compare all tax10 runs with all tax32 runs for the same model
    """

    def load_grouped(in_dir):
        grouped = {}

        files = [
            os.path.join(in_dir, f)
            for f in os.listdir(in_dir)
            if f.endswith("_normalized.json")
        ]

        for f in files:
            try:
                intents = load_normalized_taxonomy(f)
                if not isinstance(intents, list):
                    continue
            except Exception:
                continue

            if drop_placeholders:
                intents = remove_placeholders(intents)

            labels = [
                str(x.get("intent_name_canon", "")).strip()
                for x in intents
                if str(x.get("intent_name_canon", "")).strip()
            ]

            defs = [
                str(x.get("definition", "")).strip()
                for x in intents
                if str(x.get("definition", "")).strip()
            ]

            if len(defs) < min_real_intents:
                continue

            model_id = extract_model_id(f)
            run_id = extract_run_id(f)

            grouped.setdefault(model_id, []).append({
                "file": f,
                "run_id": run_id,
                "labels": labels,
                "definitions": defs,
                "n_real_intents": len(defs),
            })

        return grouped

    g10 = load_grouped(dir_tax10)
    g32 = load_grouped(dir_tax32)

    rows = []

    common_models = sorted(set(g10.keys()) & set(g32.keys()))

    for model_id in common_models:
        runs10 = sorted(g10[model_id], key=lambda x: x["run_id"])
        runs32 = sorted(g32[model_id], key=lambda x: x["run_id"])

        if match_runs:
            runs32_by_id = {x["run_id"]: x for x in runs32}

            for r10 in runs10:
                r32 = runs32_by_id.get(r10["run_id"])
                if r32 is None:
                    continue

                jacc = jaccard_similarity(r10["labels"], r32["labels"])
                cos_labels = mean_best_match_cosine(r10["labels"], r32["labels"], embedder)
                cos_defs = mean_best_match_cosine(r10["definitions"], r32["definitions"], embedder)

                rows.append({
                    "model_id": model_id,
                    "run_tax10": r10["run_id"],
                    "run_tax32": r32["run_id"],
                    "comparison_type": "matched_runs",
                    "jaccard_labels": jacc,
                    "cosine_labels": cos_labels,
                    "cosine_definitions": cos_defs,
                    "real_intents_tax10": r10["n_real_intents"],
                    "real_intents_tax32": r32["n_real_intents"],
                })

        else:
            for r10 in runs10:
                for r32 in runs32:
                    jacc = jaccard_similarity(r10["labels"], r32["labels"])
                    cos_labels = mean_best_match_cosine(r10["labels"], r32["labels"], embedder)
                    cos_defs = mean_best_match_cosine(r10["definitions"], r32["definitions"], embedder)

                    rows.append({
                        "model_id": model_id,
                        "run_tax10": r10["run_id"],
                        "run_tax32": r32["run_id"],
                        "comparison_type": "all_pairs",
                        "jaccard_labels": jacc,
                        "cosine_labels": cos_labels,
                        "cosine_definitions": cos_defs,
                        "real_intents_tax10": r10["n_real_intents"],
                        "real_intents_tax32": r32["n_real_intents"],
                    })

    df_pairs = pd.DataFrame(rows)

    if df_pairs.empty:
        return df_pairs, pd.DataFrame()

    df_summary = (
        df_pairs
        .groupby("model_id", as_index=False)
        .agg(
            mean_jaccard_labels=("jaccard_labels", "mean"),
            std_jaccard_labels=("jaccard_labels", "std"),
            mean_cosine_labels=("cosine_labels", "mean"),
            std_cosine_labels=("cosine_labels", "std"),
            mean_cosine_definitions=("cosine_definitions", "mean"),
            std_cosine_definitions=("cosine_definitions", "std"),
            mean_real_intents_tax10=("real_intents_tax10", "mean"),
            mean_real_intents_tax32=("real_intents_tax32", "mean"),
            n_pairs=("jaccard_labels", "count"),
        )
        .sort_values("mean_cosine_definitions", ignore_index=True)
    )

    return df_pairs, df_summary