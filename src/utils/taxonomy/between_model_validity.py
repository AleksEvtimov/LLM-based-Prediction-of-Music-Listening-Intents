import os
import json
import itertools
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from .taxonomy_utils import (
    load_normalized_taxonomy,
    extract_model_id,
    mean_best_match_cosine,
    remove_placeholders
)

# -------------------------
# Step 6: Between-model divergence
# -------------------------
def compute_between_model_divergence(
    in_dir,
    embedder,
    drop_placeholders=True,
    min_real_intents=2,
):
    files = [
        os.path.join(in_dir, f)
        for f in os.listdir(in_dir)
        if f.endswith("_normalized.json")
    ]

    if not files:
        raise ValueError(f"No normalized taxonomy files found in {in_dir}")

    # group valid taxonomies by model
    grouped = {}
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

        model = extract_model_id(f)
        grouped.setdefault(model, []).append({
            "file": f,
            "labels": labels,
            "definitions": defs,
            "n_real_intents": len(defs),
        })

    rows = []

    for model_a, model_b in itertools.combinations(grouped.keys(), 2):
        runs_a = grouped[model_a]
        runs_b = grouped[model_b]

        label_scores = []
        def_scores = []
        pair_sizes = []

        # compare every run from model A with every run from model B
        for ra in runs_a:
            for rb in runs_b:
                label_score = mean_best_match_cosine(
                    ra["labels"],
                    rb["labels"],
                    embedder
                )
                def_score = mean_best_match_cosine(
                    ra["definitions"],
                    rb["definitions"],
                    embedder
                )

                if not np.isnan(def_score):
                    def_scores.append(def_score)
                    label_scores.append(label_score)
                    pair_sizes.append((ra["n_real_intents"], rb["n_real_intents"]))

        if len(def_scores) == 0:
            continue

        rows.append({
            "model_a": model_a,
            "model_b": model_b,
            "mean_cosine_labels": float(np.nanmean(label_scores)),
            "std_cosine_labels": float(np.nanstd(label_scores)),
            "mean_cosine_definitions": float(np.mean(def_scores)),
            "std_cosine_definitions": float(np.std(def_scores)),
            "n_run_pairs": len(def_scores),
            "mean_real_intents_a": float(np.mean([x[0] for x in pair_sizes])),
            "mean_real_intents_b": float(np.mean([x[1] for x in pair_sizes])),
        })

    df = pd.DataFrame(rows)

    if not df.empty:
        df.sort_values("mean_cosine_labels", inplace=True, ignore_index=True)

    return df