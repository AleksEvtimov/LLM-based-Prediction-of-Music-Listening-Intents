import os
import json
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from .taxonomy_utils import extract_model_id, extract_run_id


# -------------------------
# Step 4: Within-run similarity
# -------------------------
def compute_within_run_similarity(
    in_dir,
    embedder,
    drop_placeholders=True,
):
    rows = []

    files = sorted(
        f for f in os.listdir(in_dir)
        if f.endswith("_normalized.json")
    )

    for file in files:
        path = os.path.join(in_dir, file)

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        intents = data.get("intents", [])

        if drop_placeholders:
            intents = [
                i for i in intents
                if not str(i.get("intent_name", "")).startswith("placeholder")
            ]

        names = [
            str(i.get("intent_name_canon", "")).strip()
            for i in intents
            if str(i.get("intent_name_canon", "")).strip()
        ]

        definitions = [
            str(i.get("definition", "")).strip()
            for i in intents
            if str(i.get("definition", "")).strip()
        ]

        n_real_intents = min(len(names), len(definitions))

        if len(names) < 2 or len(definitions) < 2:
            rows.append({
                "file": file,
                "model_id": extract_model_id(file),
                "run_id": extract_run_id(file),
                "n_real_intents": n_real_intents,
                "mean_within_run_name_similarity": np.nan,
                "min_name_similarity": np.nan,
                "max_name_similarity": np.nan,
                "mean_within_run_definition_similarity": np.nan,
                "min_definition_similarity": np.nan,
                "max_definition_similarity": np.nan,
                "n_pairs": 0,
            })
            continue

        # names
        name_embeddings = embedder.encode(names, convert_to_numpy=True)
        name_sim_matrix = cosine_similarity(name_embeddings)
        name_sims = name_sim_matrix[np.triu_indices(len(names), k=1)]

        # definitions
        def_embeddings = embedder.encode(definitions, convert_to_numpy=True)
        def_sim_matrix = cosine_similarity(def_embeddings)
        def_sims = def_sim_matrix[np.triu_indices(len(definitions), k=1)]

        rows.append({
            "file": file,
            "model_id": extract_model_id(file),
            "run_id": extract_run_id(file),
            "n_real_intents": n_real_intents,

            "mean_within_run_name_similarity": float(np.mean(name_sims)),
            "min_name_similarity": float(np.min(name_sims)),
            "max_name_similarity": float(np.max(name_sims)),

            "mean_within_run_definition_similarity": float(np.mean(def_sims)),
            "min_definition_similarity": float(np.min(def_sims)),
            "max_definition_similarity": float(np.max(def_sims)),

            "n_pairs": int(min(len(name_sims), len(def_sims))),
        })

    df_within_run = pd.DataFrame(rows).sort_values(
        by=["model_id", "run_id"],
        ignore_index=True
    )

    summary = (
        df_within_run
        .groupby("model_id", as_index=False)
        .agg(
            mean_name_similarity=("mean_within_run_name_similarity", "mean"),
            std_name_similarity=("mean_within_run_name_similarity", "std"),

            mean_definition_similarity=("mean_within_run_definition_similarity", "mean"),
            std_definition_similarity=("mean_within_run_definition_similarity", "std"),

            mean_real_intents=("n_real_intents", "mean"),
            min_real_intents=("n_real_intents", "min"),
            max_real_intents=("n_real_intents", "max"),
            valid_runs=("n_pairs", lambda x: int((x > 0).sum())),
        )
        .sort_values(by="mean_name_similarity", ascending=True, ignore_index=True)
    )

    return df_within_run, summary