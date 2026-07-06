import os
import json
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from .taxonomy_utils import load_normalized_taxonomy, extract_model_id, remove_placeholders


# -------------------------
# Alignment with Schafer
# -------------------------
def compute_schafer_divergence(
    taxonomy_dir,
    schafer_functions,
    embedder,
    drop_placeholders=True,
    min_real_intents=1,
):
    schafer_emb = embedder.encode(schafer_functions, convert_to_numpy=True)

    rows = []

    files = [
        os.path.join(taxonomy_dir, f)
        for f in os.listdir(taxonomy_dir)
        if f.endswith("_normalized.json")
    ]

    for file in sorted(files):
        model_id = extract_model_id(file)
        tax = load_normalized_taxonomy(file)

        if drop_placeholders:
            tax = remove_placeholders(tax)

        paired = [
            (
                str(x.get("intent_name", "")).strip(),
                str(x.get("definition", "")).strip()
            )
            for x in tax
            if str(x.get("intent_name", "")).strip()
            and str(x.get("definition", "")).strip()
        ]

        if len(paired) < min_real_intents:
            continue

        llm_names = [x[0] for x in paired]
        llm_defs = [x[1] for x in paired]

        llm_emb = embedder.encode(llm_defs, convert_to_numpy=True)
        sim = cosine_similarity(llm_emb, schafer_emb)

        best_idx = sim.argmax(axis=1)
        best_scores = sim.max(axis=1)

        for llm_name, llm_def, schafer_i, score in zip(
            llm_names, llm_defs, best_idx, best_scores
        ):
            rows.append({
                "file": os.path.basename(file),
                "model_id": model_id,
                "llm_intent": llm_name,
                "llm_definition": llm_def,
                "matched_schafer_function": schafer_functions[schafer_i],
                "cosine_similarity": float(score),
            })

    df_matches = pd.DataFrame(rows)

    if df_matches.empty:
        return df_matches, pd.DataFrame()

    df_summary = (
        df_matches
        .groupby(["file", "model_id"], as_index=False)
        .agg(
            mean_alignment=("cosine_similarity", "mean"),
            min_alignment=("cosine_similarity", "min"),
            max_alignment=("cosine_similarity", "max"),
            n_intents=("llm_intent", "count"),
        )
        .sort_values("mean_alignment", ignore_index=True)
    )

    return df_matches, df_summary

# -------------------------
# Alignment with ExIM
# -------------------------
def compute_exim_divergence(
    taxonomy_dir,
    exim_dict,
    embedder,
    drop_placeholders=True,
    min_real_intents=1,
):
    exim_names = list(exim_dict.keys())
    exim_defs = list(exim_dict.values())

    exim_name_emb = embedder.encode(exim_names, convert_to_numpy=True)
    exim_def_emb = embedder.encode(exim_defs, convert_to_numpy=True)

    rows = []

    files = [
        os.path.join(taxonomy_dir, f)
        for f in os.listdir(taxonomy_dir)
        if f.endswith("_normalized.json")
    ]

    for file in sorted(files):
        model_id = extract_model_id(file)
        tax = load_normalized_taxonomy(file)

        if drop_placeholders:
            tax = remove_placeholders(tax)

        paired = [
            (
                str(x.get("intent_name", "")).strip(),
                str(x.get("definition", "")).strip()
            )
            for x in tax
            if str(x.get("intent_name", "")).strip()
            and str(x.get("definition", "")).strip()
        ]

        if len(paired) < min_real_intents:
            continue

        llm_names = [x[0] for x in paired]
        llm_defs = [x[1] for x in paired]

        llm_name_emb = embedder.encode(llm_names, convert_to_numpy=True)
        llm_def_emb = embedder.encode(llm_defs, convert_to_numpy=True)

        sim_labels = cosine_similarity(llm_name_emb, exim_name_emb)
        sim_defs = cosine_similarity(llm_def_emb, exim_def_emb)

        best_idx_labels = sim_labels.argmax(axis=1)
        best_scores_labels = sim_labels.max(axis=1)

        best_idx_defs = sim_defs.argmax(axis=1)
        best_scores_defs = sim_defs.max(axis=1)

        for i, (llm_name, llm_def) in enumerate(zip(llm_names, llm_defs)):
            exim_i_label = best_idx_labels[i]
            exim_i_def = best_idx_defs[i]

            rows.append({
                "file": os.path.basename(file),
                "model_id": model_id,
                "llm_intent": llm_name,
                "llm_definition": llm_def,

                "matched_exim_intent_label": exim_names[exim_i_label],
                "cosine_labels": float(best_scores_labels[i]),

                "matched_exim_intent_definition": exim_names[exim_i_def],
                "matched_exim_definition": exim_defs[exim_i_def],
                "cosine_definitions": float(best_scores_defs[i]),
            })

    df_matches = pd.DataFrame(rows)

    if df_matches.empty:
        return df_matches, pd.DataFrame()

    df_summary = (
        df_matches
        .groupby(["file", "model_id"], as_index=False)
        .agg(
            mean_alignment_labels=("cosine_labels", "mean"),
            min_alignment_labels=("cosine_labels", "min"),
            max_alignment_labels=("cosine_labels", "max"),

            mean_alignment_definitions=("cosine_definitions", "mean"),
            min_alignment_definitions=("cosine_definitions", "min"),
            max_alignment_definitions=("cosine_definitions", "max"),

            coverage_label_matches=("matched_exim_intent_label", "nunique"),
            coverage_definition_matches=("matched_exim_intent_definition", "nunique"),

            n_intents=("llm_intent", "count"),
        )
        .sort_values("mean_alignment_definitions", ignore_index=True)
    )

    df_model_summary = (
        df_summary
        .groupby("model_id", as_index=False)
        .agg(
            mean_alignment_labels=("mean_alignment_labels", "mean"),
            std_alignment_labels=("mean_alignment_labels", "std"),

            mean_alignment_definitions=("mean_alignment_definitions", "mean"),
            std_alignment_definitions=("mean_alignment_definitions", "std"),

            mean_coverage_label_matches=("coverage_label_matches", "mean"),
            mean_coverage_definition_matches=("coverage_definition_matches", "mean"),

            mean_n_intents=("n_intents", "mean"),
            n_runs=("file", "count"),
        )
        .sort_values(
            "mean_alignment_definitions",
            ascending=True,
            ignore_index=True
        )
    )

    return df_matches, df_summary, df_model_summary