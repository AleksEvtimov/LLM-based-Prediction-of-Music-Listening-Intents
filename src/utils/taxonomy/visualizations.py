from sentence_transformers import SentenceTransformer
import pandas as pd
import os
from .taxonomy_utils import extract_model_id, load_normalized_taxonomy, extract_run_id
import umap

def collect_labels(taxonomy_dir, exim_dict):
    rows = []

    # ExIM
    for name in exim_dict.keys():
        rows.append({
            "label": name,
            "run_id": None,
            "source": "ExIM",
            "model_id": "ExIM"
        })

    # LLM taxonomies
    files = [
        os.path.join(taxonomy_dir, f)
        for f in os.listdir(taxonomy_dir)
        if f.endswith("_normalized.json")
    ]

    for file in files:
        model_id = extract_model_id(file)
        run_id = extract_run_id(file)
        tax = load_normalized_taxonomy(file)

        for x in tax:
            name = str(x.get("intent_name_canon", "")).strip()
            if not name:
                continue

            rows.append({
                "label": name,
                "run_id": run_id,
                "source": "LLM",
                "model_id": model_id
            })

    return pd.DataFrame(rows)

def embed_labels(df, embedder):
    embeddings = embedder.encode(df["label"].tolist(), convert_to_numpy=True)
    return embeddings


def project_umap(embeddings):
    reducer = umap.UMAP(
        n_neighbors=10,
        min_dist=0.3,
        metric="cosine",
        random_state=42
    )
    return reducer.fit_transform(embeddings)