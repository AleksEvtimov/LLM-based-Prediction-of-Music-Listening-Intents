import os
import re
import json
from typing import Any, Dict, List, Tuple, Optional
import pandas as pd


# -------------------------
# Basic normalization helpers
# -------------------------
def _canon_label(s):
    s = str(s).strip().strip('"').strip("'")

    # split CamelCase → MoodBoost → Mood Boost
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', s)

    s = s.lower()
    s = re.sub(r"[_/]+", " ", s)
    s = re.sub(r"[^a-z0-9\s-]", "", s)
    s = re.sub(r"\s+", " ", s).strip()

    return s

def _clean_text(s):
    if s is None:
        return ""
    s = str(s).strip()
    s = re.sub(r"\s+", " ", s)
    return s

def _ensure_list_of_str(x):
    if x is None:
        return []
    if isinstance(x, str):
        # some models return a single string; wrap
        return [x.strip()] if x.strip() else []
    if isinstance(x, list):
        out = []
        for t in x:
            if t is None:
                continue
            ts = str(t).strip()
            if ts:
                out.append(ts)
        return out
    return []


# -------------------------
# Validation + coercion
# -------------------------
REQUIRED_KEYS = ["intent_name", "definition", "examples"]

def validate_and_clean_taxonomy(
    obj,
    num_intents=10
):
    """
    Returns (normalized_taxonomy, report).
    report includes flags: missing_keys, coerced_fields, dropped_duplicates, count_adjustments, etc.
    """
    report = {
        "ok": True,
        "errors": [],
        "warnings": [],
        "original_count": None,
        "final_count": None,
        "dropped_duplicates": 0,
        "truncated": 0,
        "padded": 0,
    }

    if not isinstance(obj, dict):
        return {"intents": []}, {**report, "ok": False, "errors": ["not_a_dict"]}

    intents = obj.get("intents")
    if not isinstance(intents, list):
        return {"intents": []}, {**report, "ok": False, "errors": ["missing_or_invalid_intents_list"]}

    report["original_count"] = len(intents)

    norm_intents = []
    seen_names = set()

    for idx, it in enumerate(intents):
        if not isinstance(it, dict):
            report["warnings"].append(f"intent_{idx}_not_dict_skipped")
            continue

        name_raw = it.get("intent_name", "")
        name_clean = _clean_text(name_raw)
        name_canon = _canon_label(name_clean)

        definition = _clean_text(it.get("definition", ""))
        exs = _ensure_list_of_str(it.get("examples"))

        if not name_canon:
            report["warnings"].append(f"intent_{idx}_missing_name_skipped")
            continue

        if name_canon in seen_names:
            report["dropped_duplicates"] += 1
            continue
        seen_names.add(name_canon)

        norm_intents.append({
            "intent_name": name_clean,           # keep original-ish for readability
            "intent_name_canon": name_canon,     # add canonical field for later matching
            "definition": definition,
            "examples": exs,
        })

    if len(norm_intents) > num_intents:
        report["truncated"] = len(norm_intents) - num_intents
        norm_intents = norm_intents[:num_intents]
    elif len(norm_intents) < num_intents:
        missing = num_intents - len(norm_intents)
        report["padded"] = missing
        report["warnings"].append(f"padded_with_placeholders_{missing}")
        for j in range(missing):
            norm_intents.append({
                "intent_name": f"placeholder_{j+1}",
                "intent_name_canon": f"placeholder_{j+1}",
                "definition": "",
                "examples": [],
            })

    report["final_count"] = len(norm_intents)

    return {"intents": norm_intents}, report


# -------------------------
# Normalization and Validation
# -------------------------
def normalize_taxonomy_files(
    in_dir,
    num_intents=10,
    overwrite=False,
):
    """
    Reads taxonomy_*.json in in_dir, writes *_normalized.json, returns summary DataFrame.
    """

    rows = []
    files = [f for f in os.listdir(in_dir) if f.startswith("taxonomy_") and f.endswith(".json") and "normalized" not in f]

    for file in sorted(files):
        path = os.path.join(in_dir, file)
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)

        if isinstance(obj, dict) and "intents" not in obj and "raw_text" in obj:
            norm, rep = {"intents": []}, {
                "ok": False, 
                "errors": ["no_parsed_intents_in_file"], 
                "warnings": [],
                "original_count": None, 
                "final_count": 0,
                "dropped_duplicates": 0,
                "truncated": 0,
                "padded": 0,
            }
        else:
            norm, rep = validate_and_clean_taxonomy(obj, num_intents=num_intents)

        out_fn = file.replace(".json", "_normalized.json")
        out_path = os.path.join(in_dir, out_fn)
        if overwrite or not os.path.exists(out_path):
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(norm, f, ensure_ascii=False, indent=2)

        rows.append({
            "file": file,
            "normalized_file": out_fn,
            **rep
        })

    return pd.DataFrame(rows)
