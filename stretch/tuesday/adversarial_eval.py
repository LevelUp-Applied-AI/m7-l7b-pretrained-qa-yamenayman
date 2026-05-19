"""
Module 7 Week B — Tuesday Stretch (Honors): Adversarial QA Probe.

Reuses the QA pipeline + EM/F1 functions from `lab.py`. Implement the TODO
functions below; see the stretch page for full task description.
"""

import json
import os
import sys

import pandas as pd

# Import the lab's existing functions (we reuse build_qa_pipeline, predict_one,
# evaluate_qa, normalize_answer, exact_match, token_f1)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import lab  # noqa: E402


def load_adversarial_set(path: str = "stretch/tuesday/adversarial_set.csv") -> pd.DataFrame:
    """
    Load the adversarial test set CSV.

    Verifies columns: qid, question, context, gold_answer, pattern_tag.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"qid", "question", "context", "gold_answer", "pattern_tag"}
    missing = required - set(df.columns)
    
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    
    # Ensure all text columns are strings
    for col in required:
        df[col] = df[col].astype(str)
    
    return df


def evaluate_adversarial(qa, df: pd.DataFrame) -> dict:
    """
    Run the QA pipeline on the adversarial set; compute aggregate + per-pattern metrics.

    Returns:
        {
          "em": float, "f1": float, "n": int,
          "per_pattern": { tag: {"em": float, "f1": float, "n": int}, ... },
          "predictions": [ ... lab.evaluate_qa-shaped entries plus pattern_tag ... ],
        }
    """
    # Call lab.evaluate_qa to get aggregate metrics and predictions
    result = lab.evaluate_qa(qa, df)
    
    # Extract base predictions
    predictions = result["predictions"]
    
    # Create a dict mapping qid -> pattern_tag for quick lookup
    qid_to_tag = dict(zip(df["qid"], df["pattern_tag"]))
    
    # Enrich each prediction with its pattern_tag
    for pred in predictions:
        qid = pred["qid"]
        pred["pattern_tag"] = qid_to_tag[qid]
    
    # Compute per-pattern aggregates
    per_pattern = {}
    for tag in df["pattern_tag"].unique():
        tag_predictions = [p for p in predictions if p["pattern_tag"] == tag]
        
        if tag_predictions:
            em_values = [p["em"] for p in tag_predictions]
            f1_values = [p["f1"] for p in tag_predictions]
            
            per_pattern[tag] = {
                "em": sum(em_values) / len(em_values),
                "f1": sum(f1_values) / len(f1_values),
                "n": len(tag_predictions)
            }
    
    return {
        "em": result["em"],
        "f1": result["f1"],
        "n": result["n"],
        "per_pattern": per_pattern,
        "predictions": predictions
    }


def main() -> None:
    """Load adversarial set, run evaluation, write predictions + metrics."""
    df = load_adversarial_set()
    qa = lab.build_qa_pipeline(lab.get_qa_model_name())
    result = evaluate_adversarial(qa, df)

    pred_df = pd.DataFrame(result["predictions"])
    pred_df.to_csv("stretch/tuesday/adversarial_predictions.csv", index=False)

    metrics = {
        "em": result["em"],
        "f1": result["f1"],
        "n": result["n"],
        "per_pattern": result["per_pattern"],
        "model": lab.get_qa_model_name(),
    }
    with open("stretch/tuesday/adversarial_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Aggregate EM = {result['em']:.4f}")
    print(f"Aggregate F1 = {result['f1']:.4f}")
    print(f"n = {result['n']}")
    print(f"Per-pattern: {list(result['per_pattern'].keys())}")


if __name__ == "__main__":
    main()
