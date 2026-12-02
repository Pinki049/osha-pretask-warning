import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, f1_score

from schema import FIELDS, clean_text

EVENT_TO_CAUSE = {
    "Fall (from elevation)": "fall_from_height",
    "Fall (same level)": "fall_same_level",
    "Struck-by": "struck_by",
    "Struck against": "struck_by",
    "Caught in or between": "caught_in_between",
    "Shock": "electrocution",
    "Card-vascular/resp. fail.": "medical_event",
    "Inhalation": "harmful_exposure",
}


def bootstrap_ci(truth, pred, seed, n_boot=2000):
    rng = np.random.default_rng(seed)
    truth = np.asarray(truth)
    pred = np.asarray(pred)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(truth), len(truth))
        scores.append((truth[idx] == pred[idx]).mean())
    low, high = np.percentile(scores, [2.5, 97.5])
    return round(low, 3), round(high, 3)


def score_row(field, method, truth, pred, seed):
    low, high = bootstrap_ci(truth, pred, seed)
    return {
        "field": field,
        "method": method,
        "n": len(truth),
        "accuracy": round(accuracy_score(truth, pred), 3),
        "acc_ci95_low": low,
        "acc_ci95_high": high,
        "macro_f1": round(f1_score(truth, pred, average="macro", zero_division=0), 3),
        "kappa_vs_human": round(cohen_kappa_score(truth, pred), 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default="data/processed/MY_labels_150.xlsx")
    parser.add_argument("--llm", default="results/llm_extractions.csv")
    parser.add_argument("--baseline", default="results/baseline_predictions.csv")
    parser.add_argument("--hidden", default="data/processed/test_hidden_coded_fields.csv")
    parser.add_argument("--out", default="results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    labels = pd.read_excel(args.labels, sheet_name="labels")
    labels["abstract"] = labels["abstract"].map(clean_text)
    llm = pd.read_csv(args.llm)
    base = pd.read_csv(args.baseline)

    llm_cols = ["record_id"] + list(FIELDS) + [f"{f}_valid" for f in FIELDS]
    data = labels[["record_id", "abstract"]].merge(base, on="record_id", how="left")
    data = data.merge(llm[llm_cols].rename(columns={f: f"{f}_llm" for f in FIELDS}), on="record_id", how="left")

    missing = data[f"{list(FIELDS)[0]}_llm"].isna().sum()
    print(f"test records: {len(data)}, missing LLM output for: {missing}")
    data = data.dropna(subset=[f"{f}_llm" for f in FIELDS])

    rows = []
    for field in FIELDS:
        sub = data[data[f"{field}_true"].notna()]
        if len(sub) < len(data):
            print(f"note: {field} has {len(data) - len(sub)} records without a human label, they are skipped")
        truth = sub[f"{field}_true"].astype(str)
        for method, col in [("keyword_rules", f"{field}_keyword"),
                            ("tfidf_logreg_cv", f"{field}_tfidf"),
                            ("llm_qwen2.5_7b", f"{field}_llm")]:
            rows.append(score_row(field, method, truth, sub[col].astype(str), args.seed))
        valid_rate = sub[f"{field}_valid"].mean()
        print(f"LLM output valid rate for {field}: {valid_rate:.3f}")

    table = pd.DataFrame(rows)
    table.to_csv(out / "comparison_table.csv", index=False)
    print("\n=== comparison on your hand-labelled records ===")
    print(table.to_string(index=False))

    error_rows = []
    report_lines = []
    for field in FIELDS:
        sub = data[data[f"{field}_true"].notna()]
        truth = sub[f"{field}_true"].astype(str)
        pred = sub[f"{field}_llm"].astype(str)
        pd.crosstab(truth, pred, rownames=["human"], colnames=["llm"]).to_csv(out / f"confusion_llm_{field}.csv")
        report_lines.append(f"### {field}\n" + classification_report(truth, pred, zero_division=0) + "\n")
        wrong = sub[truth != pred]
        for _, r in wrong.iterrows():
            error_rows.append({
                "record_id": r["record_id"],
                "field": field,
                "human": r[f"{field}_true"],
                "llm": r[f"{field}_llm"],
                "keyword": r[f"{field}_keyword"],
                "abstract": r["abstract"],
            })
    pd.DataFrame(error_rows).to_csv(out / "llm_errors.csv", index=False, encoding="utf-8-sig")
    (out / "llm_per_class_report.txt").write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\nLLM disagreements with your labels: {len(error_rows)} (see {out / 'llm_errors.csv'})")

    hidden_path = Path(args.hidden)
    if hidden_path.exists():
        hidden = pd.read_csv(hidden_path)[["record_id", "event_type_label"]]
        hidden["dataset_cause"] = hidden["event_type_label"].map(EVENT_TO_CAUSE)
        merged = data.merge(hidden, on="record_id", how="left")
        usable = merged[merged["dataset_cause"].notna()]
        check = []
        for name, col in [("human", "cause_true"), ("llm", "cause_llm"), ("keyword_rules", "cause_keyword")]:
            check.append({
                "source": name,
                "n_compared": len(usable),
                "agreement_with_dataset_event_type": round((usable[col] == usable["dataset_cause"]).mean(), 3),
            })
        check = pd.DataFrame(check)
        check.to_csv(out / "coded_field_consistency.csv", index=False)
        print("\n=== consistency of cause with the dataset's own Event type (usable rows only) ===")
        print(check.to_string(index=False))
        disagree = usable[usable["cause_true"] != usable["dataset_cause"]][
            ["record_id", "event_type_label", "cause_true", "cause_llm", "abstract"]
        ]
        disagree.to_csv(out / "human_vs_dataset_code_disagreements.csv", index=False, encoding="utf-8-sig")
        print(f"human vs dataset-code disagreements: {len(disagree)} (see human_vs_dataset_code_disagreements.csv)")
    else:
        print("\nhidden coded fields file not found, skipping the consistency check")


if __name__ == "__main__":
    main()
