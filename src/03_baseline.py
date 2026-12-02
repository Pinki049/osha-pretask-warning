import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from baseline_rules import predict_field
from schema import FIELDS, clean_text


def load_labels(path):
    df = pd.read_excel(path, sheet_name="labels")
    df["abstract"] = df["abstract"].map(clean_text)
    for field in FIELDS:
        df[field] = df[field].astype("string").str.strip()
    return df


def check_labels(df):
    for field, allowed in FIELDS.items():
        filled = df[field].notna().sum()
        bad = df[df[field].notna() & ~df[field].isin(list(allowed))]
        print(f"{field}: {filled}/{len(df)} filled, {len(bad)} invalid values")
        if len(bad):
            print(bad[["record_id", field]].to_string(index=False))


def metrics(y_true, y_pred):
    return {
        "n": len(y_true),
        "accuracy": round(accuracy_score(y_true, y_pred), 3),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 3),
    }


def tfidf_cv_predictions(texts, labels, seed):
    pipeline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english"),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    return cross_val_predict(pipeline, texts, labels, cv=folds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default="data/processed/MY_labels_150.xlsx")
    parser.add_argument("--out", default="results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-rows", type=int, default=30)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_labels(args.labels)
    print("=== label check ===")
    check_labels(df)

    rows = []
    predictions = df[["record_id"]].copy()
    for field in FIELDS:
        sub = df[df[field].notna() & df[field].isin(list(FIELDS[field]))].copy()
        if len(sub) < args.min_rows:
            print(f"\nskipping {field}: only {len(sub)} valid labels (need {args.min_rows})")
            continue
        texts = sub["abstract"].tolist()
        truth = sub[field].astype(str).tolist()

        rule_pred = [predict_field(field, t) for t in texts]
        rows.append({"field": field, "method": "keyword_rules", **metrics(truth, rule_pred)})

        lr_pred = tfidf_cv_predictions(texts, truth, args.seed)
        rows.append({"field": field, "method": "tfidf_logreg_5fold_cv", **metrics(truth, lr_pred)})

        predictions = predictions.merge(
            pd.DataFrame({
                "record_id": sub["record_id"].values,
                f"{field}_true": truth,
                f"{field}_keyword": rule_pred,
                f"{field}_tfidf": lr_pred,
            }),
            on="record_id", how="left",
        )

    result = pd.DataFrame(rows)
    result.to_csv(out / "baseline_metrics.csv", index=False)
    predictions.to_csv(out / "baseline_predictions.csv", index=False)

    print("\n=== baseline results (on your hand-labelled records) ===")
    print(result.to_string(index=False))
    print(f"\nsaved: {out / 'baseline_metrics.csv'} and {out / 'baseline_predictions.csv'}")


if __name__ == "__main__":
    main()
