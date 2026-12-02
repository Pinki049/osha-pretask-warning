import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from schema import FIELDS, clean_text


def load_xlsx(path):
    df = pd.read_excel(path, sheet_name="labels")
    for field in FIELDS:
        df[field] = df[field].astype("string").str.strip()
    return df


def kappa(a, b):
    labels = sorted(set(a) | set(b))
    if len(labels) < 2:
        return float("nan")
    return float(cohen_kappa_score(a, b, labels=labels))


def compare(name, x, y, ids):
    rows = []
    for field in FIELDS:
        merged = x[["record_id", field]].merge(y[["record_id", field]], on="record_id", suffixes=("_a", "_b"))
        merged = merged[merged["record_id"].isin(ids)].dropna()
        a, b = merged[f"{field}_a"].astype(str), merged[f"{field}_b"].astype(str)
        rows.append({
            "comparison": name,
            "field": field,
            "n": len(merged),
            "percent_agreement": round(float((a == b).mean()), 3) if len(merged) else np.nan,
            "cohen_kappa": round(kappa(a, b), 3) if len(merged) else np.nan,
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", default="data/processed/MY_labels_150.xlsx")
    parser.add_argument("--second", default="data/processed/SECOND_PASS_labels_50.xlsx")
    parser.add_argument("--ai", default="results/AI_labels_50.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    first = load_xlsx(args.first)
    ai = pd.read_csv(args.ai)
    ids = set(ai["record_id"])
    rows = compare("first pass vs AI annotator", first, ai, ids)

    second = None
    if Path(args.second).exists():
        second = load_xlsx(args.second)
        unfilled = int(second[list(FIELDS)].isna().any(axis=1).sum())
        if unfilled:
            print(f"warning: {unfilled} rows of the second pass have empty fields and are skipped")
        rows += compare("first pass vs my second pass", first, second, ids)
        rows += compare("my second pass vs AI annotator", second, ai, ids)
    else:
        print(f"second pass file not found ({args.second}); showing first pass vs AI only")

    table = pd.DataFrame(rows)
    table.to_csv(out / "agreement_table.csv", index=False)
    print("=== agreement on the 50 records ===")
    print(table.to_string(index=False))

    text = dict(zip(first["record_id"], first["abstract"].map(clean_text))) if "abstract" in first else {}
    diffs = []
    for field in FIELDS:
        m = first[["record_id", field]].rename(columns={field: "first"}).merge(
            ai[["record_id", field]].rename(columns={field: "ai"}), on="record_id")
        if second is not None:
            m = m.merge(second[["record_id", field]].rename(columns={field: "second"}), on="record_id", how="left")
        m = m[m["first"].astype(str) != m["ai"].astype(str)]
        for _, r in m.iterrows():
            diffs.append({"record_id": r["record_id"], "field": field, "first_pass": r["first"], "ai": r["ai"],
                          "second_pass": r.get("second", ""), "abstract": text.get(r["record_id"], "")})
    pd.DataFrame(diffs).to_csv(out / "agreement_disagreements.csv", index=False, encoding="utf-8-sig")
    print(f"\nfirst pass vs AI disagreements: {len(diffs)} (see {out / 'agreement_disagreements.csv'})")


if __name__ == "__main__":
    main()
