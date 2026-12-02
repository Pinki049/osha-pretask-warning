import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from retrieval import Retriever


def accuracy_at(scores, answer_flags, t):
    pred = scores >= t
    return float((pred == answer_flags).mean())


def best_threshold(scores, answer_flags):
    vals = np.sort(np.unique(scores))
    cands = [vals[0] - 0.01] + [(a + b) / 2 for a, b in zip(vals[:-1], vals[1:])] + [vals[-1] + 0.01]
    accs = [accuracy_at(scores, answer_flags, t) for t in cands]
    best = max(accs)
    good = [t for t, a in zip(cands, accs) if a == best]
    return float(np.median(good)), best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/all_clean.csv")
    parser.add_argument("--queries", default="data/queries.csv")
    parser.add_argument("--extra", default="data/gate_check_queries.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    data = pd.read_csv(args.data)
    corpus = data[data["is_construction_coded"]].reset_index(drop=True)
    retriever = Retriever(corpus)

    base = pd.read_csv(args.queries)
    cal = pd.DataFrame({
        "query": base["query"],
        "expected": np.where(base["type"] == "construction", "answer", "refuse"),
        "set": "calibration",
    })
    extra = pd.read_csv(args.extra)
    allq = pd.concat([cal, extra], ignore_index=True)

    allq["bm25_score"] = [round(retriever.bm25_top_score(q), 3) for q in allq["query"]]
    if retriever.has_dense:
        allq["dense_score"] = [round(retriever.dense_top_score(q), 3) for q in allq["query"]]
    else:
        print(f"note: dense scores unavailable ({retriever.dense_error})")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    allq.to_csv(out / "gate_check.csv", index=False)

    cols = ["bm25_score"] + (["dense_score"] if retriever.has_dense else [])
    print("\n=== all scores (expected = what the tool should do) ===")
    show = allq.copy()
    show["query"] = show["query"].str.slice(0, 55)
    print(show.sort_values(["set", "expected", cols[-1]]).to_string(index=False))

    cal_rows = allq[allq["set"] == "calibration"]
    test_rows = allq[allq["set"] == "test"]
    print("\n=== threshold chosen on the calibration queries, checked on the test queries ===")
    for col in cols:
        t, acc = best_threshold(cal_rows[col].to_numpy(), (cal_rows["expected"] == "answer").to_numpy())
        test_flags = (test_rows["expected"] == "answer").to_numpy()
        test_acc = accuracy_at(test_rows[col].to_numpy(), test_flags, t)
        wrong = test_rows[(test_rows[col] >= t) != test_flags]
        print(f"{col}: threshold {t:.3f}, calibration accuracy {acc:.2f}, test accuracy {test_acc:.2f} ({int(round(test_acc * len(test_rows)))}/{len(test_rows)})")
        for _, r in wrong.iterrows():
            print(f"    wrong: expected {r['expected']}: {r['query']} ({col} {r[col]})")


if __name__ == "__main__":
    main()
