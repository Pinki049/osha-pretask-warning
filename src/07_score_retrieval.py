import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--judged", default="results/RETRIEVAL_judging.xlsx")
    parser.add_argument("--pool", default="results/retrieval_pool.csv")
    parser.add_argument("--gate", default="results/query_gate_scores.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    out = Path(args.out)

    judged = pd.read_excel(args.judged, sheet_name="judging")
    judged["relevance"] = pd.to_numeric(judged["relevance"], errors="coerce")
    unfilled = judged["relevance"].isna().sum()
    if unfilled:
        print(f"{unfilled} rows have no relevance score yet. Fill them in and run again.")
        return
    pool = pd.read_csv(args.pool).merge(
        judged[["query_id", "record_id", "relevance"]], on=["query_id", "record_id"], how="left"
    )

    rows = []
    top1 = {}
    for mode, g in pool.groupby("mode"):
        per_query = []
        for qid, qg in g.groupby("query_id"):
            qg = qg.sort_values("rank")
            rel = qg["relevance"].tolist()
            first = next((i + 1 for i, r in enumerate(rel) if r >= 1), None)
            per_query.append({
                "p3_strict": sum(r == 2 for r in rel) / len(rel),
                "p3_lenient": sum(r >= 1 for r in rel) / len(rel),
                "mean_relevance": sum(rel) / len(rel),
                "mrr": 1 / first if first else 0.0,
                "top1_useful": rel[0] >= 1,
            })
            if mode == "hybrid":
                top1[qid] = rel[0]
        pq = pd.DataFrame(per_query)
        rows.append({
            "mode": mode,
            "queries": len(pq),
            "precision@3_strict(rel=2)": round(pq["p3_strict"].mean(), 3),
            "precision@3_lenient(rel>=1)": round(pq["p3_lenient"].mean(), 3),
            "mean_relevance_0to2": round(pq["mean_relevance"].mean(), 3),
            "MRR": round(pq["mrr"].mean(), 3),
            "top1_useful_share": round(pq["top1_useful"].mean(), 3),
        })
    table = pd.DataFrame(rows).sort_values("mean_relevance_0to2", ascending=False)
    table.to_csv(out / "retrieval_comparison.csv", index=False)
    print("=== retrieval modes compared on your judged queries ===")
    print(table.to_string(index=False))

    gate = pd.read_csv(args.gate)
    on = gate[gate["type"] == "construction"].copy()
    on["top1_rel"] = on["query_id"].map(top1)
    off = gate[gate["type"] != "construction"]
    sweep = []
    for t in [5, 6, 7, 7.8, 8.5, 9, 10, 12]:
        answered = on[on["bm25_gate"] >= t]
        sweep.append({
            "threshold": t,
            "construction_queries_answered": f"{len(answered)}/{len(on)}",
            "answered_with_useful_top1": f"{int((answered['top1_rel'] >= 1).sum())}/{len(answered)}" if len(answered) else "0/0",
            "off_topic_refused": f"{int((off['bm25_gate'] < t).sum())}/{len(off)}",
        })
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(out / "refusal_threshold_sweep.csv", index=False)
    print("\n=== refusal threshold (the tool currently uses 7.8) ===")
    print(sweep.to_string(index=False))
    print("\nlowest keyword scores among construction queries:")
    print(on.sort_values("bm25_gate").head(4)[["query_id", "bm25_gate", "top1_rel"]].to_string(index=False))
    print("\nhighest keyword scores among off-topic queries:")
    print(off.sort_values("bm25_gate", ascending=False).head(4)[["query_id", "bm25_gate"]].to_string(index=False))


if __name__ == "__main__":
    main()
