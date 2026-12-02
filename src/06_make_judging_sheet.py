import argparse
import random
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from retrieval import Retriever
from schema import clean_text

MODES = ["bm25", "dense", "hybrid"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/all_clean.csv")
    parser.add_argument("--queries", default="data/queries.csv")
    parser.add_argument("--out", default="results")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.data)
    corpus = data[data["is_construction_coded"]].reset_index(drop=True)
    retriever = Retriever(corpus)
    modes = [m for m in MODES if m in retriever.available_modes()]
    if "dense" not in modes:
        print(f"note: dense retrieval unavailable ({retriever.dense_error}); comparing {modes} only")
    print("modes compared:", modes)

    queries = pd.read_csv(args.queries)
    text_by_id = dict(zip(corpus["record_id"].astype(int), corpus["abstract"].map(clean_text)))

    pool_rows, gate_rows, sheet_rows = [], [], []
    rng = random.Random(args.seed)
    for _, q in queries.iterrows():
        gate_rows.append({"query_id": q.query_id, "type": q.type, "query": q["query"],
                          "bm25_gate": round(retriever.bm25_top_score(q["query"]), 2)})
        if q.type != "construction":
            continue
        seen = set()
        for mode in modes:
            for hit in retriever.search(q["query"], mode=mode, k=args.k):
                pool_rows.append({"query_id": q.query_id, "mode": mode, "rank": hit["rank"], "record_id": hit["record_id"]})
                seen.add(hit["record_id"])
        ids = sorted(seen)
        rng.shuffle(ids)
        for rid in ids:
            sheet_rows.append([q.query_id, q["query"], rid, text_by_id[rid], None, None])

    pd.DataFrame(pool_rows).to_csv(out / "retrieval_pool.csv", index=False)
    pd.DataFrame(gate_rows).to_csv(out / "query_gate_scores.csv", index=False)

    wb = Workbook()
    ws = wb.active
    ws.title = "judging"
    headers = ["query_id", "query", "record_id", "abstract", "relevance", "note"]
    ws.append(headers)
    for row in sheet_rows:
        ws.append(row)
    dv = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True, showErrorMessage=True)
    dv.add(f"E2:E{len(sheet_rows) + 1}")
    ws.add_data_validation(dv)
    for letter, width in {"A": 9, "B": 40, "C": 12, "D": 90, "E": 11, "F": 28}.items():
        ws.column_dimensions[letter].width = width
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E78")
    for r in range(2, len(sheet_rows) + 2):
        for c in range(1, 7):
            ws.cell(row=r, column=c).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[r].height = 75
    ws.freeze_panes = "E2"
    wb.save(out / "RETRIEVAL_judging.xlsx")
    print(f"wrote {out / 'RETRIEVAL_judging.xlsx'}: {len(sheet_rows)} rows to judge for {queries[queries.type == 'construction'].shape[0]} queries")


if __name__ == "__main__":
    main()
