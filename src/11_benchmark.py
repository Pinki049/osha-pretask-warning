import argparse
import os
import platform
import statistics
import time
from pathlib import Path

import pandas as pd

from retrieval import Retriever
from schema import clean_text
from warning_tool import build_warning

try:
    import psutil
except ImportError:
    psutil = None


def rss_mb():
    return round(psutil.Process(os.getpid()).memory_info().rss / 1e6, 0) if psutil else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/all_clean.csv")
    parser.add_argument("--extractions", default="results/llm_extractions.csv")
    parser.add_argument("--queries", default="data/queries.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    t0 = time.time()
    data = pd.read_csv(args.data)
    corpus = data[data["is_construction_coded"]].reset_index(drop=True)
    corpus["abstract_clean"] = corpus["abstract"].map(clean_text)
    ext = pd.read_csv(args.extractions).set_index("record_id")
    load_data = time.time() - t0

    t0 = time.time()
    retriever = Retriever(corpus)
    build_index = time.time() - t0
    mem_after_load = rss_mb()

    queries = pd.read_csv(args.queries)
    queries = queries[queries["type"] == "construction"]["query"].tolist()

    rows = []
    for mode in retriever.available_modes():
        if mode == "tfidf":
            continue
        times = []
        for q in queries:
            t = time.time()
            build_warning(q, retriever, corpus, ext, mode=mode, k=3, min_score=0)
            times.append(time.time() - t)
        rows.append({
            "mode": mode,
            "queries": len(times),
            "median_seconds": round(statistics.median(times), 3),
            "p95_seconds": round(sorted(times)[int(0.95 * (len(times) - 1))], 3),
            "max_seconds": round(max(times), 3),
        })
    table = pd.DataFrame(rows)

    info = {
        "reports_indexed": len(corpus),
        "load_data_seconds": round(load_data, 1),
        "build_index_seconds": round(build_index, 1),
        "dense_search_available": retriever.has_dense,
        "process_memory_mb_after_loading": mem_after_load,
        "process_memory_mb_after_queries": rss_mb(),
        "dense_embeddings_file_mb": round(Path("data/processed/dense_embeddings.npz").stat().st_size / 1e6, 2) if Path("data/processed/dense_embeddings.npz").exists() else None,
        "python": platform.python_version(),
        "machine": platform.platform(),
        "cpu_count": os.cpu_count(),
        "gpu_used_for_search": False,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "benchmark_latency.csv", index=False)
    pd.Series(info).to_csv(out / "benchmark_system.csv", header=["value"])
    print("=== end-to-end warning latency (retrieve, quote, ground-check), per query ===")
    print(table.to_string(index=False))
    print("\n=== system ===")
    for k, v in info.items():
        print(f"{k}: {v}")
    if psutil is None:
        print("\n(install psutil for memory numbers: python -m pip install psutil)")


if __name__ == "__main__":
    main()
