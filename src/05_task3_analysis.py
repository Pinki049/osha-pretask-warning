import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schema import ACTIVITY, CAUSE


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def summarise(df, keys):
    grouped = df.groupby(keys).agg(n=("fatal", "size"), fatal=("fatal", "sum")).reset_index()
    grouped["pct_fatal"] = (grouped["fatal"] / grouped["n"]).round(3)
    bounds = grouped.apply(lambda r: wilson(r["fatal"], r["n"]), axis=1)
    grouped["ci95_low"] = [round(b[0], 3) for b in bounds]
    grouped["ci95_high"] = [round(b[1], 3) for b in bounds]
    grouped["share_of_all_reports"] = (grouped["n"] / len(df)).round(3)
    return grouped


def draw_heatmaps(df, min_n, path):
    acts = list(ACTIVITY)
    causes = list(CAUSE)
    counts = pd.crosstab(df["activity"], df["cause"]).reindex(index=acts, columns=causes, fill_value=0)
    fatal = df[df["fatal"] == 1]
    fatal_counts = pd.crosstab(fatal["activity"], fatal["cause"]).reindex(index=acts, columns=causes, fill_value=0)
    pct = (fatal_counts / counts.replace(0, np.nan)) * 100
    pct = pct.where(counts >= min_n)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for ax, data, title, fmt in [
        (axes[0], counts, "Number of reports (all severities)", "{:.0f}"),
        (axes[1], pct, f"Percent fatal (only cells with at least {min_n} reports)", "{:.0f}"),
    ]:
        arr = data.to_numpy(dtype=float)
        im = ax.imshow(arr, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(len(causes)))
        ax.set_xticklabels(causes, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(acts)))
        ax.set_yticklabels(acts, fontsize=8)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                if not np.isnan(arr[i, j]) and arr[i, j] > 0:
                    ax.text(j, i, fmt.format(arr[i, j]), ha="center", va="center", fontsize=7)
        ax.set_title(title, fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", default="results/llm_extractions.csv")
    parser.add_argument("--data", default="data/processed/all_clean.csv")
    parser.add_argument("--out", default="results")
    parser.add_argument("--min-n", type=int, default=8)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    llm = pd.read_csv(args.llm)
    data = pd.read_csv(args.data)[["record_id", "degree_of_injury", "is_construction_coded"]]
    df = llm.merge(data, on="record_id", how="inner")
    df = df[df["is_construction_coded"]].copy()
    df["fatal"] = (df["degree_of_injury"].str.strip().str.lower() == "fatal").astype(int)

    n_all = len(df)
    valid = df[["cause_valid", "activity_valid"]].all(axis=1)
    print(f"construction records with LLM labels: {n_all}; with valid cause and activity: {int(valid.sum())}")
    df = df[valid]

    print(f"overall: {int(df['fatal'].sum())} fatal of {len(df)} ({df['fatal'].mean():.1%}), nonfatal {len(df) - int(df['fatal'].sum())}")

    pair = summarise(df, ["activity", "cause"])
    pair = pair.sort_values(["pct_fatal", "n"], ascending=[False, False])
    pair.to_csv(out / "task3_pair_table.csv", index=False)
    summarise(df, ["activity"]).sort_values("n", ascending=False).to_csv(out / "task3_by_activity.csv", index=False)
    summarise(df, ["cause"]).sort_values("n", ascending=False).to_csv(out / "task3_by_cause.csv", index=False)

    solid = pair[pair["n"] >= args.min_n]
    print(f"\n=== activity-cause pairs with at least {args.min_n} reports, highest share fatal first ===")
    print(solid.head(12).to_string(index=False))
    print(f"\n=== most frequent pairs ===")
    print(pair.sort_values("n", ascending=False).head(10).to_string(index=False))
    print(f"\npairs in the table: {len(pair)}, pairs with at least {args.min_n} reports: {len(solid)}")

    draw_heatmaps(df, args.min_n, out / "task3_heatmap.png")
    print(f"\nsaved tables and {out / 'task3_heatmap.png'}")


if __name__ == "__main__":
    main()
