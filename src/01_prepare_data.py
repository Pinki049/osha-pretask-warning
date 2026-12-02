import argparse
import re
from pathlib import Path

import pandas as pd

RENAME = {
    "summary_nr": "record_id",
    "Event Date": "event_date",
    "Abstract Text": "abstract",
    "Event Description": "title",
    "Event Keywords": "keywords",
    "Construction End Use": "end_use_label",
    "Building Stories": "stories_label",
    "Project Cost": "proj_cost_label",
    "Project Type": "proj_type_label",
    "Degree of Injury": "degree_of_injury",
    "Nature of Injury": "nature_of_inj_label",
    "Part of Body": "part_of_body_label",
    "Event type": "event_type_label",
    "Environmental Factor": "evn_factor_label",
    "Human Factor": "hum_factor_label",
    "Task Assigned": "task_assigned_label",
}

HIDDEN_COLUMNS = [
    "title", "keywords",
    "con_end", "end_use_label", "build_stor", "stories_label",
    "proj_cost", "proj_cost_label", "proj_type", "proj_type_label",
    "degree_of_injury", "nature_of_inj", "nature_of_inj_label",
    "part_of_body", "part_of_body_label", "event_type", "event_type_label",
    "evn_factor", "evn_factor_label", "hum_factor", "hum_factor_label",
    "task_assigned", "task_assigned_label", "hazsub", "fat_cause", "fall_ht",
]

LABEL_COLUMNS = ["cause", "activity", "equipment", "missing_control", "notes"]


def normalise(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def read_id_list(path):
    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    return [int(x) for x in re.findall(r"\d{6,}", raw)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/OSHA HSE DATA_ALL ABSTRACTS 15-17_FINAL.csv")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--ids-file", default=None, help="official list of test record IDs, if you receive one")
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--friend-n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-words", type=int, default=8)
    parser.add_argument("--pool", choices=["construction", "all"], default="construction",
                        help="which records the random test sample is drawn from")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv, encoding="utf-8").rename(columns=RENAME)
    report = {"rows_in_file": len(df)}

    df["abstract"] = df["abstract"].fillna("").astype(str).str.strip()
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna("").astype(str).str.strip()

    df["word_count"] = df["abstract"].str.split().str.len()
    too_short = df["word_count"] < args.min_words
    report["dropped_too_short"] = int(too_short.sum())
    df = df[~too_short]

    before = len(df)
    df = df.drop_duplicates(subset="record_id", keep="first")
    report["dropped_duplicate_id"] = before - len(df)

    before = len(df)
    df["_norm"] = df["abstract"].map(normalise)
    df = df.drop_duplicates(subset="_norm", keep="first").drop(columns="_norm")
    report["dropped_duplicate_abstract"] = before - len(df)

    df["event_date"] = pd.to_datetime(df["event_date"], errors="coerce")
    df["is_construction_coded"] = (df["end_use_label"] != "") | (df["proj_type_label"] != "")
    df = df.sort_values("record_id").reset_index(drop=True)
    report["rows_clean"] = len(df)
    report["construction_coded_rows"] = int(df["is_construction_coded"].sum())

    if args.ids_file:
        wanted = read_id_list(args.ids_file)
        test = df[df["record_id"].isin(wanted)]
        report["test_source"] = f"official list: {args.ids_file}"
        report["ids_requested"] = len(set(wanted))
        report["ids_found"] = len(test)
        missing = sorted(set(wanted) - set(test["record_id"]))
        if missing:
            print("WARNING: these IDs were not found after cleaning:", missing[:20])
    else:
        pool = df[df["is_construction_coded"]] if args.pool == "construction" else df
        test = pool.sample(n=args.n, random_state=args.seed)
        report["test_source"] = (f"random sample, n={args.n}, seed={args.seed}, pool={args.pool} "
                                 f"({len(pool)} records) - no official list received")

    test = test.sort_values("record_id")
    report["test_rows"] = len(test)
    report["test_construction_coded"] = int(test["is_construction_coded"].sum())

    friend = test.sample(n=min(args.friend_n, len(test)), random_state=args.seed).sort_values("record_id")

    def labelling_sheet(frame):
        sheet = frame[["record_id", "abstract"]].copy()
        for col in LABEL_COLUMNS:
            sheet[col] = ""
        return sheet

    labelling_sheet(test).to_csv(out / "test_labelling_sheet.csv", index=False, encoding="utf-8-sig")
    labelling_sheet(friend).to_csv(out / "friend_labelling_sheet.csv", index=False, encoding="utf-8-sig")
    test[["record_id"] + HIDDEN_COLUMNS].to_csv(out / "test_hidden_coded_fields.csv", index=False, encoding="utf-8-sig")
    test[["record_id"]].to_csv(out / "test_ids.csv", index=False)

    df.to_csv(out / "all_clean.csv", index=False, encoding="utf-8")
    df[~df["record_id"].isin(test["record_id"])].to_csv(out / "train_pool.csv", index=False, encoding="utf-8")

    print("\n=== data preparation report ===")
    for key, value in report.items():
        print(f"{key}: {value}")
    print(f"\nfiles written to: {out.resolve()}")
    pd.Series(report).to_csv(out / "prep_report.csv", header=["value"])


if __name__ == "__main__":
    main()
