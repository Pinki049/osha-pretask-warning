import argparse
from pathlib import Path

import pandas as pd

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

NATURE_TO_CAUSE = {
    "Electrocution": {"electrocution"},
    "Fire Burn": {"fire_explosion"},
    "Asphyxiation, Drowning": {"harmful_exposure", "caught_in_between", "fall_from_height"},
    "Heat Exhaustion": {"harmful_exposure"},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", default="results/llm_extractions.csv")
    parser.add_argument("--data", default="data/processed/all_clean.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    llm = pd.read_csv(args.llm)
    data = pd.read_csv(args.data)
    df = llm.merge(
        data[["record_id", "is_construction_coded", "event_type_label", "nature_of_inj_label", "degree_of_injury"]],
        on="record_id", how="inner")
    df = df[df["is_construction_coded"]]
    print(f"construction records with LLM output: {len(df)}")

    ev = df[df["event_type_label"].isin(EVENT_TO_CAUSE)].copy()
    ev["dataset_cause"] = ev["event_type_label"].map(EVENT_TO_CAUSE)
    ev["match"] = ev["cause"] == ev["dataset_cause"]
    print(f"\n=== check 1: LLM cause vs the dataset's Event type ({len(ev)} records where the code maps to my scheme) ===")
    print(f"overall agreement: {ev['match'].mean():.3f}")
    per = ev.groupby("event_type_label").agg(records=("match", "size"), agreement=("match", "mean")).round(3)
    print(per.to_string())
    per.to_csv(out / "corpus_consistency_event_type.csv")
    pd.crosstab(ev["dataset_cause"], ev["cause"], rownames=["dataset code"], colnames=["llm"]).to_csv(out / "corpus_confusion_event_type.csv")

    nat = df[df["nature_of_inj_label"].isin(NATURE_TO_CAUSE)].copy()
    nat["match"] = [c in NATURE_TO_CAUSE[n] for c, n in zip(nat["cause"], nat["nature_of_inj_label"])]
    print(f"\n=== check 2: LLM cause vs the dataset's Nature of Injury (only natures that point clearly to a cause; {len(nat)} records) ===")
    per2 = nat.groupby("nature_of_inj_label").agg(records=("match", "size"), agreement=("match", "mean")).round(3)
    print(per2.to_string())
    per2.to_csv(out / "corpus_consistency_nature_of_injury.csv")

    med = df[df["cause"] == "medical_event"]
    print(f"\nLLM labelled {len(med)} records as medical_event; {int((med['degree_of_injury'] == 'Fatal').sum())} of them are fatal in the dataset.")


if __name__ == "__main__":
    main()
