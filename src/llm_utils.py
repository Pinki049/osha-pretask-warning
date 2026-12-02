import json
import os
import re
import time

import pandas as pd

from schema import FIELDS, clean_text

DEFAULTS = {
    "cause": "other_unclear",
    "activity": "general_other",
    "equipment": "none_unspecified",
    "missing_control": "not_determinable",
}

RULES_TEXT = """Rules:
- Use only what the report says or clearly implies. Do not guess.
- cause: label the FIRST harmful event in the chain. A fall into water followed by drowning is fall_from_height.
- Hit or run over by a moving vehicle or plant is struck_by. Pinned, crushed or trapped between machinery and something fixed, or under a rolled-over machine, is caught_in_between.
- Electrical contact is electrocution even if a fall follows.
- activity: what the worker was doing at the moment of the accident, not their trade.
- equipment: the single item most directly involved in the injury. Use none_unspecified if nothing is named.
- missing_control: only if the report states or clearly implies what safety measure was missing. Otherwise use not_determinable.
- Every value must be copied exactly from the allowed lists."""

EXAMPLES = [
    (
        "An employee was walking along the leading edge of a roof without a harness and fell 15 feet to the ground.",
        {"cause": "fall_from_height", "activity": "roofing", "equipment": "structure_surface_opening", "missing_control": "fall_protection"},
    ),
    (
        "A flagger was directing traffic at a road work zone when a passing car left its lane and struck him. No barrier separated the workers from traffic.",
        {"cause": "struck_by", "activity": "road_work_traffic", "equipment": "vehicle_mobile_equipment", "missing_control": "traffic_vehicle_control"},
    ),
]


def field_block():
    lines = []
    for field, options in FIELDS.items():
        lines.append(f"{field}:")
        for value, meaning in options.items():
            lines.append(f"  - {value}: {meaning}")
    return "\n".join(lines)


def build_messages(abstract):
    system = (
        "You extract structured fields from short workplace accident reports. "
        "Answer with one JSON object on a single line and nothing else."
    )
    shots = "\n\n".join(
        f"Report: {text}\nJSON: {json.dumps(answer)}" for text, answer in EXAMPLES
    )
    user = (
        "Fields and allowed values:\n"
        f"{field_block()}\n\n{RULES_TEXT}\n\n"
        f"Examples:\n{shots}\n\n"
        f"Report: {clean_text(abstract)}\nJSON:"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_output(raw):
    raw = str(raw)
    values = {}
    match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                values = {k: str(v).strip() for k, v in parsed.items()}
        except json.JSONDecodeError:
            values = {}
    if not values:
        for field in FIELDS:
            found = re.search(rf'"{field}"\s*:\s*"([A-Za-z_]+)"', raw)
            if found:
                values[field] = found.group(1)

    result = {}
    for field, options in FIELDS.items():
        value = values.get(field)
        ok = value in options
        result[field] = value if ok else DEFAULTS[field]
        result[f"{field}_valid"] = ok
    result["raw_output"] = raw.strip()
    return result


def extract_all(df, generate_fn, out_path, batch_size=12, model_name="", log_every=10):
    done = set()
    if os.path.exists(out_path):
        done = set(pd.read_csv(out_path)["record_id"])
    todo = df[~df["record_id"].isin(done)].copy()
    todo["_len"] = todo["abstract"].astype(str).str.len()
    todo = todo.sort_values("_len")
    total = len(todo)
    print(f"already done: {len(done)}, to do: {total}")
    start = time.time()
    for b, i in enumerate(range(0, total, batch_size)):
        chunk = todo.iloc[i:i + batch_size]
        outputs = generate_fn(chunk["abstract"].astype(str).tolist())
        rows = []
        for rid, raw in zip(chunk["record_id"], outputs):
            rows.append({"record_id": int(rid), **parse_output(raw), "model": model_name})
        write_header = not os.path.exists(out_path)
        pd.DataFrame(rows).to_csv(out_path, mode="a", header=write_header, index=False, encoding="utf-8")
        if (b + 1) % log_every == 0 or i + batch_size >= total:
            finished = min(i + batch_size, total)
            elapsed = time.time() - start
            eta = elapsed / finished * (total - finished)
            print(f"{finished}/{total} done, {elapsed / 60:.1f} min elapsed, about {eta / 60:.1f} min left")
    return pd.read_csv(out_path)
