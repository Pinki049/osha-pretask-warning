import argparse
import json
import re
from pathlib import Path

import pandas as pd

from baseline_rules import _COMPILED
from retrieval import Retriever, tokenize
from schema import MISSING_CONTROL, clean_text

DENSE_MIN_SCORE = 0.335
DENSE_WEAK_SCORE = 0.40
BM25_MIN_SCORE = 7.8
MAX_QUOTE_WORDS = 45
ELLIPSIS = " [...]"


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def shorten(sentence):
    words = sentence.split()
    if len(words) <= MAX_QUOTE_WORDS:
        return sentence
    return " ".join(words[:MAX_QUOTE_WORDS]) + ELLIPSIS


def pick_quote(text, query):
    sentences = split_sentences(text)
    if not sentences:
        return []
    q_tokens = set(tokenize(query))
    scored = []
    for i, sent in enumerate(sentences):
        overlap = len(q_tokens & set(tokenize(sent)))
        scored.append((overlap, -i, i))
    scored.sort(reverse=True)
    chosen = sorted(i for _, _, i in scored[:2] if scored[0][0] > 0 or i == 0)
    if not chosen:
        chosen = [0]
    return [shorten(sentences[i]) for i in chosen]


def control_evidence(text, control):
    pattern = None
    for label, compiled in _COMPILED["missing_control"]:
        if label == control:
            pattern = compiled
            break
    if pattern is None:
        return None
    for sent in split_sentences(text):
        if pattern.search(sent):
            return shorten(sent)
    return None


def load_resources(data_path, extractions_path, use_dense=True):
    data = pd.read_csv(data_path)
    corpus = data[data["is_construction_coded"]].reset_index(drop=True)
    corpus["abstract_clean"] = corpus["abstract"].map(clean_text)
    ext = pd.read_csv(extractions_path)
    ext = ext.set_index("record_id")
    retriever = Retriever(corpus, use_dense=use_dense)
    return retriever, corpus, ext


def build_warning(query, retriever, corpus, ext, mode="hybrid", k=3, min_score=None, weak_score=None):
    if retriever.has_dense:
        kind = "dense"
        gate = retriever.dense_top_score(query)
        min_score = DENSE_MIN_SCORE if min_score is None else min_score
        weak_score = DENSE_WEAK_SCORE if weak_score is None else weak_score
    else:
        kind = "bm25"
        gate = retriever.bm25_top_score(query)
        min_score = BM25_MIN_SCORE if min_score is None else min_score
        weak_score = min_score if weak_score is None else weak_score
    result = {"query": query, "mode": mode, "gate_kind": kind, "gate_score": round(gate, 3),
              "min_score": min_score, "weak_score": weak_score}
    if gate < min_score:
        result["status"] = "no_match"
        result["message"] = (
            "No sufficiently similar past accident was found in the construction reports, so no warning is "
            "given. Use your normal job hazard analysis for this task."
        )
        return result

    hits = retriever.search(query, mode=mode, k=k)
    items = []
    control_map = {}
    for hit in hits:
        row = corpus.iloc[hit["index"]]
        rid = int(row["record_id"])
        text = row["abstract_clean"]
        control = None
        if rid in ext.index:
            control = ext.loc[rid, "missing_control"]
        stated = control if control and control != "not_determinable" else None
        item = {
            "rank": hit["rank"],
            "record_id": rid,
            "event_date": str(row["event_date"])[:10],
            "outcome": str(row["degree_of_injury"]),
            "retrieval_score": round(hit["score"], 4),
            "quote": pick_quote(text, query),
            "missing_control": stated,
            "control_evidence": control_evidence(text, stated) if stated else None,
        }
        items.append(item)
        if stated:
            control_map.setdefault(stated, []).append(rid)

    result["status"] = "ok"
    result["confidence"] = "weak" if gate < weak_score else "normal"
    result["items"] = items
    result["controls"] = [
        {"control": c, "meaning": MISSING_CONTROL[c], "records": ids} for c, ids in control_map.items()
    ]
    result["grounding"] = verify_grounding(result, corpus)
    return result


def verify_grounding(result, corpus):
    texts = dict(zip(corpus["record_id"].astype(int), corpus["abstract_clean"]))
    retrieved = {item["record_id"] for item in result["items"]}
    checked = passed = 0
    problems = []
    for item in result["items"]:
        text = texts.get(item["record_id"], "")
        snippets = list(item["quote"])
        if item.get("control_evidence"):
            snippets.append(item["control_evidence"])
        for snip in snippets:
            checked += 1
            core = snip.replace(ELLIPSIS, "").strip()
            if core and core in text:
                passed += 1
            else:
                problems.append((item["record_id"], snip[:60]))
    for claim in result.get("controls", []):
        for rid in claim["records"]:
            checked += 1
            if rid in retrieved:
                passed += 1
            else:
                problems.append((rid, "control cites a record that was not retrieved"))
    return {"checked": checked, "passed": passed, "all_passed": checked == passed, "problems": problems}


def format_warning(w):
    lines = [f"PRE-TASK WARNING", f"Planned work: {w['query']}", ""]
    if w["status"] == "no_match":
        lines.append(w["message"])
        lines.append(f"(best {w['gate_kind']} similarity {w['gate_score']} is below the threshold {w['min_score']})")
        return "\n".join(lines)
    if w["confidence"] == "weak":
        lines.append(f"WEAK MATCH (similarity {w['gate_score']}): the past accidents below are only loosely related. "
                     "Treat them as general context, not as a specific warning.")
        lines.append("")
    lines.append("Most similar past accidents (quoted from the reports):")
    for item in w["items"]:
        lines.append(f"\n{item['rank']}. Record {item['record_id']} | {item['event_date']} | {item['outcome']}")
        for q in item["quote"]:
            lines.append(f'   "{q}"')
        if item["missing_control"]:
            meaning = MISSING_CONTROL[item["missing_control"]]
            lines.append(f"   Control that was missing (inferred from the report): {item['missing_control']}")
            lines.append(f"   General guidance for this control (not from the report): {meaning}")
            evidence = item.get("control_evidence")
            if evidence and evidence not in item["quote"]:
                lines.append(f'   Evidence in the report: "{evidence}"')
            elif not evidence:
                lines.append("   (No single sentence states this; the category was inferred from the report as a whole.)")
        else:
            lines.append("   The report does not say which control was missing.")
    lines.append("\nControls to check before starting this task:")
    if w["controls"]:
        for c in w["controls"]:
            ids = ", ".join(str(r) for r in c["records"])
            lines.append(f"- {c['control']} (missing in records {ids}). General guidance, not from the reports: {c['meaning']}")
    else:
        lines.append("- None of the three reports states a missing control. Check the quoted circumstances above.")
    g = w["grounding"]
    lines.append(f"\nGrounding check: {g['passed']}/{g['checked']} quotes and citations verified against the source records.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--mode", default="hybrid", choices=["bm25", "tfidf", "dense", "hybrid"])
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--min-score", type=float, default=None, help="refusal threshold (default depends on the gate type)")
    parser.add_argument("--weak-score", type=float, default=None, help="below this similarity the warning is labelled a weak match")
    parser.add_argument("--data", default="data/processed/all_clean.csv")
    parser.add_argument("--extractions", default="results/llm_extractions.csv")
    parser.add_argument("--no-dense", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    retriever, corpus, ext = load_resources(args.data, args.extractions, use_dense=not args.no_dense)
    if not retriever.has_dense and not args.no_dense:
        print(f"note: {retriever.dense_error}; hybrid mode uses keyword scoring only\n")
    w = build_warning(args.query, retriever, corpus, ext, mode=args.mode, k=args.k,
                      min_score=args.min_score, weak_score=args.weak_score)
    print(json.dumps(w, indent=2, default=str) if args.json else format_warning(w))


if __name__ == "__main__":
    main()