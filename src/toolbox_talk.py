import argparse

from schema import MISSING_CONTROL
from warning_tool import build_warning, load_resources

QUESTIONS = {
    "fall_protection": "Where are the open edges, openings and skylights on today's job, and is each one guarded or covered?",
    "ladder_scaffold_setup": "Who has checked that every ladder is secured and every scaffold is complete, braced and inspected?",
    "traffic_vehicle_control": "Where will vehicles and plant move today, and who is the spotter keeping people out of their path?",
    "energy_isolation_electrical": "Have we located every power line and energy source, and is each one isolated or kept at a safe distance?",
    "excavation_protection": "Is every trench or excavation sloped, shored or boxed, and where do the spoil and the plant sit?",
    "guarding_proper_tool": "Is each tool the right one for the job, with its guards in place and in good order?",
    "lifting_rigging_control": "Who is signalling the lift, and is anyone standing under or within reach of the load?",
    "atmosphere_hot_work_control": "Has the air been tested and ventilated, and do we have a permit for hot work or confined-space entry?",
    "heat_medical_prevention": "Where are the water and shade, and who is watching for early signs that someone is unwell?",
    "training_planning_supervision": "Has everyone on this task been briefed on the steps and the hazards, and who is supervising?",
}
GENERIC = [
    "What is the worst thing that could go wrong on this task, and what stops it?",
    "What could change during the shift (weather, people, equipment) that would make this unsafe?",
    "If something looks wrong, who do you tell, and do you have the authority to stop work?",
]


def make_talk(w):
    if w.get("status") != "ok":
        return "No similar past accident was found, so no toolbox talk is generated. Use your normal job hazard analysis."
    lines = ["TOOLBOX TALK (about 2 minutes)", f"Task today: {w['query']}", ""]
    if w.get("confidence") == "weak":
        lines += ["Note: these past accidents are only loosely related. Use them as general context.", ""]
    lines.append("1. Why we are talking about this")
    lines.append("Workers doing similar work were hurt before. Read these aloud:")
    for item in w["items"]:
        outcome = "fatal" if item["outcome"] == "Fatal" else "injury"
        lines.append(f"- Record {item['record_id']} ({item['event_date']}, {outcome}): \"{item['quote'][-1]}\"")
    lines += ["", "2. What to check before we start"]
    if w["controls"]:
        for c in w["controls"]:
            ids = ", ".join(str(r) for r in c["records"])
            lines.append(f"- {c['control']} (missing in records {ids}): {c['meaning']}")
    else:
        lines.append("- None of the three reports states a missing control. Check the circumstances above.")
    lines += ["", "3. Three questions for the crew"]
    questions = []
    for c in w["controls"]:
        q = QUESTIONS.get(c["control"])
        if q and q not in questions:
            questions.append(q)
    for g in GENERIC:
        if len(questions) >= 3:
            break
        questions.append(g)
    for i, q in enumerate(questions[:3], 1):
        lines.append(f"{i}. {q}")
    lines += ["", "Sources: OSHA construction accident reports, 2015 to 2017. Missing controls were inferred by a language model. "
              "The control descriptions and the questions are general guidance, not text from the reports."]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--data", default="data/processed/all_clean.csv")
    parser.add_argument("--extractions", default="results/llm_extractions.csv")
    parser.add_argument("--no-dense", action="store_true")
    args = parser.parse_args()
    retriever, corpus, ext = load_resources(args.data, args.extractions, use_dense=not args.no_dense)
    w = build_warning(args.query, retriever, corpus, ext, mode="hybrid", k=3)
    print(make_talk(w))


if __name__ == "__main__":
    main()
