import re

from schema import CAUSE, ACTIVITY, EQUIPMENT, MISSING_CONTROL

CAUSE_RULES = [
    ("medical_event", r"heart attack|cardiac|myocardial|\bstroke\b|natural causes"),
    ("electrocution", r"electrocut|electric(al)? shock|energi[sz]ed|shocked|live wire|power ?line|contacted (an? )?(overhead )?(power|electric)"),
    ("fire_explosion", r"explo(sion|ded|de)|\bfire\b|flash ?fire|ignit|flammable|\bburn"),
    ("collapse_cave_in", r"cave[- ]?in|collaps|buried|engulfed"),
    ("caught_in_between", r"caught (in|between|under|on)|crushed|pinned|trapped|rolled over|overturn|pulled into|entangle|pinch"),
    ("fall_from_height", r"\bfell\b|\bfall(s|en|ing)? (from|off|through|down|to)\b|\bfell (from|off|through)"),
    ("struck_by", r"struck|hit by|run over|ran over|backed (over|into)|flying|swung|kicked back|fell (on|onto)|knocked"),
    ("harmful_exposure", r"heat|overcome|carbon monoxide|\bgas\b|fumes|inhal|toxic|chemical|asphyxia|oxygen|drown|hypotherm|dehydrat"),
    ("fall_same_level", r"slipped|tripped|stumbled"),
]

ACTIVITY_RULES = [
    ("roofing", r"\broof|skylight|shingl|truss"),
    ("excavation_trenching", r"trench|excavat|backhoe|trackhoe|\bdigging|\bditch"),
    ("demolition_dismantling", r"demoli|dismantl|tearing down|tear down|deconstruct"),
    ("road_work_traffic", r"paving|asphalt|milling|\broad|highway|flagger|traffic|pavement"),
    ("lifting_rigging_handling", r"crane|rigging|hoist|boom truck|lifting|\bsling|derrick|unload|forklift"),
    ("concrete_masonry", r"concrete|masonry|brick|cinder|mortar|cement|stucco"),
    ("steel_welding_cutting", r"weld|\bsteel|iron ?work|grinder|torch|rebar|girder"),
    ("utility_pipe_confined_space", r"\bpipe|pipeline|sewer|\btank|confined|gas line|manhole|vault|hydrant"),
    ("electrical_work", r"electrical|wiring|\bwire|conduit|electrician|light fixture|transformer|circuit|outlet"),
    ("framing_carpentry", r"\bfram(e|ing)|carpent|rafter|joist|plywood|lumber|formwork|shuttering|\bwood"),
    ("exterior_finishing", r"siding|window|facade|gutter|exterior|\bsign\b|chimney"),
    ("interior_finishing", r"drywall|ceiling|insulation|paint|flooring|\btile|cabinet|interior|attic|spackle|plaster"),
    ("vehicle_equipment_operation", r"\bdriv|\btruck|backing|operat|loader|bulldozer|tractor|skid steer|\bdump"),
]

EQUIPMENT_RULES = [
    ("ladder", r"ladder"),
    ("scaffold_lift_platform", r"scaffold|aerial lift|scissor lift|boom lift|bucket truck|man ?lift|mast climber|work platform|elevated platform|basket"),
    ("crane_hoist_rigging", r"\bcrane|hoist|derrick|\bsling|rigging|pulley|winch"),
    ("vehicle_mobile_equipment", r"truck|trackhoe|excavator|bulldozer|loader|backhoe|forklift|skid steer|tractor|roller|milling machine|paver|vehicle|dozer|grader|bobcat|trailer"),
    ("power_hand_tool", r"\bsaw\b|grinder|nail gun|\bdrill|hammer|jackhammer|\btool|\bpress\b|\bblade|chipper|cutter"),
    ("electrical_wiring_line", r"\bwire|wiring|power ?line|energi[sz]ed|fixture|conduit|electrical panel|cable|transformer|drop light|extension cord"),
    ("pipe_tank_pressure_vessel", r"\bpipe|\btank|vessel|gas line|pressuri|confined|manhole|sewer|vault"),
    ("structure_surface_opening", r"skylight|\broof|opening|\bhole\b|\bwall|\bfloor|trench|formwork|ceiling|joist|truss|\bdeck"),
]

MISSING_CONTROL_RULES = [
    ("energy_isolation_electrical", r"energi[sz]ed|electrocut|shock|lockout|de-energi|power ?line|live wire"),
    ("excavation_protection", r"trench|cave[- ]?in|shoring|sloping|excavat"),
    ("atmosphere_hot_work_control", r"\bgas\b|fumes|oxygen|confined|explo|welding|torch|vapor|flammable"),
    ("heat_medical_prevention", r"\bheat|dehydrat|temperature|heat stroke"),
    ("lifting_rigging_control", r"crane|rigging|\bsling|hoist|boom|derrick|suspended load"),
    ("fall_protection", r"harness|lanyard|guard ?rail|safety net|fall protection|fall arrest|anchor|unprotected|skylight|opening|\bedge|\bfell\b"),
    ("ladder_scaffold_setup", r"ladder|scaffold|\bbrace|plank"),
    ("traffic_vehicle_control", r"spotter|backing|backed|run over|ran over|traffic|flagger|dump truck|milling|struck by (a|an|the) (\w+ )?(truck|vehicle|loader)"),
    ("guarding_proper_tool", r"\bguard|\bsaw\b|grinder|\bblade|kick ?back|nail gun|\bpress\b"),
    ("training_planning_supervision", r"collaps|structural|demoli|dismantl"),
]

DEFAULTS = {
    "cause": "other_unclear",
    "activity": "general_other",
    "equipment": "none_unspecified",
    "missing_control": "not_determinable",
}

RULES = {
    "cause": CAUSE_RULES,
    "activity": ACTIVITY_RULES,
    "equipment": EQUIPMENT_RULES,
    "missing_control": MISSING_CONTROL_RULES,
}

_COMPILED = {
    field: [(label, re.compile(pattern, re.IGNORECASE)) for label, pattern in rules]
    for field, rules in RULES.items()
}

_VALID = {"cause": CAUSE, "activity": ACTIVITY, "equipment": EQUIPMENT, "missing_control": MISSING_CONTROL}
for _field, _rules in RULES.items():
    for _label, _ in _rules:
        assert _label in _VALID[_field], (_field, _label)


def predict_field(field, text):
    for label, pattern in _COMPILED[field]:
        if pattern.search(text):
            return label
    return DEFAULTS[field]


def predict_all(text):
    return {field: predict_field(field, text) for field in RULES}
