CAUSE = {
    "fall_from_height": "Worker falls from a higher level to a lower one: roof, ladder, scaffold, floor opening, skylight, platform, structure.",
    "fall_same_level": "Slip, trip or fall on the same level.",
    "struck_by": "Hit by a moving object, vehicle, falling object, swinging load, flying fragment or tool. Includes running into a fixed object.",
    "caught_in_between": "Crushed, pinned, trapped or pulled in: between equipment and a surface, in machinery, under a rolled-over vehicle.",
    "collapse_cave_in": "Trench cave-in, wall, floor, roof or structure collapse that buries or crushes the worker.",
    "electrocution": "Contact with electrical energy: power lines, wiring, fixtures, tools, equipment touching live lines.",
    "fire_explosion": "Fire, explosion or burn, including flash fires and hot-work ignitions.",
    "harmful_exposure": "Heat illness, toxic gas or fumes, oxygen-deficient air, chemicals, drowning not caused by another event first.",
    "medical_event": "Heart attack, stroke or collapse with no hazardous event described in the narrative.",
    "other_unclear": "Anything that fits none of the above, or the narrative is too short to decide.",
}

ACTIVITY = {
    "roofing": "Installing, repairing or walking on a roof, roof decking, skylights, sheeting.",
    "framing_carpentry": "Framing, rafters, formwork, shuttering, wood and general carpentry, decking.",
    "interior_finishing": "Drywall, ceilings, insulation, painting, flooring, fixtures indoors.",
    "exterior_finishing": "Siding, windows, facade, exterior painting, sheds, signage outdoors.",
    "electrical_work": "Wiring, troubleshooting, installing fixtures, working near power lines.",
    "excavation_trenching": "Digging, trenching, pipe laying in trenches, working in or near excavations.",
    "demolition_dismantling": "Demolition, tearing down, removing structures, dismantling decks or scaffolds.",
    "concrete_masonry": "Pouring, cutting or finishing concrete, brick and block work, wall cutting.",
    "steel_welding_cutting": "Structural steel, welding, grinding, torch or saw cutting of metal.",
    "road_work_traffic": "Paving, milling, road marking, flagging, working beside moving traffic.",
    "lifting_rigging_handling": "Crane and hoist work, rigging, unloading, moving heavy materials, pole setting.",
    "vehicle_equipment_operation": "Driving or operating trucks and mobile plant, backing up, loading or unloading vehicles.",
    "utility_pipe_confined_space": "Pipelines, tanks, sewers, manholes, gas lines, confined spaces.",
    "general_other": "Cleanup, lay-out, supervising, travelling on site, or activity not stated.",
}

EQUIPMENT = {
    "ladder": "Ladder of any kind.",
    "scaffold_lift_platform": "Scaffold, mast climber, aerial lift, scissor lift, elevated work platform, mezzanine platform.",
    "vehicle_mobile_equipment": "Dump truck, excavator or trackhoe, bulldozer, loader, milling machine, forklift, backhoe, other mobile plant.",
    "crane_hoist_rigging": "Crane, derrick, hoist, slings, pulleys, rigging gear, lifted load.",
    "power_hand_tool": "Saw, grinder, nail gun, drill, press, other power or hand tools, machinery with moving parts.",
    "electrical_wiring_line": "Wiring, fixtures, drop light, energized line, electrical panel, power line.",
    "structure_surface_opening": "Roof surface, skylight, floor or wall opening, building or wall that gave way, formwork, trench wall.",
    "pipe_tank_pressure_vessel": "Pipe, tank, pressure line, gas line, vessel, confined space.",
    "none_unspecified": "No equipment is involved, or the narrative does not say.",
}

MISSING_CONTROL = {
    "fall_protection": "Guardrails, harness and anchor, safety net, covers for openings and skylights.",
    "ladder_scaffold_setup": "Properly secured or braced ladder, complete and inspected scaffold, stable work platform.",
    "traffic_vehicle_control": "Spotter, traffic plan, backup alarm, exclusion zone from moving vehicles and plant.",
    "energy_isolation_electrical": "De-energising or lockout, testing for live parts, GFCI, line clearance distance.",
    "excavation_protection": "Trench box, shoring, sloping, keeping spoil and equipment back from the edge.",
    "guarding_proper_tool": "Machine guards, correctly rated blade or accessory, proper tool for the job.",
    "lifting_rigging_control": "Lift plan, correct rigging, exclusion zone under loads, load control.",
    "atmosphere_hot_work_control": "Gas testing, ventilation, hot-work permit, confined-space entry controls.",
    "heat_medical_prevention": "Water, rest, shade, acclimatisation, monitoring of workers.",
    "training_planning_supervision": "Hazard analysis, training, supervision, safe work method, structural assessment before work.",
    "not_determinable": "The narrative does not say or imply what control was missing.",
}

FIELDS = {
    "cause": CAUSE,
    "activity": ACTIVITY,
    "equipment": EQUIPMENT,
    "missing_control": MISSING_CONTROL,
}


import re

_CHAR_MAP = {
    "\x18": "'",
    "\x19": "'",
    "\x1c": '"',
    "\x1d": '"',
    "\x13": "-",
    "\x14": "-",
}
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def clean_text(text):
    text = str(text)
    for bad, good in _CHAR_MAP.items():
        text = text.replace(bad, good)
    text = _CONTROL.sub("", text)
    return re.sub(r"[ \t]+", " ", text).strip()
