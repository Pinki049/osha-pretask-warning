# Labelling Guide: construction accident narratives

Purpose: give every accident narrative four structured labels so the records can be counted and searched. These labels are the ground truth used to test the LLM extractor and the keyword baseline.

## General rules

1. Read only the abstract text. Do not look at any coded field of the dataset (event type, injury degree, keywords, headline) until all labelling is finished.
2. Choose exactly one value per field, from the dropdown. Do not invent new values.
3. Label what the narrative says or clearly implies. Do not use outside knowledge to guess.
4. When in doubt between two values, apply the tie-break rules below. If still unsure, pick the closer one and write the doubt in the notes column.
5. Label in one sitting per 30 records, and do not change earlier labels after seeing later records, except to fix a plain mistake.

## Tie-break rules

- **First harmful event wins (cause).** Label the event that started the injury chain. A worker who falls from a deck into a river and drowns is fall_from_height. A trackhoe that overturns and traps a worker is caught_in_between, even if drowning followed.
- **Run over versus trapped.** Worker hit or run over by a moving vehicle or plant: struck_by. Worker pinned or crushed between machinery and something fixed, or under a rolled-over machine: caught_in_between.
- **Electrical contact** is electrocution even when a fall follows. A fall caused by an electric shock is still electrocution.
- **Falls through a roof or skylight** are fall_from_height, and the equipment is structure_surface_opening.
- **Medical event** is only for cases where no hazardous event is described (heart attack while working, collapse from illness). Heat illness with a heat description is harmful_exposure.
- **Activity** is what the worker was doing at the moment of the accident, not their trade. A carpenter walking across a roof while applying compound is roofing.
- **Equipment** is the single item most directly involved in the injury. A ladder fall is ladder. A worker hit by a dump truck is vehicle_mobile_equipment. Use none_unspecified if nothing is named.
- **Missing control** must be stated or clearly implied by the narrative (for example, 'scaffold was missing guardrails' gives fall_protection or ladder_scaffold_setup; 'no spotter' gives traffic_vehicle_control). If the narrative does not tell you, use not_determinable. Do not guess.
- **Scaffold missing guardrails or braces:** use ladder_scaffold_setup if the problem is the scaffold itself (missing braces, unstable platform). Use fall_protection if the problem is no guardrail, harness or cover.

## Cause (what kind of accident)

| Value | Meaning |
|---|---|
| `fall_from_height` | Worker falls from a higher level to a lower one: roof, ladder, scaffold, floor opening, skylight, platform, structure. |
| `fall_same_level` | Slip, trip or fall on the same level. |
| `struck_by` | Hit by a moving object, vehicle, falling object, swinging load, flying fragment or tool. Includes running into a fixed object. |
| `caught_in_between` | Crushed, pinned, trapped or pulled in: between equipment and a surface, in machinery, under a rolled-over vehicle. |
| `collapse_cave_in` | Trench cave-in, wall, floor, roof or structure collapse that buries or crushes the worker. |
| `electrocution` | Contact with electrical energy: power lines, wiring, fixtures, tools, equipment touching live lines. |
| `fire_explosion` | Fire, explosion or burn, including flash fires and hot-work ignitions. |
| `harmful_exposure` | Heat illness, toxic gas or fumes, oxygen-deficient air, chemicals, drowning not caused by another event first. |
| `medical_event` | Heart attack, stroke or collapse with no hazardous event described in the narrative. |
| `other_unclear` | Anything that fits none of the above, or the narrative is too short to decide. |

## Activity (what the worker was doing)

| Value | Meaning |
|---|---|
| `roofing` | Installing, repairing or walking on a roof, roof decking, skylights, sheeting. |
| `framing_carpentry` | Framing, rafters, formwork, shuttering, wood and general carpentry, decking. |
| `interior_finishing` | Drywall, ceilings, insulation, painting, flooring, fixtures indoors. |
| `exterior_finishing` | Siding, windows, facade, exterior painting, sheds, signage outdoors. |
| `electrical_work` | Wiring, troubleshooting, installing fixtures, working near power lines. |
| `excavation_trenching` | Digging, trenching, pipe laying in trenches, working in or near excavations. |
| `demolition_dismantling` | Demolition, tearing down, removing structures, dismantling decks or scaffolds. |
| `concrete_masonry` | Pouring, cutting or finishing concrete, brick and block work, wall cutting. |
| `steel_welding_cutting` | Structural steel, welding, grinding, torch or saw cutting of metal. |
| `road_work_traffic` | Paving, milling, road marking, flagging, working beside moving traffic. |
| `lifting_rigging_handling` | Crane and hoist work, rigging, unloading, moving heavy materials, pole setting. |
| `vehicle_equipment_operation` | Driving or operating trucks and mobile plant, backing up, loading or unloading vehicles. |
| `utility_pipe_confined_space` | Pipelines, tanks, sewers, manholes, gas lines, confined spaces. |
| `general_other` | Cleanup, lay-out, supervising, travelling on site, or activity not stated. |

## Equipment involved (main item)

| Value | Meaning |
|---|---|
| `ladder` | Ladder of any kind. |
| `scaffold_lift_platform` | Scaffold, mast climber, aerial lift, scissor lift, elevated work platform, mezzanine platform. |
| `vehicle_mobile_equipment` | Dump truck, excavator or trackhoe, bulldozer, loader, milling machine, forklift, backhoe, other mobile plant. |
| `crane_hoist_rigging` | Crane, derrick, hoist, slings, pulleys, rigging gear, lifted load. |
| `power_hand_tool` | Saw, grinder, nail gun, drill, press, other power or hand tools, machinery with moving parts. |
| `electrical_wiring_line` | Wiring, fixtures, drop light, energized line, electrical panel, power line. |
| `structure_surface_opening` | Roof surface, skylight, floor or wall opening, building or wall that gave way, formwork, trench wall. |
| `pipe_tank_pressure_vessel` | Pipe, tank, pressure line, gas line, vessel, confined space. |
| `none_unspecified` | No equipment is involved, or the narrative does not say. |

## Missing control (what would most likely have prevented it)

| Value | Meaning |
|---|---|
| `fall_protection` | Guardrails, harness and anchor, safety net, covers for openings and skylights. |
| `ladder_scaffold_setup` | Properly secured or braced ladder, complete and inspected scaffold, stable work platform. |
| `traffic_vehicle_control` | Spotter, traffic plan, backup alarm, exclusion zone from moving vehicles and plant. |
| `energy_isolation_electrical` | De-energising or lockout, testing for live parts, GFCI, line clearance distance. |
| `excavation_protection` | Trench box, shoring, sloping, keeping spoil and equipment back from the edge. |
| `guarding_proper_tool` | Machine guards, correctly rated blade or accessory, proper tool for the job. |
| `lifting_rigging_control` | Lift plan, correct rigging, exclusion zone under loads, load control. |
| `atmosphere_hot_work_control` | Gas testing, ventilation, hot-work permit, confined-space entry controls. |
| `heat_medical_prevention` | Water, rest, shade, acclimatisation, monitoring of workers. |
| `training_planning_supervision` | Hazard analysis, training, supervision, safe work method, structural assessment before work. |
| `not_determinable` | The narrative does not say or imply what control was missing. |

## Second labeller (agreement check)

A second person labels a random subset of 50 of the 150 records using this same guide, independently, without seeing the first labeller's answers. Agreement is reported per field as raw percentage and as Cohen's kappa, followed by a short review of the disagreements.

## Known weak points

- Missing control is the most subjective field, because narratives are short and rarely say what went wrong in procedure.
- Narratives with several employees or several events are labelled by the event that caused the first or most severe injury.
- Some narratives are only one sentence. For these the activity and equipment often fall back to general_other and none_unspecified.
