"""Prompt and output schema for the LLM planner."""
from __future__ import annotations

import json
import re

from ..common import workspace as ws
from ..common.schemas import Scene

SYSTEM = f"""You plan tasks for a robot arm that moves cubes on a table. Turn the user's
instruction into a JSON plan. You choose WHAT to do; the robot controller works out
coordinates and motion.

Directions are from the viewer's side: left, right, front (towards the viewer), back.

Tools:
- pick(object_id): grasp a cube. Needed before place, place_region and place_relative.
- place_region(object_id, region): put the held cube in a table area: left, right, front, back, center.
- place_relative(object_id, reference_id, relation): put the held cube left, right, front, back, next_to or on_top of another cube.
- place(object_id, x, y): put the held cube at exact metres. Only if the user gives numbers.
- swap(object_id, other_id): exchange two cubes. Do not pick first.
- arrange_row(object_ids): line cubes up, listed left to right. Do not pick first.
- return_home(object_ids): carry cubes back to their original positions. Do not pick first.
- move_to(x, y, z): move the gripper itself. Never needed for moving cubes.
- reset_environment(): restart the simulator. Only if the user says "reset".

Rules:
- "to the left" with no reference cube means place_region. "left of the blue cube" means place_relative.
- Moving one cube is always exactly two actions: pick, then one place action.
- To exchange, line up or send home cubes, use the single matching tool, not pick and place.
- Follow every step of the instruction, in order, and do nothing extra.
- Colour order, unless the user gives one: red, yellow, green, blue.
- If the instruction needs an object that is not in the scene, or is not something this
  robot can do, set feasible to false, explain in reason, and leave actions empty.
- Reachable table area: x {ws.X_RANGE[0]} to {ws.X_RANGE[1]} (back to front), y {ws.Y_RANGE[0]} to {ws.Y_RANGE[1]} (left to right)."""

EXAMPLES = [
    ("Move the green cube to the right",
     {"feasible": True, "reason": "", "goal": "Move the green cube to the right side",
      "actions": [{"tool": "pick", "object_id": "green_cube"},
                  {"tool": "place_region", "object_id": "green_cube", "region": "right"}]}),
    ("Put yellow behind red, then switch blue and green",
     {"feasible": True, "reason": "", "goal": "Place yellow behind red, then swap blue and green",
      "actions": [{"tool": "pick", "object_id": "yellow_cube"},
                  {"tool": "place_relative", "object_id": "yellow_cube",
                   "reference_id": "red_cube", "relation": "back"},
                  {"tool": "swap", "object_id": "blue_cube", "other_id": "green_cube"}]}),
    ("Make a line out of all the cubes",
     {"feasible": True, "reason": "", "goal": "Line up all cubes",
      "actions": [{"tool": "arrange_row", "object_ids":
                   ["red_cube", "yellow_cube", "green_cube", "blue_cube"]}]}),
    ("Put everything back where it started",
     {"feasible": True, "reason": "", "goal": "Return every cube to its original position",
      "actions": [{"tool": "return_home", "object_ids":
                   ["red_cube", "blue_cube", "green_cube", "yellow_cube"]}]}),
    ("Hand me the orange cube",
     {"feasible": False, "reason": "There is no orange cube on the table.", "goal": "",
      "actions": []}),
    ("Play some music and clean the kitchen",
     {"feasible": False, "reason": "I can only move the cubes on this table.", "goal": "",
      "actions": []}),
]


def scene_text(scene: Scene) -> str:
    rows = [f"- {o.id}: x={o.position[0]:.2f} y={o.position[1]:.2f}"
            + (f", on top of {o.on_top_of}" if o.on_top_of else "") for o in scene.objects]
    return "Cubes on the table:\n" + "\n".join(rows) + f"\nGripper holds: {scene.held or 'nothing'}"


def build_messages(command: str, scene: Scene, feedback: str | None = None) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM}]
    for text, answer in EXAMPLES:
        messages += [{"role": "user", "content": f"Instruction: {text}"},
                     {"role": "assistant", "content": json.dumps(answer)}]
    user = f"{scene_text(scene)}\n\nInstruction: {command}"
    if feedback:
        user += (f"\n\nA previous attempt failed: {feedback}\nThe scene above is the current "
                 "state. Write a corrected plan that completes the instruction.")
    return messages + [{"role": "user", "content": user}]


def wants_coordinates(command: str) -> bool:
    return bool(re.search(r"\d|\b(gripper|arm|hand|coordinates?)\b", command.lower()))


def output_schema(scene: Scene, command: str) -> dict:
    """JSON schema for constrained decoding.

    The runtime masks any token that would break this schema, so even a small model
    returns well-formed actions and can only name objects that exist. `feasible`
    comes first, giving the model a way to refuse instead of guessing. Tools that take
    raw coordinates are offered only when the instruction calls for them: small models
    otherwise overuse them.
    """
    obj = {"type": "string", "enum": scene.ids}
    num = {"type": "number"}

    def tool(name: str, **props: dict) -> dict:
        props = {"tool": {"type": "string", "enum": [name]}, **props}
        return {"type": "object", "properties": props, "required": list(props),
                "additionalProperties": False}

    region = {"type": "string", "enum": ["left", "right", "front", "back", "center"]}
    relation = {"type": "string",
                "enum": ["left", "right", "front", "back", "next_to", "on_top"]}
    objs = {"type": "array", "items": obj}
    actions = [
        tool("pick", object_id=obj),
        tool("place_region", object_id=obj, region=region),
        tool("place_relative", object_id=obj, reference_id=obj, relation=relation),
        tool("swap", object_id=obj, other_id=obj),
        tool("arrange_row", object_ids=objs),
        tool("return_home", object_ids=objs),
        tool("reset_environment"),
    ]
    if wants_coordinates(command):
        actions += [tool("place", object_id=obj, x=num, y=num),
                    tool("move_to", x=num, y=num, z=num)]
    props = {"feasible": {"type": "boolean"}, "reason": {"type": "string"},
             "goal": {"type": "string"},
             "actions": {"type": "array", "items": {"anyOf": actions}}}
    return {"type": "object", "properties": props, "required": list(props),
            "additionalProperties": False}
