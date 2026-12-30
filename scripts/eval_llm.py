"""Check a real model against the supported commands (no fallback, no cache).

    python scripts/eval_llm.py [model ...]
"""
import asyncio
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from backend.common.schemas import PlanMetrics, PlanRequest  # noqa: E402
from backend.common.validation import PlanError  # noqa: E402
from backend.inference.config import Settings  # noqa: E402
from backend.inference.llm import LLMError  # noqa: E402
from backend.inference.planner import Infeasible, Planner  # noqa: E402
from conftest import make_scene  # noqa: E402

R, B, G, Y = "red_cube", "blue_cube", "green_cube", "yellow_cube"


def region(o, r): return [("pick", o), ("place_region", o, r)]
def rel(o, ref, *rs): return [[("pick", o), ("place_relative", o, ref, r)] for r in rs]


# (command, accepted plans). None = must be refused; "row" / "home" = any order of all cubes.
CASES = [
    ("Move the red cube to the left.", [region(R, "left")]),
    ("Place the green cube next to the blue cube.", rel(G, B, "next_to", "left", "right", "front", "back")),
    ("Move the yellow cube to the front.", [region(Y, "front")]),
    ("Swap the red and blue cubes.", [[("swap", R, B)], [("swap", B, R)]]),
    ("Arrange the cubes in a row.", "row"),
    ("Return all cubes to their original positions.", "home"),
    ("Stack the red cube on the blue cube.", rel(R, B, "on_top")),
    ("Arrange the cubes by color.", "row"),
    ("Pick up the red cube and place it next to the blue cube.", rel(R, B, "next_to", "left", "right", "front", "back")),
    ("Could you shift the blue one over to the right side?", [region(B, "right")]),
    ("Put yellow to the left of green", rel(Y, G, "left")),
    ("I want the green block sitting on top of the yellow block", rel(G, Y, "on_top")),
    ("Place the red cube behind the yellow cube", rel(R, Y, "back")),
    ("Move the red cube to the left, then stack the green cube on it",
     [region(R, "left") + rel(G, R, "on_top")[0]]),
    ("Line them up from left to right: blue, green, yellow, red", [[("arrange_row", (B, G, Y, R))]]),
    ("Exchange the positions of green and yellow", [[("swap", G, Y)], [("swap", Y, G)]]),
    ("Bring the blue cube to the middle of the table", [region(B, "center")]),
    ("Move the gripper to x 0.5, y 0.1, z 0.3", [[("move_to", 0.5, 0.1, 0.3)]]),
    ("Place the red cube at x=0.60 y=0.15", [[("pick", R), ("place", R, 0.6, 0.15)]]),
    ("Slide the green cube to the back of the table", [region(G, "back")]),
    ("Move the leftmost cube to the right side", [region(R, "right")]),
    ("Move the purple cube to the left", None),
    ("Make me a sandwich", None),
    ("Pick up the banana", None),
]


def shape(plan):
    out = []
    for a in plan.actions:
        out.append(tuple(tuple(v) if isinstance(v, list) else v for v in a.model_dump().values()))
    return out


def correct(plan, want) -> bool:
    got = shape(plan)
    if want in ("row", "home"):
        tool = {"row": "arrange_row", "home": "return_home"}[want]
        return len(got) == 1 and got[0][0] == tool and set(got[0][1]) == {R, B, G, Y}
    return want is not None and got in want


async def evaluate(model: str) -> None:
    planner = Planner(Settings(model=model))
    scene, times, good = make_scene(), [], 0
    await planner.llm.generate([{"role": "user", "content": "{}"}], {"type": "object"})  # load
    for command, want in CASES:
        metrics, shown = PlanMetrics(), ""
        try:
            plan = await planner._ask_llm(
                PlanRequest(request_id="eval", command=command, scene=scene), metrics)
            ok, shown = correct(plan, want), str(shape(plan))
        except Infeasible as e:
            ok, shown = want is None, f"refused: {e}"
        except (PlanError, LLMError) as e:
            ok, shown = False, f"error: {e}"
        good += ok
        times.append(metrics.model_inference_ms or 0)
        if not ok or "-v" in sys.argv:
            print(f"  {'ok  ' if ok else 'FAIL'} {command}\n       {shown}")
    print(f"{model}: {good}/{len(CASES)} correct, model latency median "
          f"{statistics.median(times):.0f} ms, max {max(times):.0f} ms")


for name in [a for a in sys.argv[1:] if a != "-v"] or [Settings().model]:
    asyncio.run(evaluate(name))
