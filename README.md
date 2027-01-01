# Embodied AI Playground

Type an instruction, watch a language model turn it into a plan, and see a simulated
Franka Panda arm carry it out with real contact physics.

![Dashboard while the robot executes a plan](docs/dashboard.png)

A small engineering demo of how task planning with an LLM, classical robot control and
a separate inference service fit together. It runs entirely on a laptop: no API key, no
NVIDIA GPU.

## What is and is not learned

| Part | How it works here |
|---|---|
| World | **Simulation** (PyBullet). No real robot is involved. |
| Task planning | **A pretrained LLM**, prompted to choose from nine tools. Nothing was trained or fine-tuned. |
| Motion | **Conventional control**: inverse kinematics, planned trajectories, scripted grasps. |
| Perception | **None**. Cube positions are simulator ground truth, not computer vision. |

This is not a vision-language-action (VLA) model. A VLA such as OpenVLA or π0 maps camera
images and text directly to robot motion with one trained network. Here the LLM only
decides *what* to do, and hand-written code decides *how*.

## Quick start (macOS, Apple Silicon)

You need Python 3.11+, Node 20+ and the Xcode command line tools (`xcode-select --install`).

```bash
brew install ollama          # optional: local LLM
ollama serve &               # skip if Ollama is already running
ollama pull qwen3:4b         # 2.5 GB

./start.sh                   # then open http://localhost:8000
```

The first run installs dependencies and compiles PyBullet, which has no Apple Silicon
wheel (about 45 s on an M5). Without Ollama the app still works: a rule-based fallback
planner handles the documented commands, and the dashboard always shows which planner
wrote the plan.

To change settings, copy `.env.example` to `.env`. Any OpenAI-compatible endpoint works
with `LLM_PROVIDER=openai`.

| Command | Purpose |
|---|---|
| `make start` | Run everything |
| `make test` | Unit tests and headless physics tests (about 10 s) |
| `make eval` | Check the configured LLM on 24 instructions |
| `make dev-ui` | Hot-reloading UI on port 5173, with `make start` running |

### Commands to try

- Move the red cube to the left
- Place the green cube next to the blue cube
- Swap the red and blue cubes
- Arrange the cubes in a row, or by color
- Stack the red cube on the blue cube
- Move the red cube to the left, then stack the green cube on it
- Return all cubes to their original positions
- Move the purple cube to the left (refused: there is no purple cube)

Left, right, front and back are from the viewer's side; "front" is towards the camera.

## Architecture

```mermaid
flowchart LR
    UI["Dashboard<br/>React, Three.js"]
    subgraph robot["Robot controller, port 8000"]
        ORCH["Orchestrator<br/>plan, execute, verify, replan"]
        CTRL["Skills, IK, trajectories"]
        SIM["PyBullet, 240 Hz"]
        ORCH --> CTRL --> SIM
    end
    subgraph inference["Inference service, port 8001"]
        CACHE["Plan cache"] --> LLM["LLM planner"] --> FB["Fallback planner"]
    end
    OLLAMA["Ollama or<br/>OpenAI-compatible API"]
    UI -- "commands (HTTP)" --> ORCH
    SIM -- "poses, state (WebSocket)" --> UI
    ORCH -- "command + scene (HTTP)" --> CACHE
    FB -- "validated plan" --> ORCH
    LLM <--> OLLAMA
```

```
backend/common/      shared schemas, plan validation, table geometry
backend/inference/   prompt, LLM clients, fallback planner, cache, API
backend/robot/       simulation, arm controller, skills, orchestrator, API
frontend/src/        dashboard
tests/  scripts/     tests and LLM check
```

**Stack:** Python, PyBullet, FastAPI, Pydantic, Ollama, React, TypeScript, Vite, Three.js.

The browser draws PyBullet's own Panda meshes at the link poses streamed from the
simulator, so what you see is the physics state. The "PyBullet camera" button shows the
simulator's own rendered camera for comparison.

## How it works

### 1. The LLM calls tools

The model receives the instruction and a text description of the scene, and answers with
JSON:

```json
{
  "feasible": true,
  "reason": "",
  "goal": "Place the red cube next to the blue cube",
  "actions": [
    {"tool": "pick", "object_id": "red_cube"},
    {"tool": "place_relative", "object_id": "red_cube", "reference_id": "blue_cube", "relation": "next_to"}
  ]
}
```

- **Bounded tools.** `pick`, `place`, `place_region`, `place_relative`, `swap`,
  `arrange_row`, `return_home`, `move_to`, `reset_environment`. No generated code is run.
  Reading the scene and verifying the result always happen, so they are not left to the
  model.
- **Constrained decoding.** A JSON schema built from the current scene restricts what the
  model can output, so it cannot return malformed actions or invent object names.
- **Validation.** Pydantic checks types, and a symbolic walk-through checks logic, such as
  not placing a cube that was never picked. An invalid plan goes back to the model once
  with the error. After that, the fallback planner takes over. The controller validates
  again before moving.

### 2. The controller moves the arm

- **Grounding.** Each action becomes coordinates just before it runs, using current cube
  positions. A swap, for example, becomes three moves through a free parking spot.
- **Inverse kinematics (IK).** IK finds the seven joint angles that put the fingertips at
  a given position and orientation. It is solved at every 240 Hz step along a straight
  path, starting from the previous solution so the arm never jumps.
- **Trajectories.** Speed follows a minimum-jerk profile, giving smooth starts and stops.
- **Grasping.** Cubes are held **by friction alone**: no grasp constraint, no teleporting.
  A test sets friction to zero and checks that the grasp fails. The only artificial
  constraint couples the two fingers, as the real gripper's mechanism does. The wrist
  turns to whichever angle leaves more room around neighbouring cubes.

"Reset environment" is a simulator reset and does move cubes instantly. "Return all cubes
to their original positions" makes the robot carry them.

### 3. The result is verified

Each plan produces checks, such as "red cube is left of blue cube", tested against actual
coordinates at the end. If an action or check fails, the planner gets the error and the
new scene for **one** replanning attempt.

Verification confirms that the *plan* was achieved. If the LLM misreads an instruction,
a wrong plan can still be carried out successfully.

### 4. Inference is a separate service

The controller and the inference service are independent processes that share only a
schema. To run inference on another machine:

```bash
# on the inference machine
uvicorn backend.inference.app:app --host 0.0.0.0 --port 8001
# on the robot machine, in .env
INFERENCE_URL=http://<inference-host>:8001
```

Requests carry an ID and a timeout, and health is polled every two seconds. There is no
authentication, so use a trusted network. The dashboard can add artificial network delay,
which is always reported separately from measured latency.

### 5. Plans are cached

Plans say "put red left of blue" rather than giving coordinates, so most stay valid after
cubes move. The cache key is the normalised wording, the cubes present, what is stacked on
what, what the gripper holds, and the model.

Some plans do depend on positions: those with raw coordinates, or from instructions like
"move the leftmost cube". These entries are discarded once any cube has moved more than
2 cm. Cached plans are validated again before use, and a plan that fails is evicted.

## Measured results

Measured on an Apple M5 with 16 GB of memory, `qwen3:4b` in Ollama, everything on one
machine. These are small samples that show scale; they are not a benchmark.

| Measurement | Result |
|---|---|
| Model inference per plan (24 instructions) | median 2.2 s, max 3.7 s |
| Cache hit, HTTP round trip (30 requests) | median 0.4 ms |
| Planning seen by the controller, same command | 2.1 s with the LLM, 7 ms cached |
| Moving one cube, including return to rest | 5 to 6 s |
| Swap, row, return all (one run each) | 14.9 s, 19.0 s, 22.8 s |
| Random headless pick-and-place, including stacks | 65 of 65 succeeded |

Model choice, by correct plans on the instructions in `scripts/eval_llm.py`:

| Model | Correct | Median latency |
|---|---|---|
| `qwen2.5:3b` | 19 of 24 | 1.4 s |
| `qwen3:4b` | 23 of 24, then 24 of 24 after adding one refusal example to the prompt | 2.2 s |

The prompt was adjusted using these same instructions, so expect lower accuracy on
unfamiliar wording.

## Recording a demo

1. Run `./start.sh`, open the dashboard full screen and click **Reset environment**.
2. Press Cmd+Shift+5 and record the window.
3. A sequence of about 50 seconds: *Stack the red cube on the blue cube*, then *Swap the
   green and yellow cubes*, then *Move the purple cube to the left* to show a refusal.
   Click **Reset environment** and repeat the first command to show a cache hit.

## Limitations

- Perfect object positions make grasping much easier than on a real robot. Placement here
  is accurate to well under a millimetre, which says nothing about real hardware.
- Only four identical cubes on a flat table, always grasped from above.
- Paths avoid collisions by lifting to a safe height. There is no general motion planner.
- The scene is not watched during a motion. Failures are noticed after a grasp, a
  placement or at the end.
- Small models can misread unusual instructions.

## Possible extensions

- Estimate cube poses from the rendered camera instead of reading ground truth
- Compare this pipeline with a pretrained VLA policy in the same scene
- Benchmark quantisation, batching or speculative decoding in the inference service
- Collision-aware motion planning and more varied objects
- ROS 2 bridge to a real arm

## Credits

The Panda model comes from `pybullet_data` (Apache 2.0, Franka Emika) and is loaded from
the installed package rather than copied here.
