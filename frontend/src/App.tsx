import { useEffect, useState, type FormEvent } from "react";
import { LogPanel, MetricsPanel, PlanPanel, RobotPanel, SystemPanel } from "./panels";
import { api, useRobot } from "./useRobot";
import { Viewport } from "./Viewport";

const EXAMPLES = [
  "Move the red cube to the left",
  "Place the green cube next to the blue cube",
  "Swap the red and blue cubes",
  "Arrange the cubes in a row",
  "Stack the red cube on the blue cube",
  "Return all cubes to their original positions",
];
const STATUS = { idle: "Ready", planning: "Planning", executing: "Executing", verifying: "Verifying" };

export default function App() {
  const { latest, frame, state, connected } = useRobot();
  const [text, setText] = useState("");
  const [planner, setPlanner] = useState<"auto" | "fallback">("auto");
  const [error, setError] = useState("");
  const [viewKey, setViewKey] = useState(0);
  const [showCamera, setShowCamera] = useState(false);

  const status = state?.status ?? "idle";
  const busy = status !== "idle";
  const call = (p: Promise<void>) => { setError(""); p.catch((e: Error) => setError(e.message)); };
  const send = (command: string) => {
    if (!command.trim() || busy || !connected) return;
    setText(command);
    call(api("POST", "command", { command, planner }));
  };

  return (
    <div className="app">
      <header className="top">
        <h1>Embodied AI Playground</h1>
        <p>Natural language to robot motion, in simulation</p>
        <span className={`status ${connected ? status : "offline"}`}>
          <i />{connected ? STATUS[status] : "Controller offline"}
        </span>
      </header>
      <main>
        <div className="left">
          <div className="viewport">
            <Viewport latest={latest} viewKey={viewKey} />
            <div className="tools">
              <button onClick={() => setShowCamera((v) => !v)} aria-pressed={showCamera}>PyBullet camera</button>
              <button onClick={() => setViewKey((k) => k + 1)}>Reset view</button>
              <button onClick={() => call(api("POST", "reset"))}>Reset environment</button>
            </div>
            {showCamera && <CameraInset />}
          </div>
          <form className="command" onSubmit={(e: FormEvent) => { e.preventDefault(); send(text); }}>
            <input value={text} onChange={(e) => setText(e.target.value)} maxLength={500}
              placeholder="Tell the robot what to do" aria-label="Instruction" autoFocus />
            <select value={planner} onChange={(e) => setPlanner(e.target.value as "auto")} aria-label="Planner">
              <option value="auto">LLM planner</option>
              <option value="fallback">Fallback planner</option>
            </select>
            {busy
              ? <button type="button" className="stop" onClick={() => call(api("POST", "stop"))}>Stop</button>
              : <button className="run" disabled={!text.trim() || !connected}>Run</button>}
          </form>
          {error && <div className="error" role="alert">{error}</div>}
          <div className="examples">
            {EXAMPLES.map((e) => <button key={e} disabled={busy || !connected} onClick={() => send(e)}>{e}</button>)}
          </div>
          <LogPanel log={state?.log ?? []} />
        </div>
        <aside>
          <PlanPanel run={state?.run ?? null} />
          <SystemPanel state={state} connected={connected} />
          {state && <MetricsPanel state={state} />}
          <RobotPanel frame={frame} />
        </aside>
      </main>
    </div>
  );
}

/** The simulator's own rendered camera, about 4 frames a second. */
function CameraInset() {
  const [src, setSrc] = useState("");
  useEffect(() => {
    let alive = true;
    let url = "";
    (async () => {
      while (alive) {
        try {
          const blob = await (await fetch("/api/camera.jpg")).blob();
          if (!alive) break;
          URL.revokeObjectURL(url);
          url = URL.createObjectURL(blob);
          setSrc(url);
        } catch { /* controller restarting: try again */ }
        await new Promise((r) => setTimeout(r, 240));
      }
    })();
    return () => { alive = false; URL.revokeObjectURL(url); };
  }, []);
  return <figure className="inset">{src && <img src={src} alt="PyBullet camera view" />}<figcaption>PyBullet camera</figcaption></figure>;
}
