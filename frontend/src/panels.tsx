import { useEffect, useRef, type ReactNode } from "react";
import { CUBE_HEX } from "./colors";
import { api } from "./useRobot";
import type { ActionView, Frame, HistoryItem, Metrics, RobotState, Run } from "./types";

export const ms = (v?: number | null) =>
  v == null ? "–" : v >= 1000 ? `${(v / 1000).toFixed(2)} s` : v >= 10 ? `${v.toFixed(0)} ms` : `${v.toFixed(1)} ms`;

export function Panel({ title, aside, children }: { title: string; aside?: ReactNode; children: ReactNode }) {
  return (
    <section className="panel">
      <header><h2>{title}</h2>{aside}</header>
      {children}
    </section>
  );
}

export function Cube({ id }: { id: string }) {
  return (
    <span className="cube">
      <i style={{ background: CUBE_HEX[id] ?? "#888" }} />{id.replace("_cube", "")}
    </span>
  );
}

const RELATION: Record<string, string> = {
  left: "left of", right: "right of", front: "in front of", back: "behind",
  next_to: "next to", on_top: "on top of",
};

function ActionText({ a }: { a: ActionView }) {
  const cube = a.object_id && <Cube id={a.object_id} />;
  const list = a.object_ids?.map((id) => <Cube key={id} id={id} />);
  switch (a.tool) {
    case "pick": return <>Pick {cube}</>;
    case "place": return <>Place {cube} at ({a.x?.toFixed(2)}, {a.y?.toFixed(2)})</>;
    case "place_region": return <>Place {cube} in the {a.region} area</>;
    case "place_relative": return <>Place {cube} {RELATION[a.relation!]} <Cube id={a.reference_id!} /></>;
    case "swap": return <>Swap {cube} with <Cube id={a.other_id!} /></>;
    case "arrange_row": return <>Row {list}</>;
    case "return_home": return <>Return home {list}</>;
    case "move_to": return <>Move gripper to ({a.x}, {a.y}, {a.z})</>;
    default: return <>Reset the environment</>;
  }
}

const MARK = { pending: "", running: "", done: "✓", failed: "✕", stopped: "■" };

export function SourceBadge({ run }: { run: Run }) {
  const s = run.source;
  if (!s) return null;
  return (
    <span className="badges">
      <span className={`badge ${s.planner}`} title={s.fallback_reason ?? undefined}>
        {s.planner === "llm" ? `LLM · ${s.model}` : "Fallback planner"}
      </span>
      {s.cache === "hit" && <span className="badge">Cached</span>}
      {run.attempt > 1 && <span className="badge warn">Replanned</span>}
    </span>
  );
}

export function PlanPanel({ run }: { run: Run | null }) {
  return (
    <Panel title="Action plan" aside={run && <SourceBadge run={run} />}>
      {!run && <p className="empty">Type an instruction or choose an example. The plan appears here.</p>}
      {run && (
        <>
          <p className="goal">{run.goal || run.command}</p>
          {run.status === "planning" && <div className="planning"><span className="spinner" />Waiting for a plan…</div>}
          <ol className="actions">
            {run.actions.map((a, i) => (
              <li key={i} className={a.status}>
                <span className="step">{MARK[a.status] || i + 1}</span>
                <div>
                  <div className="action-text"><ActionText a={a} /></div>
                  {a.status === "running" && run.substep && <small>{run.substep}</small>}
                </div>
                <code>{a.tool}</code>
              </li>
            ))}
          </ol>
          {run.checks.length > 0 && (
            <ul className="checks">
              {run.checks.map((c, i) => (
                <li key={i} className={c.ok ? "ok" : "bad"}><b>{c.ok ? "✓" : "✕"}</b>{c.label}</li>
              ))}
            </ul>
          )}
          {["succeeded", "failed", "stopped"].includes(run.status) && (
            <div className={`result ${run.status}`}>
              <b>{{ succeeded: "Succeeded", failed: "Failed", stopped: "Stopped" }[run.status as "failed"]}</b>
              {run.message}
            </div>
          )}
        </>
      )}
    </Panel>
  );
}

export function RobotPanel({ frame }: { frame: Frame | null }) {
  if (!frame) return null;
  return (
    <Panel title="Robot and scene" aside={<span className="hint">Simulator ground truth, metres</span>}>
      <div className="stats three">
        <Stat label="Gripper" value={`${(frame.gripper * 1000).toFixed(0)} mm`} />
        <Stat label="Holding" value={frame.held ? <Cube id={frame.held} /> : "Nothing"} />
        <Stat label="Real-time factor" value={`${frame.rtf.toFixed(2)}×`} />
      </div>
      <table className="scene">
        <thead><tr><th>Object</th><th>x</th><th>y</th><th>z</th></tr></thead>
        <tbody>
          <tr><td>Fingertips</td>{frame.tcp.map((v, i) => <td key={i}>{v.toFixed(3)}</td>)}</tr>
          {Object.entries(frame.cubes).map(([id, p]) => (
            <tr key={id}><td><Cube id={id} /></td>{p.slice(0, 3).map((v, i) => <td key={i}>{v.toFixed(3)}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </Panel>
  );
}

function Stat({ label, value }: { label: string; value: ReactNode }) {
  return <div className="stat"><span>{label}</span><strong>{value}</strong></div>;
}

/** Where the planning time went. The four parts sum to the last measured request. */
function breakdown(m: Metrics) {
  const model = m.model_inference_ms ?? 0;
  const service = Math.max((m.service_total_ms ?? 0) - model, 0);
  const http = Math.max((m.request_ms ?? 0) - (m.service_total_ms ?? 0), 0);
  return [
    { name: "Model inference", value: model, color: "#3987e5" },
    { name: "Service logic", value: service, color: "#199e70" },
    { name: "HTTP overhead", value: http, color: "#c98500" },
    { name: "Simulated delay", value: m.simulated_delay_ms ?? 0, color: "#9085e9" },
  ];
}

export function MetricsPanel({ state }: { state: RobotState }) {
  const m = state.run?.metrics ?? {};
  const parts = breakdown(m);
  const total = parts.reduce((s, p) => s + p.value, 0);
  const cache = state.health?.cache;
  return (
    <Panel title="Performance" aside={
      <button className="link" onClick={() => api("DELETE", "cache").catch(() => {})}>Clear cache</button>}>
      <div className="stats three">
        <Stat label="Planning" value={ms(m.planning_ms)} />
        <Stat label="Execution" value={ms(m.execution_ms)} />
        <Stat label="Cache hit / miss" value={cache ? `${cache.hits} / ${cache.misses + cache.stale}` : "–"} />
        <Stat label="Output tokens" value={m.output_tokens ?? "–"} />
        <Stat label="Token rate" value={m.tokens_per_second ? `${m.tokens_per_second.toFixed(0)} /s` : "–"} />
        <Stat label="IK solve (mean)" value={m.ik_ms ? `${m.ik_ms.toFixed(2)} ms` : "–"} />
      </div>
      {total > 0 && (
        <div className="breakdown">
          <div className="bar">
            {parts.filter((p) => p.value / total > 0.002).map((p) => (
              <i key={p.name} style={{ flexGrow: p.value, background: p.color }} title={`${p.name}: ${ms(p.value)}`} />
            ))}
          </div>
          <ul>
            {parts.map((p) => (
              <li key={p.name}><i style={{ background: p.color }} />{p.name}<b>{ms(p.value || null)}</b></li>
            ))}
          </ul>
        </div>
      )}
      <label className="slider">
        <span>Simulated network delay<b>{state.delay_ms.toFixed(0)} ms</b></span>
        <input type="range" min={0} max={1000} step={50} value={state.delay_ms}
          onChange={(e) => api("POST", "network-delay", { delay_ms: Number(e.target.value) }).catch(() => {})} />
      </label>
      {state.history.length > 0 && <History items={state.history} />}
    </Panel>
  );
}

function History({ items }: { items: HistoryItem[] }) {
  return (
    <table className="history">
      <thead><tr><th>Recent runs</th><th>Planner</th><th>Plan</th><th>Execute</th></tr></thead>
      <tbody>
        {[...items].reverse().slice(0, 5).map((h) => (
          <tr key={h.id}>
            <td title={h.command}><b className={h.status}>{h.status === "succeeded" ? "✓" : "✕"}</b>{h.command}</td>
            <td>{!h.source ? "–" : h.source.cache === "hit" ? "Cache" : h.source.planner === "llm" ? "LLM" : "Fallback"}</td>
            <td>{ms(h.planning_ms)}</td><td>{ms(h.execution_ms)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function SystemPanel({ state, connected }: { state: RobotState | null; connected: boolean }) {
  const h = state?.health;
  const active = state?.status === "planning";
  const llm = !h ? ["off", "Unknown"] : h.llm_ready ? ["on", h.model!] : ["warn", "Fallback only"];
  return (
    <Panel title="System" aside={<span className="hint">{h?.detail ?? "Inference service offline"}</span>}>
      <div className="arch">
        <Node name="Robot controller" detail="PyBullet · IK" status={connected ? "on" : "off"} />
        <Link label="HTTP" active={active} />
        <Node name="Inference service" detail={state?.inference_url.replace(/^https?:\/\//, "") ?? ""} status={h ? "on" : "off"} />
        <Link label="" active={active} />
        <Node name="LLM" detail={llm[1]} status={llm[0]} />
      </div>
    </Panel>
  );
}

const Node = ({ name, detail, status }: { name: string; detail: string; status: string }) => (
  <div className="node"><strong><i className={`dot ${status}`} />{name}</strong><span>{detail}</span></div>
);
const Link = ({ label, active }: { label: string; active: boolean }) => (
  <div className={`wire ${active ? "active" : ""}`}><span>{label}</span></div>
);

export function LogPanel({ log }: { log: RobotState["log"] }) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => { box.current?.scrollTo({ top: box.current.scrollHeight }); }, [log]);
  return (
    <div className="log" ref={box} aria-label="Execution log">
      {log.map((l) => (
        <div key={l.id} className={l.level}><time>{l.time}</time>{l.text}</div>
      ))}
    </div>
  );
}
