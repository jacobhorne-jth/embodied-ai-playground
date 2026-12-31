/** Position (x, y, z) followed by a quaternion (x, y, z, w), robot frame, metres. */
export type Pose = [number, number, number, number, number, number, number];

export interface Frame {
  links: Record<string, Pose>;
  cubes: Record<string, Pose>;
  joints: number[];
  tcp: [number, number, number];
  gripper: number;
  held: string | null;
  rtf: number;
}

export interface ActionView {
  tool: string;
  status: "pending" | "running" | "done" | "failed" | "stopped";
  object_id?: string;
  other_id?: string;
  reference_id?: string;
  object_ids?: string[];
  region?: string;
  relation?: string;
  x?: number;
  y?: number;
  z?: number;
}

export interface Metrics {
  model_inference_ms?: number | null;
  service_total_ms?: number;
  request_ms?: number;
  simulated_delay_ms?: number;
  planning_ms?: number;
  output_tokens?: number | null;
  tokens_per_second?: number | null;
  execution_ms?: number | null;
  ik_ms?: number | null;
}

export interface Source {
  planner: "llm" | "fallback";
  cache: "hit" | "miss" | "stale" | "bypass";
  model: string | null;
  fallback_reason: string | null;
}

export type RunStatus = "planning" | "executing" | "verifying" | "succeeded" | "failed" | "stopped";

export interface Run {
  id: string;
  command: string;
  status: RunStatus;
  attempt: number;
  goal: string;
  actions: ActionView[];
  checks: { label: string; ok: boolean }[];
  message: string;
  substep?: string | null;
  source: Source | null;
  metrics: Metrics;
}

export interface Health {
  provider: string;
  model: string | null;
  llm_ready: boolean;
  detail: string;
  cache: { hits: number; misses: number; stale: number; size: number };
}

export interface HistoryItem extends Metrics {
  id: string;
  command: string;
  status: RunStatus;
  source: Source | null;
}

export interface RobotState {
  status: "idle" | "planning" | "executing" | "verifying";
  run: Run | null;
  log: { id: number; time: string; level: string; text: string }[];
  history: HistoryItem[];
  delay_ms: number;
  inference_url: string;
  health: Health | null;
}
