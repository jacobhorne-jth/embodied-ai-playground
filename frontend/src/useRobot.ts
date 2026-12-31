import { useEffect, useRef, useState } from "react";
import type { Frame, RobotState } from "./types";

/** Live connection to the robot controller.
 *
 * Poses arrive ~48 times a second. They go into a ref that the 3D view reads on each
 * animation frame; React only re-renders a few times a second for the numbers. */
export function useRobot() {
  const latest = useRef<Frame | null>(null);
  const [frame, setFrame] = useState<Frame | null>(null);
  const [state, setState] = useState<RobotState | null>(null);
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    let socket: WebSocket;
    let retry: number;
    let closed = false;
    const connect = () => {
      const scheme = location.protocol === "https:" ? "wss" : "ws";
      socket = new WebSocket(`${scheme}://${location.host}/ws`);
      socket.onopen = () => setConnected(true);
      socket.onmessage = (e) => {
        const msg = JSON.parse(e.data);
        if (msg.type === "frame") latest.current = msg;
        else setState(msg);
      };
      socket.onclose = () => {
        setConnected(false);
        if (!closed) retry = window.setTimeout(connect, 1000);
      };
    };
    connect();
    const timer = window.setInterval(() => setFrame(latest.current), 125);
    return () => {
      closed = true;
      clearTimeout(retry);
      clearInterval(timer);
      socket.close();
    };
  }, []);

  return { latest, frame, state, connected };
}

export async function api(method: string, path: string, body?: unknown): Promise<void> {
  const r = await fetch(`/api/${path}`, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  }).catch(() => {
    throw new Error("The robot controller is not reachable");
  });
  if (!r.ok) {
    const detail = (await r.json().catch(() => null))?.detail;
    throw new Error(typeof detail === "string" ? detail : `Request failed (${r.status})`);
  }
}
