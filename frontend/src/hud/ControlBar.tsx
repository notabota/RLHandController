import { useState } from "react";
import { useDemoStore } from "@/state/store";

const CHECKPOINTS = ["0", "20", "40", "70", "100"];

const OOD_PRESETS: Record<string, object> = {
  "In-dist red cube": { shape: "box", color_rgb: [0.85, 0.15, 0.15], size: 0.03, alpha: 1.0 },
  "Color shift (green)": { shape: "box", color_rgb: [0.15, 0.85, 0.25], size: 0.03, alpha: 1.0 },
  "Shape shift (sphere)": { shape: "sphere", color_rgb: [0.85, 0.15, 0.15], size: 0.03, alpha: 1.0 },
  "Shape shift (cyl)": { shape: "cylinder", color_rgb: [0.85, 0.15, 0.15], size: 0.03, alpha: 1.0 },
  "Transparent": { shape: "box", color_rgb: [0.85, 0.85, 0.85], size: 0.03, alpha: 0.3 },
  "Tiny (size OOD)": { shape: "box", color_rgb: [0.85, 0.15, 0.15], size: 0.008, alpha: 1.0 },
  "Huge (size OOD)": { shape: "box", color_rgb: [0.85, 0.15, 0.15], size: 0.07, alpha: 1.0 },
};

export function ControlBar() {
  const send = useDemoStore((s) => s.send);
  const connected = useDemoStore((s) => s.connected);
  const policyMode = useDemoStore((s) => s.latest?.policy_mode ?? "trained");
  const policyId = useDemoStore((s) => s.latest?.policy_id ?? "none");
  const timescale = useDemoStore((s) => s.latest?.timescale ?? 1.0);
  const [scrubVal, setScrubVal] = useState(100);

  const scrubCheckpoint = (pct: number) => {
    setScrubVal(pct);
    const idx = Math.min(CHECKPOINTS.length - 1, Math.floor((pct / 100) * (CHECKPOINTS.length - 1)));
    send({ type: "load_checkpoint", name: CHECKPOINTS[idx] });
  };

  return (
    <div className="control-bar">
      <div className="ctrl-group">
        <span className={`status ${connected ? "ok" : "bad"}`}>
          {connected ? "● LIVE" : "○ DISCONNECTED"}
        </span>
        <span className="mono dim">{policyId}</span>
      </div>

      <div className="ctrl-group">
        <label className="mono">policy</label>
        <button
          className={policyMode === "untrained" ? "active" : ""}
          onClick={() => send({ type: "set_policy_mode", mode: "untrained" })}
        >
          untrained
        </button>
        <button
          className={policyMode === "trained" ? "active" : ""}
          onClick={() => send({ type: "set_policy_mode", mode: "trained" })}
        >
          trained
        </button>
        <button
          className={policyMode === "random" ? "active" : ""}
          onClick={() => send({ type: "set_policy_mode", mode: "random" })}
        >
          random
        </button>
      </div>

      <div className="ctrl-group scrub-group">
        <label className="mono">training scrubber</label>
        <input
          type="range"
          min={0}
          max={100}
          value={scrubVal}
          onChange={(e) => scrubCheckpoint(Number(e.target.value))}
        />
        <span className="mono dim">{scrubVal}%</span>
      </div>

      <div className="ctrl-group">
        <label className="mono">object</label>
        <select
          onChange={(e) => {
            const preset = OOD_PRESETS[e.target.value];
            if (preset) send({ type: "set_descriptor", ...preset });
          }}
        >
          {Object.keys(OOD_PRESETS).map((k) => (
            <option key={k}>{k}</option>
          ))}
        </select>
      </div>

      <div className="ctrl-group">
        <button onClick={() => send({ type: "reset" })}>↻ reset</button>
        <button
          className={timescale < 0.999 ? "active" : ""}
          onClick={() => send({ type: "set_timescale", value: 0.25 })}
        >
          slow-mo
        </button>
        <button
          className={timescale >= 0.999 ? "active" : ""}
          onClick={() => send({ type: "set_timescale", value: 1.0 })}
        >
          normal
        </button>
      </div>
    </div>
  );
}
