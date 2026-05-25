import { useDemoStore } from "@/state/store";

export function BellmanPanel() {
  const latest = useDemoStore((s) => s.latest);
  if (!latest) return null;
  const r = latest.reward;
  const v = latest.V;
  const gamma = 0.98;
  const target = r + gamma * v;
  return (
    <div className="panel bellman-panel">
      <div className="panel-title">BELLMAN UPDATE</div>
      <div className="bellman-eq mono">
        V(s) ← r + γ·V(s')
      </div>
      <div className="bellman-eq mono small">
        <span className="hl-r">{r.toFixed(2)}</span>
        {" + "}
        <span className="dim">{gamma}</span>
        {" · "}
        <span className="hl-v">{v.toFixed(2)}</span>
        {" = "}
        <span className="hl-target">{target.toFixed(2)}</span>
      </div>
    </div>
  );
}
