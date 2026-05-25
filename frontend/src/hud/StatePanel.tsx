import { useDemoStore } from "@/state/store";

const fmt = (n: number, d = 3) => (n >= 0 ? " " : "") + n.toFixed(d);

export function StatePanel() {
  const latest = useDemoStore((s) => s.latest);
  if (!latest) return null;
  return (
    <div className="panel state-panel">
      <div className="panel-title">STATE s</div>
      <div className="kv mono">
        <span>q</span>
        <span>[{latest.joint_q.map((v) => fmt(v, 2)).join(",")}]</span>
        <span>q̇</span>
        <span>[{latest.joint_qd.map((v) => fmt(v, 2)).join(",")}]</span>
        <span>ee</span>
        <span>[{latest.ee_xyz.map((v) => fmt(v, 2)).join(",")}]</span>
        <span>tgt</span>
        <span>[{latest.target_xyz.map((v) => fmt(v, 2)).join(",")}]</span>
        <span>V(s)</span>
        <span>{fmt(latest.V)}</span>
      </div>
    </div>
  );
}
