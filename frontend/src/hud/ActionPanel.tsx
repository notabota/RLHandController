import { useDemoStore } from "@/state/store";

export function ActionPanel() {
  const latest = useDemoStore((s) => s.latest);
  if (!latest) return null;
  return (
    <div className="panel action-panel">
      <div className="panel-title">ACTION a (joint torques)</div>
      <div className="bars">
        {latest.action.map((v, i) => {
          const pct = Math.min(1, Math.abs(v)) * 100;
          const pos = v >= 0;
          return (
            <div key={i} className="bar-row">
              <span className="bar-label mono">j{i + 1}</span>
              <div className="bar-track">
                <div className="bar-mid" />
                <div
                  className={`bar-fill ${pos ? "pos" : "neg"}`}
                  style={{
                    width: `${pct / 2}%`,
                    left: pos ? "50%" : `${50 - pct / 2}%`,
                  }}
                />
              </div>
              <span className="bar-val mono">{v.toFixed(2)}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
