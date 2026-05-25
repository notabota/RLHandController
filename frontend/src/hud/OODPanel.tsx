import { useDemoStore } from "@/state/store";
import { motion } from "framer-motion";

export function OODPanel() {
  const latest = useDemoStore((s) => s.latest);
  if (!latest) return null;
  const score = latest.ood_score;
  const pct = Math.min(1, score) * 100;
  const danger = score > 0.6;

  return (
    <div className={`panel ood-panel ${danger ? "danger" : ""}`}>
      <div className="panel-title">
        OOD SCORE <span className="mono dim">ensemble σ = {latest.ood_breakdown.ensemble_std.toFixed(3)}</span>
      </div>

      <div className="ood-meter">
        <motion.div
          className="ood-fill"
          animate={{ width: `${pct}%`, backgroundColor: danger ? "#ff4d5a" : "#36d399" }}
          transition={{ type: "spring", stiffness: 150, damping: 22 }}
        />
        <span className="ood-value mono">{score.toFixed(3)}</span>
      </div>

      <div className="member-vals">
        {latest.ood_breakdown.member_values.map((v, i) => (
          <div key={i} className="member-bar">
            <div className="member-fill" style={{ height: `${Math.min(100, Math.abs(v) * 20)}%` }} />
            <span className="mono">{v.toFixed(2)}</span>
          </div>
        ))}
      </div>

      {latest.safe_stop && (
        <motion.div
          className="safe-stop-banner"
          initial={{ opacity: 0, y: -8 }}
          animate={{ opacity: 1, y: 0 }}
        >
          ⛔ SAFE STOP — REQUESTING HUMAN INPUT
        </motion.div>
      )}
    </div>
  );
}
