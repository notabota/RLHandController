import { useDemoStore } from "@/state/store";
import { AnimatePresence, motion } from "framer-motion";

export function GraspBadge() {
  const grip = useDemoStore((s) => s.latest?.grip_closed ?? false);
  const phase = useDemoStore((s) => s.latest?.grasp_phase ?? "reaching");
  return (
    <AnimatePresence>
      {grip && (
        <motion.div
          className="grasp-badge"
          initial={{ opacity: 0, scale: 0.7, y: 10 }}
          animate={{ opacity: 1, scale: 1, y: 0 }}
          exit={{ opacity: 0, scale: 0.7 }}
          transition={{ type: "spring", stiffness: 280, damping: 18 }}
        >
          <span className="grasp-dot" />
          {phase === "lifting" ? "GRASPED — LIFTING" : "OBJECT SECURED"}
        </motion.div>
      )}
    </AnimatePresence>
  );
}
