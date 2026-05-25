import { Scene } from "@/scene/Scene";
import { StatePanel } from "@/hud/StatePanel";
import { ActionPanel } from "@/hud/ActionPanel";
import { RewardChart } from "@/hud/RewardChart";
import { OODPanel } from "@/hud/OODPanel";
import { BellmanPanel } from "@/hud/BellmanPanel";
import { ControlBar } from "@/hud/ControlBar";
import { GraspBadge } from "@/hud/GraspBadge";
import { useWebsocket } from "@/net/useWebsocket";
import "@/styles.css";

export function App() {
  useWebsocket();
  return (
    <div className="app-shell">
      <div className="scene-layer">
        <Scene />
      </div>

      <div className="hud-overlay top-left">
        <StatePanel />
        <BellmanPanel />
      </div>

      <div className="hud-overlay top-right">
        <ActionPanel />
        <OODPanel />
      </div>

      <div className="hud-overlay bottom-left">
        <RewardChart />
      </div>

      <div className="hud-overlay grasp-center">
        <GraspBadge />
      </div>

      <div className="hud-overlay bottom-bar">
        <ControlBar />
      </div>
    </div>
  );
}
