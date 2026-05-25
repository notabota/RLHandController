import { useDemoStore } from "@/state/store";
import { LineChart, Line, XAxis, YAxis, ResponsiveContainer, Tooltip } from "recharts";

export function RewardChart() {
  const history = useDemoStore((s) => s.rewardHistory);
  const cum = useDemoStore((s) => s.latest?.cumulative_reward ?? 0);
  return (
    <div className="panel reward-panel">
      <div className="panel-title">
        REWARD r <span className="mono dim">| cumulative {cum.toFixed(2)}</span>
      </div>
      <div className="chart-wrap">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={history} margin={{ top: 4, right: 8, bottom: 0, left: -10 }}>
            <XAxis dataKey="step" hide />
            <YAxis stroke="#5a6072" fontSize={10} />
            <Tooltip
              contentStyle={{ background: "#0c1018", border: "1px solid #1e2433", fontSize: 11 }}
            />
            <Line type="monotone" dataKey="r" stroke="#36d399" dot={false} strokeWidth={1.4} />
            <Line type="monotone" dataKey="cum" stroke="#7aa2ff" dot={false} strokeWidth={1.4} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
