import { create } from "zustand";

export interface TickPayload {
  step: number;
  joint_q: number[];
  joint_qd: number[];
  ee_xyz: [number, number, number];
  target_xyz: [number, number, number];
  action: number[];
  reward: number;
  cumulative_reward: number;
  V: number;
  ood_score: number;
  ood_breakdown: { ensemble_std: number; member_values: number[] };
  safe_stop: boolean;
  grip_closed: boolean;
  grasp_phase: string;
  timescale: number;
  policy_id: string;
  policy_mode: string;
  descriptor: {
    shape: string;
    color_rgb: [number, number, number];
    size: number;
    alpha: number;
  };
}

interface DemoStore {
  connected: boolean;
  latest: TickPayload | null;
  rewardHistory: { step: number; r: number; cum: number }[];
  send: (msg: object) => void;
  setSender: (fn: (msg: object) => void) => void;
  ingest: (p: TickPayload) => void;
  setConnected: (b: boolean) => void;
  reset: () => void;
}

const MAX_HISTORY = 400;

export const useDemoStore = create<DemoStore>((set) => ({
  connected: false,
  latest: null,
  rewardHistory: [],
  send: () => {},
  setSender: (fn) => set({ send: fn }),
  setConnected: (b) => set({ connected: b }),
  ingest: (p) =>
    set((s) => {
      const rh = [...s.rewardHistory, { step: p.step, r: p.reward, cum: p.cumulative_reward }];
      if (rh.length > MAX_HISTORY) rh.shift();
      return { latest: p, rewardHistory: rh };
    }),
  reset: () => set({ latest: null, rewardHistory: [] }),
}));
