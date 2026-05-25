import { Vector3 } from "three";

// Shared world-space position of the gripper grip point (between the jaws).
// Arm writes it every frame; TargetObject reads it to seat a held object
// exactly in the gripper rather than at the raw mujoco target.
export const graspAnchor = {
  pos: new Vector3(),
  valid: false,
};
