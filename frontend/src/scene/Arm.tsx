import { useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { Group, MathUtils, MeshStandardMaterial, Object3D } from "three";
import { useDemoStore } from "@/state/store";
import { graspAnchor } from "@/scene/graspAnchor";

const JOINT_LERP = 0.25;

function Link({ length, radius, color }: { length: number; radius: number; color: string }) {
  return (
    <mesh position={[length / 2, 0, 0]} rotation={[0, 0, Math.PI / 2]} castShadow>
      <cylinderGeometry args={[radius, radius, length, 24]} />
      <meshStandardMaterial color={color} metalness={0.6} roughness={0.35} />
    </mesh>
  );
}

export function Arm() {
  const j1 = useRef<Group>(null!);
  const j2 = useRef<Group>(null!);
  const j3 = useRef<Group>(null!);
  const eeMat = useRef<MeshStandardMaterial>(null!);
  const fingerTop = useRef<Group>(null!);
  const fingerBot = useRef<Group>(null!);
  const tcp = useRef<Object3D>(null!);

  const OPEN_Y = 0.04;
  const CLOSED_Y = 0.022;

  useFrame(() => {
    const latest = useDemoStore.getState().latest;
    if (!latest) return;
    const [q1, q2, q3] = latest.joint_q;
    if (j1.current) j1.current.rotation.y = MathUtils.lerp(j1.current.rotation.y, q1, JOINT_LERP);
    if (j2.current) j2.current.rotation.z = MathUtils.lerp(j2.current.rotation.z, -q2, JOINT_LERP);
    if (j3.current) j3.current.rotation.z = MathUtils.lerp(j3.current.rotation.z, -q3, JOINT_LERP);

    const targetY = latest.grip_closed ? CLOSED_Y : OPEN_Y;
    if (fingerTop.current) fingerTop.current.position.y = MathUtils.lerp(fingerTop.current.position.y, targetY, 0.2);
    if (fingerBot.current) fingerBot.current.position.y = MathUtils.lerp(fingerBot.current.position.y, -targetY, 0.2);

    if (tcp.current) {
      tcp.current.getWorldPosition(graspAnchor.pos);
      graspAnchor.valid = true;
    }

    if (eeMat.current) {
      const ood = latest.ood_score;
      if (latest.grip_closed) {
        eeMat.current.color.setRGB(0.2, 0.95, 0.5);
        eeMat.current.emissive.setRGB(0.1, 0.8, 0.4);
        eeMat.current.emissiveIntensity = 1.8;
      } else {
        eeMat.current.color.setRGB(ood * 0.9 + 0.1, (1 - ood) * 0.9 + 0.1, 0.2);
        eeMat.current.emissive.setRGB(ood * 0.6, (1 - ood) * 0.6, 0);
        eeMat.current.emissiveIntensity = 0.6 + ood * 1.5;
      }
    }
  });

  return (
    <group position={[0, 0, 0]}>
      {/* base disc */}
      <mesh position={[0, 0.02, 0]} castShadow>
        <cylinderGeometry args={[0.09, 0.09, 0.04, 32]} />
        <meshStandardMaterial color="#23262d" metalness={0.7} roughness={0.4} />
      </mesh>

      {/* j1 rotates about world Y (vertical) */}
      <group ref={j1} position={[0, 0.04, 0]}>
        {/* link1: vertical column along +Y, length 0.25 */}
        <mesh position={[0, 0.125, 0]} castShadow>
          <cylinderGeometry args={[0.04, 0.04, 0.25, 24]} />
          <meshStandardMaterial color="#9ea3ad" metalness={0.6} roughness={0.35} />
        </mesh>
        {/* shoulder cover */}
        <mesh position={[0, 0.25, 0]} castShadow>
          <sphereGeometry args={[0.05, 24, 24]} />
          <meshStandardMaterial color="#3a3f49" metalness={0.7} roughness={0.4} />
        </mesh>

        {/* j2 rotates about Z (horizontal) at top of link1 */}
        <group ref={j2} position={[0, 0.25, 0]}>
          {/* link2: along +X, length 0.25 */}
          <Link length={0.25} radius={0.035} color="#b8bcc4" />
          {/* elbow */}
          <mesh position={[0.25, 0, 0]} castShadow>
            <sphereGeometry args={[0.045, 24, 24]} />
            <meshStandardMaterial color="#3a3f49" metalness={0.7} roughness={0.4} />
          </mesh>

          {/* j3 at end of link2 */}
          <group ref={j3} position={[0.25, 0, 0]}>
            <Link length={0.22} radius={0.03} color="#cfd3da" />
            {/* wrist + gripper assembly */}
            <group position={[0.22, 0, 0]}>
              {/* grip point between the jaws (held object seats here) */}
              <object3D ref={tcp} position={[0.085, 0, 0]} />
              {/* wrist housing */}
              <mesh castShadow>
                <boxGeometry args={[0.05, 0.06, 0.06]} />
                <meshStandardMaterial color="#2a2e36" metalness={0.7} roughness={0.35} />
              </mesh>
              {/* gripper rail */}
              <mesh position={[0.03, 0, 0]} castShadow>
                <boxGeometry args={[0.012, 0.085, 0.018]} />
                <meshStandardMaterial color="#3a3f49" metalness={0.7} roughness={0.4} />
              </mesh>
              {/* upper finger */}
              <group ref={fingerTop} position={[0.045, 0.04, 0]}>
                <mesh position={[0.025, -0.005, 0]} castShadow>
                  <boxGeometry args={[0.06, 0.012, 0.022]} />
                  <meshStandardMaterial color="#b8bcc4" metalness={0.6} roughness={0.4} />
                </mesh>
                <mesh position={[0.055, -0.015, 0]} castShadow>
                  <boxGeometry args={[0.005, 0.025, 0.022]} />
                  <meshStandardMaterial color="#1c1e23" metalness={0.3} roughness={0.7} />
                </mesh>
              </group>
              {/* lower finger */}
              <group ref={fingerBot} position={[0.045, -0.04, 0]}>
                <mesh position={[0.025, 0.005, 0]} castShadow>
                  <boxGeometry args={[0.06, 0.012, 0.022]} />
                  <meshStandardMaterial color="#b8bcc4" metalness={0.6} roughness={0.4} />
                </mesh>
                <mesh position={[0.055, 0.015, 0]} castShadow>
                  <boxGeometry args={[0.005, 0.025, 0.022]} />
                  <meshStandardMaterial color="#1c1e23" metalness={0.3} roughness={0.7} />
                </mesh>
              </group>
              {/* status orb (between fingers) — reflects OOD */}
              <mesh position={[0.06, 0, 0]} castShadow>
                <sphereGeometry args={[0.014, 24, 24]} />
                <meshStandardMaterial
                  ref={eeMat}
                  color="#36d399"
                  emissive="#36d399"
                  emissiveIntensity={1.2}
                  metalness={0.1}
                  roughness={0.25}
                />
              </mesh>
            </group>
          </group>
        </group>
      </group>
    </group>
  );
}
