import { useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { Group, MathUtils, MeshStandardMaterial } from "three";
import { Sparkles } from "@react-three/drei";
import { useDemoStore } from "@/state/store";
import { graspAnchor } from "@/scene/graspAnchor";

export function TargetObject() {
  const groupRef = useRef<Group>(null!);
  const innerRef = useRef<Group>(null!);
  const matRef = useRef<MeshStandardMaterial>(null!);

  useFrame((_, dt) => {
    const latest = useDemoStore.getState().latest;
    if (!latest || !groupRef.current || !matRef.current) return;

    if (latest.grip_closed && graspAnchor.valid) {
      // seat the object exactly at the gripper grip point
      groupRef.current.position.lerp(graspAnchor.pos, Math.min(1, dt * 18));
    } else {
      const [x, y, z] = latest.target_xyz;
      groupRef.current.position.set(x, z, -y); // mujoco z-up -> three y-up
    }

    const [r, g, b] = latest.descriptor.color_rgb;
    matRef.current.color.setRGB(r, g, b);
    matRef.current.opacity = latest.descriptor.alpha;
    matRef.current.transparent = latest.descriptor.alpha < 0.999;
    if (latest.grip_closed) {
      matRef.current.emissive.setRGB(0.1, 0.7, 0.35);
      matRef.current.emissiveIntensity = 1.2;
    } else {
      matRef.current.emissive.setRGB(r * 0.4, g * 0.4, b * 0.4);
      matRef.current.emissiveIntensity = 0.6 + latest.ood_score * 1.5;
    }

    if (innerRef.current) {
      innerRef.current.rotation.y = MathUtils.damp(innerRef.current.rotation.y, 0, 6, dt);
    }
  });

  const shape = useDemoStore((s) => s.latest?.descriptor.shape ?? "box");
  const size = useDemoStore((s) => s.latest?.descriptor.size ?? 0.03);
  const grip = useDemoStore((s) => s.latest?.grip_closed ?? false);

  // shrink slightly while held so the jaws visibly close around it
  const heldScale = grip ? 0.82 : 1;

  return (
    <group ref={groupRef}>
      <group ref={innerRef} scale={heldScale}>
        <mesh key={`${shape}-${size.toFixed(3)}`} castShadow>
          {shape === "box" && <boxGeometry args={[size * 2, size * 2, size * 2]} />}
          {shape === "sphere" && <sphereGeometry args={[size, 32, 32]} />}
          {shape === "cylinder" && <cylinderGeometry args={[size, size, size * 2, 32]} />}
          {shape === "ellipsoid" && <sphereGeometry args={[size, 32, 32]} />}
          <meshStandardMaterial ref={matRef} color="#d92626" metalness={0.1} roughness={0.3} transparent />
        </mesh>
      </group>
      {grip && <Sparkles count={26} scale={0.2} size={3} speed={0.5} color="#5effa0" />}
    </group>
  );
}
