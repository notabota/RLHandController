import { Canvas } from "@react-three/fiber";
import { OrbitControls, ContactShadows } from "@react-three/drei";
import { Bloom, EffectComposer, Vignette } from "@react-three/postprocessing";
import { Arm } from "@/scene/Arm";
import { TargetObject } from "@/scene/TargetObject";
import { Floor } from "@/scene/Floor";

export function Scene() {
  return (
    <Canvas
      shadows
      style={{ background: "#05070b", width: "100%", height: "100%" }}
      camera={{ position: [0.9, 0.7, 0.9], fov: 45 }}
      gl={{ antialias: true, preserveDrawingBuffer: true }}
    >
      <fog attach="fog" args={["#05070b", 2.5, 7]} />

      <ambientLight intensity={0.45} />
      <directionalLight
        position={[2, 4, 2]}
        intensity={1.6}
        castShadow
        shadow-mapSize-width={1024}
        shadow-mapSize-height={1024}
      />
      <directionalLight position={[-2, 2, -1]} intensity={0.5} color="#88a8ff" />
      <pointLight position={[0.4, 0.6, 0.4]} intensity={0.6} color="#ffd1a3" distance={2.5} />

      <Floor />
      <ContactShadows position={[0, 0.003, 0]} opacity={0.45} blur={5} far={0.6} scale={3} resolution={1024} />
      <Arm />
      <TargetObject />

      <OrbitControls target={[0.2, 0.2, 0]} enablePan={false} minDistance={0.4} maxDistance={3.0} />

      <EffectComposer>
        <Bloom intensity={0.85} luminanceThreshold={0.5} luminanceSmoothing={0.2} mipmapBlur />
        <Vignette eskil={false} offset={0.25} darkness={0.85} />
      </EffectComposer>
    </Canvas>
  );
}
