import { useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { Mesh, ShaderMaterial, Color } from "three";
import { useDemoStore } from "@/state/store";

const VERT = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const FRAG = /* glsl */ `
varying vec2 vUv;
uniform float uOod;
uniform vec3 uTarget;
uniform float uTime;

float grid(vec2 uv, float scale) {
  vec2 g = abs(fract(uv * scale - 0.5) - 0.5) / fwidth(uv * scale);
  float line = min(g.x, g.y);
  return 1.0 - min(line, 1.0);
}

void main() {
  vec2 p = (vUv - 0.5) * 4.0;
  vec3 base = mix(vec3(0.06, 0.07, 0.09), vec3(0.10, 0.11, 0.14), 0.5 + 0.5 * sin(uTime * 0.2));

  float g = grid(vUv, 20.0) * 0.15;
  base += g;

  // OOD red glow centered near target xz
  vec2 tgt = vec2(uTarget.x, -uTarget.y);
  float d = distance(p, tgt);
  float glow = exp(-d * 1.8) * uOod;
  base += vec3(0.95, 0.15, 0.18) * glow * 1.2;

  // confident green halo when low OOD
  float conf = (1.0 - uOod) * exp(-d * 2.5);
  base += vec3(0.10, 0.85, 0.55) * conf * 0.6;

  gl_FragColor = vec4(base, 1.0);
}
`;

export function Floor() {
  const matRef = useRef<ShaderMaterial>(null!);
  const meshRef = useRef<Mesh>(null!);

  useFrame((state) => {
    const latest = useDemoStore.getState().latest;
    if (!matRef.current) return;
    matRef.current.uniforms.uTime.value = state.clock.elapsedTime;
    if (latest) {
      matRef.current.uniforms.uOod.value = latest.ood_score;
      const [x, y, z] = latest.target_xyz;
      matRef.current.uniforms.uTarget.value.set(x, z, y);
    }
  });

  return (
    <mesh ref={meshRef} rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.001, 0]} receiveShadow>
      <planeGeometry args={[4, 4, 1, 1]} />
      <shaderMaterial
        ref={matRef}
        vertexShader={VERT}
        fragmentShader={FRAG}
        uniforms={{
          uOod: { value: 0 },
          uTarget: { value: new Color(0, 0, 0) },
          uTime: { value: 0 },
        }}
      />
    </mesh>
  );
}
