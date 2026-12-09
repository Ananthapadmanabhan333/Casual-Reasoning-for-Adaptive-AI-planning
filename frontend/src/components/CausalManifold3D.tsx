import React, { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export interface TrajectoryPoint3D {
  x: number;
  y: number;
  z: number;
  step: number;
  flagged?: boolean;
  violated?: boolean;
}

interface CausalManifold3DProps {
  mode: "architecture" | "trajectory";
  causalPoints?: TrajectoryPoint3D[];
  baselinePoints?: TrajectoryPoint3D[];
  activeStep?: number;
  shiftStep?: number;
  axisLabels?: [string, string, string];
  height?: number;
}

export const CausalManifold3D: React.FC<CausalManifold3DProps> = ({
  mode,
  causalPoints = [],
  baselinePoints = [],
  activeStep = 0,
  shiftStep = 0,
  axisLabels = ["X", "Y", "Z"],
  height = 300,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const width = Math.max(300, el.clientWidth);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#070B12");

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    camera.position.set(5.4, 4.1, 6.2);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    el.innerHTML = "";
    el.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.autoRotate = mode === "architecture";
    controls.autoRotateSpeed = 0.55;

    // Restrained scientific studio lighting
    scene.add(new THREE.AmbientLight(0xdbeafe, 0.65));
    const keyLight = new THREE.DirectionalLight(0x38bdf8, 0.9);
    keyLight.position.set(6, 10, 6);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0xa78bfa, 0.45);
    fillLight.position.set(-6, -4, -5);
    scene.add(fillLight);

    // Subtle reference grid
    const grid = new THREE.GridHelper(8, 12, 0x1e293b, 0x111827);
    grid.position.y = -1.8;
    scene.add(grid);

    if (mode === "architecture") {
      // Three-layer Pearl Causal Hierarchy & Temporal SCM Manifold
      const layerY = [-1.2, 0.0, 1.25];
      const layerColors = [0x475569, 0x22d3ee, 0xa78bfa];
      const nodeCoords: THREE.Vector3[][] = [];

      layerY.forEach((y, lIdx) => {
        const plane = new THREE.Mesh(
          new THREE.PlaneGeometry(4.6, 3.0),
          new THREE.MeshBasicMaterial({
            color: layerColors[lIdx],
            transparent: true,
            opacity: 0.06,
            side: THREE.DoubleSide,
          })
        );
        plane.rotation.x = -Math.PI / 2;
        plane.position.y = y;
        scene.add(plane);

        const border = new THREE.LineSegments(
          new THREE.EdgesGeometry(new THREE.PlaneGeometry(4.6, 3.0)),
          new THREE.LineBasicMaterial({ color: layerColors[lIdx], transparent: true, opacity: 0.3 })
        );
        border.rotation.x = -Math.PI / 2;
        border.position.y = y;
        scene.add(border);

        const coords: THREE.Vector3[] = [];
        for (let i = 0; i < 6; i++) {
          const ang = (i / 6) * Math.PI * 2 + lIdx * 0.22;
          const v = new THREE.Vector3(Math.cos(ang) * 1.55, y, Math.sin(ang) * 0.95);
          coords.push(v);
          const sphere = new THREE.Mesh(
            new THREE.SphereGeometry(0.11, 20, 20),
            new THREE.MeshStandardMaterial({
              color: layerColors[lIdx],
              emissive: layerColors[lIdx],
              emissiveIntensity: 0.35,
              roughness: 0.3,
              metalness: 0.2,
            })
          );
          sphere.position.copy(v);
          scene.add(sphere);
        }
        nodeCoords.push(coords);

        // Intra-layer sparse causal edges
        const edgesIdx: [number, number][] = [
          [0, 1],
          [1, 2],
          [2, 3],
          [0, 4],
          [4, 5],
          [3, 5],
        ];
        edgesIdx.forEach(([a, b]) => {
          const geo = new THREE.BufferGeometry().setFromPoints([coords[a], coords[b]]);
          scene.add(
            new THREE.Line(
              geo,
              new THREE.LineBasicMaterial({
                color: layerColors[lIdx],
                transparent: true,
                opacity: 0.55,
              })
            )
          );
        });
      });

      // Vertical causal-lifting links (Rung 1 -> Rung 2 -> Rung 3)
      for (let i = 0; i < 6; i += 2) {
        const geo = new THREE.BufferGeometry().setFromPoints([
          nodeCoords[0][i],
          nodeCoords[1][i],
          nodeCoords[2][i],
        ]);
        scene.add(
          new THREE.Line(
            geo,
            new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.42 })
          )
        );
      }
    } else {
      // 3D State-Space Planning Trajectory Viewport
      const allPts = [...causalPoints, ...baselinePoints];
      const maxAbs = Math.max(
        1.0,
        ...allPts.flatMap((p) => [Math.abs(p.x), Math.abs(p.y), Math.abs(p.z)])
      );
      const scale = 2.1 / maxAbs;
      const toVec = (p: TrajectoryPoint3D) =>
        new THREE.Vector3(p.x * scale, p.y * scale, p.z * scale);

      // Subtle axes
      const axisMat = new THREE.LineBasicMaterial({ color: 0x334155 });
      [
        [new THREE.Vector3(-2.4, 0, 0), new THREE.Vector3(2.4, 0, 0)],
        [new THREE.Vector3(0, -2.4, 0), new THREE.Vector3(0, 2.4, 0)],
        [new THREE.Vector3(0, 0, -2.4), new THREE.Vector3(0, 0, 2.4)],
      ].forEach((pair) => {
        scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pair), axisMat));
      });

      if (baselinePoints.length >= 2) {
        const bVecs = baselinePoints.map(toVec);
        const bGeo = new THREE.BufferGeometry().setFromPoints(bVecs);
        scene.add(
          new THREE.Line(
            bGeo,
            new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.5 })
          )
        );
      }

      if (causalPoints.length >= 2) {
        const cVecs = causalPoints.map(toVec);
        const cGeo = new THREE.BufferGeometry().setFromPoints(cVecs);
        scene.add(new THREE.Line(cGeo, new THREE.LineBasicMaterial({ color: 0x22d3ee })));

        causalPoints.forEach((pt, i) => {
          const isShift = shiftStep > 0 && pt.step === shiftStep;
          const isActive = pt.step === activeStep;
          if (isShift || isActive || pt.flagged || pt.violated || i === causalPoints.length - 1) {
            const color = isActive
              ? 0x34d399
              : isShift
              ? 0xfb7185
              : pt.flagged
              ? 0xf59e0b
              : 0x22d3ee;
            const radius = isActive ? 0.14 : isShift ? 0.13 : 0.08;
            const mesh = new THREE.Mesh(
              isShift
                ? new THREE.OctahedronGeometry(radius)
                : new THREE.SphereGeometry(radius, 16, 16),
              new THREE.MeshStandardMaterial({
                color,
                emissive: color,
                emissiveIntensity: isActive ? 0.7 : 0.35,
              })
            );
            mesh.position.copy(cVecs[i]);
            scene.add(mesh);
          }
        });
      }
    }

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const handleResize = () => {
      if (!containerRef.current) return;
      const w = Math.max(260, containerRef.current.clientWidth);
      camera.aspect = w / height;
      camera.updateProjectionMatrix();
      renderer.setSize(w, height);
    };
    window.addEventListener("resize", handleResize);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", handleResize);
      controls.dispose();
      renderer.dispose();
    };
  }, [mode, causalPoints, baselinePoints, activeStep, shiftStep, height]);

  return (
    <div className="lab-card relative overflow-hidden">
      <div className="flex items-center justify-between border-b border-slate-800/80 bg-[#0A0F18]/90 px-3.5 py-2">
        <span className="font-mono text-xs font-medium text-slate-300">
          {mode === "architecture"
            ? "3D Pearl Causal Hierarchy & SCM Manifold (WebGL)"
            : `3D State-Space Trajectory (${axisLabels.join(" · ")})`}
        </span>
        <span className="font-mono text-[10px] text-slate-500">
          orbit: drag · zoom: scroll
        </span>
      </div>
      <div ref={containerRef} style={{ height }} className="w-full" />
      {mode === "architecture" ? (
        <div className="flex flex-wrap gap-4 border-t border-slate-800/80 bg-[#0A0F18]/90 px-3.5 py-1.5 font-mono text-[10px] text-slate-400">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-slate-500" /> Rung 1: Observational
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-cyan-400" /> Rung 2: Interventional SCM
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-violet-400" /> Rung 3: Counterfactual Twin-World
          </span>
        </div>
      ) : (
        <div className="flex flex-wrap gap-4 border-t border-slate-800/80 bg-[#0A0F18]/90 px-3.5 py-1.5 font-mono text-[10px] text-slate-400">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-cyan-400" /> CAUSAL-PLAN
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-amber-400" /> Monolithic Baseline
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-rose-400" /> Shift Onset
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-emerald-400" /> Active Step ({activeStep})
          </span>
        </div>
      )}
    </div>
  );
};
