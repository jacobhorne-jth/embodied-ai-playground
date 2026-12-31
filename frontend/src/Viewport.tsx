import { useEffect, useRef, useState, type RefObject } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { MTLLoader } from "three/addons/loaders/MTLLoader.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { CUBE_HEX } from "./colors";
import type { Frame, Pose } from "./types";

const CUBE = 0.045;
const EYE = new THREE.Vector3(1.72, 0.6, 0.98);
const LOOK = new THREE.Vector3(0.3, 0.02, 0.27);

// Link index in PyBullet -> mesh file. Links 0 and 7 have no visual mesh in PyBullet's
// URDF, which reuses the collision mesh there; so do we.
const MESHES: Record<string, string> = {
  "-1": "collision/link0", 0: "visual/link1", 1: "visual/link2", 2: "visual/link3",
  3: "visual/link4", 4: "visual/link5", 5: "visual/link6", 6: "collision/link7",
  8: "visual/hand", 9: "visual/finger", 10: "visual/finger",
};

async function loadLink(name: string): Promise<THREE.Object3D> {
  const [folder, file] = name.split("/");
  const loader = new OBJLoader();
  if (folder === "visual") {
    const mtl = await new MTLLoader().setPath("/assets/panda/visual/").loadAsync(`${file}.mtl`);
    mtl.preload();
    loader.setMaterials(mtl);
  }
  const response = await fetch(`/assets/panda/${name}.obj`);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  // Two meshes contain stray line records, which make OBJLoader draw the entire part
  // as a wireframe. Drop them.
  const obj = loader.parse((await response.text()).replace(/^l .*$/gm, ""));
  obj.traverse((o) => {
    if (!(o instanceof THREE.Mesh)) return;
    const convert = (m: THREE.Material) => {
      const old = m as THREE.MeshPhongMaterial;
      return new THREE.MeshStandardMaterial({
        color: folder === "visual" ? old.color : 0xf2f4f6,
        map: old.map ?? null, roughness: 0.42, metalness: 0.05,
      });
    };
    o.material = Array.isArray(o.material) ? o.material.map(convert) : convert(o.material);
    if (!o.geometry.attributes.normal) o.geometry.computeVertexNormals();
    o.castShadow = o.receiveShadow = true;
  });
  return obj;
}

/** Text lying flat on the table, readable from the camera side. */
function tableLabel(text: string, x: number, y: number): THREE.Mesh {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 64;
  const g = canvas.getContext("2d")!;
  g.font = "600 34px ui-sans-serif, -apple-system, sans-serif";
  g.fillStyle = "#93a1b3";
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.letterSpacing = "7px";
  g.fillText(text.toUpperCase(), 128, 32);
  const map = new THREE.CanvasTexture(canvas);
  map.anisotropy = 8;
  map.colorSpace = THREE.SRGBColorSpace;
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry(0.16, 0.04),
    new THREE.MeshBasicMaterial({ map, transparent: true, depthWrite: false }),
  );
  mesh.position.set(x, y, 0.0012);
  mesh.rotation.z = Math.PI / 2; // text runs along +y, which is the viewer's right
  return mesh;
}

function buildWorld(scene: THREE.Scene) {
  scene.background = new THREE.Color("#0f1318");
  scene.fog = new THREE.Fog("#0f1318", 2.4, 5.5);
  scene.add(new THREE.HemisphereLight(0xdfe9ff, 0x20242b, 0.55));

  const key = new THREE.DirectionalLight(0xfff4e6, 2.5);
  key.position.set(1.3, -1.1, 2.2);
  key.target.position.set(0.35, 0, 0);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.radius = 5;
  key.shadow.normalBias = 0.004;
  Object.assign(key.shadow.camera, { left: -0.9, right: 0.9, top: 0.9, bottom: -0.9, near: 0.5, far: 5 });
  scene.add(key, key.target);
  const rim = new THREE.DirectionalLight(0x8fb6ff, 1.1);
  rim.position.set(-1.6, 1.4, 1.5);
  scene.add(rim);

  const slab = new THREE.Mesh(
    new RoundedBoxGeometry(1.1, 1.2, 0.04, 4, 0.012),
    new THREE.MeshStandardMaterial({ color: "#363e49", roughness: 0.75 }),
  );
  slab.position.set(0.35, 0, -0.02);
  slab.receiveShadow = slab.castShadow = true;
  scene.add(slab);
  const legs = new THREE.MeshStandardMaterial({ color: "#1b2027", roughness: 0.6 });
  for (const x of [-0.13, 0.83]) for (const y of [-0.53, 0.53]) {
    const leg = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.05, 0.7), legs);
    leg.position.set(x, y, -0.39);
    scene.add(leg);
  }
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(14, 14),
    new THREE.MeshStandardMaterial({ color: "#12161b", roughness: 0.95 }),
  );
  floor.position.z = -0.74;
  floor.receiveShadow = true;
  scene.add(floor);

  // Outline of the area the robot can reach and place in.
  const [x0, x1, y0, y1] = [0.295, 0.695, -0.325, 0.325];
  const outline = new THREE.LineLoop(
    new THREE.BufferGeometry().setFromPoints(
      [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(([x, y]) => new THREE.Vector3(x, y, 0.001))),
    new THREE.LineBasicMaterial({ color: "#5d6a7b", transparent: true, opacity: 0.6 }),
  );
  scene.add(outline, tableLabel("left", 0.5, -0.41), tableLabel("right", 0.5, 0.41),
    tableLabel("front", 0.735, 0));
}

function follow(obj: THREE.Object3D, pose: Pose, alpha: number) {
  target.set(pose[0], pose[1], pose[2]);
  turn.set(pose[3], pose[4], pose[5], pose[6]);
  obj.position.lerp(target, alpha);
  obj.quaternion.slerp(turn, alpha);
}
const target = new THREE.Vector3();
const turn = new THREE.Quaternion();

export function Viewport({ latest, viewKey }: { latest: RefObject<Frame | null>; viewKey: number }) {
  const host = useRef<HTMLDivElement>(null);
  const resetView = useRef<() => void>(() => {});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => resetView.current(), [viewKey]);

  useEffect(() => {
    const el = host.current!;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch {
      setError("This browser cannot start WebGL. Use the PyBullet camera instead.");
      return;
    }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.0;
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environmentIntensity = 0.35;
    buildWorld(scene);

    const camera = new THREE.PerspectiveCamera(36, 1, 0.05, 20);
    camera.up.set(0, 0, 1); // robotics convention: z is up
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.maxPolarAngle = 1.5;
    controls.minDistance = 0.6;
    controls.maxDistance = 3;
    resetView.current = () => {
      // Step back on narrow viewports so the whole table stays visible.
      const back = Math.max(1, 1.45 / camera.aspect);
      camera.position.copy(EYE).sub(LOOK).multiplyScalar(back).add(LOOK);
      controls.target.copy(LOOK);
      controls.update();
    };

    const cubes: Record<string, THREE.Object3D> = {};
    for (const [name, color] of Object.entries(CUBE_HEX)) {
      const cube = new THREE.Mesh(
        new RoundedBoxGeometry(CUBE, CUBE, CUBE, 4, 0.004),
        new THREE.MeshStandardMaterial({ color, roughness: 0.45 }),
      );
      cube.castShadow = cube.receiveShadow = true;
      cube.visible = false;
      cubes[name] = cube;
      scene.add(cube);
    }

    let disposed = false;
    const links: Record<string, THREE.Object3D> = {};
    Promise.all(Object.entries(MESHES).map(async ([id, file]) => {
      const mesh = await loadLink(file);
      const group = new THREE.Group();
      if (id === "10") mesh.rotation.z = Math.PI; // the right finger is a mirrored copy
      group.add(mesh);
      links[id] = group;
    })).then(() => {
      if (disposed) return;
      for (const l of Object.values(links)) scene.add(l);
      setLoading(false);
    }).catch(() => !disposed && setError("The robot meshes could not be loaded."));

    let first = true;
    const resize = new ResizeObserver(() => {
      const { clientWidth: w, clientHeight: h } = el;
      if (!w || !h) return;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      if (first) resetView.current();
      first = false;
    });
    resize.observe(el);

    const placed = new Set<THREE.Object3D>();
    let before = performance.now();
    renderer.setAnimationLoop(() => {
      const now = performance.now();
      const dt = (now - before) / 1000;
      before = now;
      const frame = latest.current;
      // Smooth between 48 Hz pose updates so motion looks fluid at 60-120 fps.
      const alpha = 1 - Math.exp(-dt * 35);
      if (frame) {
        const move = (o: THREE.Object3D | undefined, pose: Pose) => {
          if (!o) return;
          follow(o, pose, placed.has(o) ? alpha : 1);
          placed.add(o);
          o.visible = true;
        };
        for (const id in frame.links) move(links[id], frame.links[id]);
        for (const id in frame.cubes) move(cubes[id], frame.cubes[id]);
      }
      controls.update();
      renderer.render(scene, camera);
    });

    return () => {
      disposed = true;
      resize.disconnect();
      renderer.setAnimationLoop(null);
      controls.dispose();
      pmrem.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, [latest]);

  return (
    <>
      {/* Three.js owns this node's children, so React must not render into it. */}
      <div className="viewport-canvas" ref={host} />
      {(loading || error) && <div className="viewport-note">{error || "Loading robot model…"}</div>}
    </>
  );
}
