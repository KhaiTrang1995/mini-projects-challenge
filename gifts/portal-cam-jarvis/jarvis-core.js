/**
 * J.A.R.V.I.S Quantum Core — lõi 3D (não hạt + địa cầu + vành)
 * Tối ưu để composite lên tay (render offscreen WebGL, alpha).
 * Port từ javis/script.js, giảm particle cho FPS.
 */
import * as THREE from "https://cdn.jsdelivr.net/npm/three@0.134.0/build/three.module.js";

function createGlowTexture() {
  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext("2d");
  const grad = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, "rgba(255,255,255,1)");
  grad.addColorStop(0.2, "rgba(255,255,255,0.8)");
  grad.addColorStop(0.5, "rgba(255,255,255,0.2)");
  grad.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(32, 32, 32, 0, Math.PI * 2);
  ctx.fill();
  return new THREE.CanvasTexture(canvas);
}

function buildBrainGeometry(count, baseRadius) {
  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const colorRight = new THREE.Color(0x12eaff);
  const colorLeft = new THREE.Color(0xc48bff);
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));

  for (let i = 0; i < count; i++) {
    const uy = 1 - (i / (count - 1)) * 2;
    const radiusAtY = Math.sqrt(Math.max(0, 1 - uy * uy));
    const theta = goldenAngle * i;
    const ux = Math.cos(theta) * radiusAtY;
    const uz = Math.sin(theta) * radiusAtY;
    const phi = Math.acos(THREE.MathUtils.clamp(uy, -1, 1));
    const lon = Math.atan2(uz, ux);

    const wrinkle =
      Math.sin(lon * 8 + phi * 5) * 0.55 +
      Math.sin(lon * 13 - phi * 9) * 0.35 +
      Math.sin(lon * 21 + phi * 3) * 0.18;

    let r = baseRadius * (1 + wrinkle * 0.09);
    let px = ux * r;
    let py = uy * r * 0.86;
    let pz = uz * r * 1.15;
    const taper = 1 - Math.max(0, -uy) * 0.42;
    px *= taper;
    pz *= taper;
    const fissure = Math.exp(-(ux * ux) / 0.02) * Math.max(0, uy);
    py -= fissure * baseRadius * 0.24;
    px *= 1 - fissure * 0.35;

    positions[i * 3] = px;
    positions[i * 3 + 1] = py;
    positions[i * 3 + 2] = pz;
    const c = px >= 0 ? colorRight : colorLeft;
    colors[i * 3] = c.r;
    colors[i * 3 + 1] = c.g;
    colors[i * 3 + 2] = c.b;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  return { geo, positions };
}

function buildSynapses(positions, count, numLines) {
  const linePositions = [];
  const lineColors = [];
  const colorA = new THREE.Color(0x12eaff);
  const colorB = new THREE.Color(0xc48bff);
  for (let i = 0; i < numLines; i++) {
    const a = Math.floor(Math.random() * count);
    let bestB = -1;
    let bestD = Infinity;
    for (let s = 0; s < 12; s++) {
      const b = Math.floor(Math.random() * count);
      if (b === a) continue;
      const dx = positions[a * 3] - positions[b * 3];
      const dy = positions[a * 3 + 1] - positions[b * 3 + 1];
      const dz = positions[a * 3 + 2] - positions[b * 3 + 2];
      const d = dx * dx + dy * dy + dz * dz;
      if (d < bestD) {
        bestD = d;
        bestB = b;
      }
    }
    if (bestB === -1) continue;
    linePositions.push(
      positions[a * 3],
      positions[a * 3 + 1],
      positions[a * 3 + 2],
      positions[bestB * 3],
      positions[bestB * 3 + 1],
      positions[bestB * 3 + 2],
    );
    const c = Math.random() > 0.5 ? colorA : colorB;
    lineColors.push(c.r, c.g, c.b, c.r, c.g, c.b);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(linePositions, 3));
  geo.setAttribute("color", new THREE.Float32BufferAttribute(lineColors, 3));
  return geo;
}

/**
 * @param {{ size?: number, quality?: 'hand' | 'full' }} opts
 * @returns {{ canvas: HTMLCanvasElement, tick: (dt?: number) => void, setVisible: (v: boolean) => void, dispose: () => void }}
 */
export function createJarvisCore(opts = {}) {
  const size = opts.size || 480;
  const quality = opts.quality || "hand";
  const brainCount = quality === "full" ? 4200 : 2200;
  const globeDetail = quality === "full" ? 5 : 3;
  const dustCount = quality === "full" ? 1800 : 700;
  const synapseLines = quality === "full" ? 140 : 70;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 1000);
  camera.position.z = 118;

  const renderer = new THREE.WebGLRenderer({
    alpha: true,
    antialias: true,
    premultipliedAlpha: false,
    preserveDrawingBuffer: false,
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.setSize(size, size);
  renderer.setClearColor(0x000000, 0);
  const canvas = renderer.domElement;
  canvas.style.pointerEvents = "none";

  const glowTex = createGlowTexture();

  const { geo: coreGeo, positions: brainPositions } = buildBrainGeometry(
    brainCount,
    15,
  );
  const coreMat = new THREE.PointsMaterial({
    color: 0xffffff,
    size: 1.55,
    map: glowTex,
    vertexColors: true,
    transparent: true,
    opacity: 1,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const particleCore = new THREE.Points(coreGeo, coreMat);
  particleCore.rotation.x = -0.18;
  scene.add(particleCore);

  const synapseGeo = buildSynapses(brainPositions, brainCount, synapseLines);
  const synapseMat = new THREE.LineBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.28,
    blending: THREE.AdditiveBlending,
  });
  const synapseLinesMesh = new THREE.LineSegments(synapseGeo, synapseMat);
  particleCore.add(synapseLinesMesh);

  const pulseCount = 22;
  const pulseGeo = new THREE.BufferGeometry();
  const pulsePos = new Float32Array(pulseCount * 3);
  pulseGeo.setAttribute("position", new THREE.BufferAttribute(pulsePos, 3));
  const pulseMat = new THREE.PointsMaterial({
    color: 0xffffff,
    size: 2.1,
    map: glowTex,
    transparent: true,
    opacity: 1,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const synapsePulses = new THREE.Points(pulseGeo, pulseMat);
  particleCore.add(synapsePulses);

  const numSynapseLines = synapseGeo.attributes.position.count / 2;
  const pulseState = [];
  for (let i = 0; i < pulseCount; i++) {
    pulseState.push({
      line: Math.floor(Math.random() * Math.max(1, numSynapseLines)),
      t: Math.random(),
      speed: 0.006 + Math.random() * 0.012,
    });
  }

  function updateSynapsePulses() {
    if (numSynapseLines < 1) return;
    const posArr = synapseGeo.attributes.position.array;
    const arr = pulseGeo.attributes.position.array;
    for (let i = 0; i < pulseCount; i++) {
      const st = pulseState[i];
      st.t += st.speed;
      if (st.t > 1) {
        st.t = 0;
        st.line = Math.floor(Math.random() * numSynapseLines);
      }
      const a = st.line * 2;
      const b = a + 1;
      const ax = posArr[a * 3];
      const ay = posArr[a * 3 + 1];
      const az = posArr[a * 3 + 2];
      const bx = posArr[b * 3];
      const by = posArr[b * 3 + 1];
      const bz = posArr[b * 3 + 2];
      arr[i * 3] = ax + (bx - ax) * st.t;
      arr[i * 3 + 1] = ay + (by - ay) * st.t;
      arr[i * 3 + 2] = az + (bz - az) * st.t;
    }
    pulseGeo.attributes.position.needsUpdate = true;
  }

  // Địa cầu hạt cyan bao ngoài
  const globeGeo = new THREE.IcosahedronGeometry(24, globeDetail);
  const globeMat = new THREE.PointsMaterial({
    color: 0x12eaff,
    size: 1.15,
    map: glowTex,
    transparent: true,
    opacity: 0.9,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const particleGlobe = new THREE.Points(globeGeo, globeMat);
  scene.add(particleGlobe);

  const rings = [];
  const ringColors = [0x12eaff, 0xc48bff, 0x12eaff];
  for (let i = 0; i < 3; i++) {
    const ringGeo = new THREE.TorusGeometry(34 + i * 12, 0.28, 6, 160);
    const ringMat = new THREE.PointsMaterial({
      color: ringColors[i],
      size: 1.8,
      map: glowTex,
      transparent: true,
      opacity: 0.9 - i * 0.1,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const ring = new THREE.Points(ringGeo, ringMat);
    ring.rotation.x = Math.random() * Math.PI;
    ring.rotation.y = Math.random() * Math.PI;
    rings.push({
      mesh: ring,
      speedX: (Math.random() - 0.5) * 0.012,
      speedY: (Math.random() - 0.5) * 0.016,
    });
    scene.add(ring);
  }

  const dustGeo = new THREE.BufferGeometry();
  const dustPos = new Float32Array(dustCount * 3);
  for (let i = 0; i < dustCount * 3; i++) {
    dustPos[i] = (Math.random() - 0.5) * 160;
  }
  dustGeo.setAttribute("position", new THREE.BufferAttribute(dustPos, 3));
  const dustMat = new THREE.PointsMaterial({
    color: 0x12eaff,
    size: 1.3,
    map: glowTex,
    transparent: true,
    opacity: 0.7,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const dustSystem = new THREE.Points(dustGeo, dustMat);
  scene.add(dustSystem);

  const glowGeo = new THREE.SphereGeometry(12, 24, 24);
  const glowMat = new THREE.MeshBasicMaterial({
    color: 0xc48bff,
    transparent: true,
    opacity: 0.45,
    blending: THREE.AdditiveBlending,
  });
  const coreGlow = new THREE.Mesh(glowGeo, glowMat);
  scene.add(coreGlow);

  let visible = true;

  function tick() {
    if (!visible) return;
    const t = Date.now() * 0.001;

    particleCore.rotation.y += 0.004;
    const breathe = 1 + Math.sin(t * 1.4) * 0.05;
    particleCore.scale.set(breathe, breathe, breathe);
    coreGlow.scale.set(breathe * 1.1, breathe * 1.1, breathe * 1.1);
    coreMat.opacity = 0.85 + Math.sin(t * 1.4) * 0.15;
    synapseMat.opacity = 0.2 + Math.abs(Math.sin(t * 1.9)) * 0.28;
    updateSynapsePulses();

    particleGlobe.rotation.y += 0.0025;
    particleGlobe.rotation.x += 0.001;

    for (const r of rings) {
      r.mesh.rotation.x += r.speedX;
      r.mesh.rotation.y += r.speedY;
    }

    dustSystem.rotation.y -= 0.001;
    dustSystem.rotation.x += 0.0005;

    renderer.render(scene, camera);
  }

  function setVisible(v) {
    visible = v;
    if (!v) {
      renderer.clear();
    }
  }

  function dispose() {
    renderer.dispose();
    coreGeo.dispose();
    coreMat.dispose();
    globeGeo.dispose();
    globeMat.dispose();
    glowTex.dispose();
  }

  // First paint
  tick();

  return { canvas, tick, setVisible, dispose, renderer };
}
