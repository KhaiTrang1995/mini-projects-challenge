// ==========================================
// 0. MATRIX BACKGROUND CANVAS
// ==========================================
(function initMatrix() {
    const canvas = document.getElementById('matrixCanvas');
    const ctx = canvas.getContext('2d');
    const chars = '01ABCDEFHJKLMNPQRSTUVWXYZ+-*/#$%'.split('');
    let cols, drops;

    function resize() {
        canvas.width = window.innerWidth;
        canvas.height = window.innerHeight;
        cols = Math.floor(canvas.width / 22);
        drops = new Array(cols).fill(0).map(() => Math.random() * -100);
    }
    window.addEventListener('resize', resize);
    resize();

    function draw() {
        ctx.fillStyle = 'rgba(1, 4, 9, 0.15)';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.font = '14px "Share Tech Mono", monospace';
        for (let i = 0; i < cols; i++) {
            const char = chars[Math.floor(Math.random() * chars.length)];
            const roll = Math.random();
            let color = 'rgba(0, 229, 255, 0.45)';
            if (roll > 0.985) color = 'rgba(255, 255, 255, 0.9)';
            else if (roll > 0.93) color = 'rgba(196, 139, 255, 0.65)';
            ctx.fillStyle = color;
            ctx.fillText(char, i * 22, drops[i] * 20);
            if (drops[i] * 20 > canvas.height && Math.random() > 0.975) drops[i] = 0;
            drops[i] += 0.35;
        }
        requestAnimationFrame(draw);
    }
    draw();
})();


// ==========================================
// 1. MÔI TRƯỜNG 3D VỚI THREE.JS (LÕI ẢO DIỆU)
// ==========================================
const container = document.getElementById('three-container');
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 1000);
const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });

function sizeRenderer() {
    const size = Math.min(container.parentElement.clientWidth, container.parentElement.clientHeight, 620);
    renderer.setSize(size, size);
}
renderer.setPixelRatio(window.devicePixelRatio);
container.appendChild(renderer.domElement);
sizeRenderer();
window.addEventListener('resize', sizeRenderer);

camera.position.z = 120;

// Tạo texture mềm cho hạt để tránh bị vuông (Soft Glow Texture)
function createGlowTexture() {
    const canvas = document.createElement('canvas');
    canvas.width = 64;
    canvas.height = 64;
    const ctx = canvas.getContext('2d');
    const grad = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
    grad.addColorStop(0, 'rgba(255, 255, 255, 1)');
    grad.addColorStop(0.2, 'rgba(255, 255, 255, 0.8)');
    grad.addColorStop(0.5, 'rgba(255, 255, 255, 0.2)');
    grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(32, 32, 32, 0, Math.PI * 2);
    ctx.fill();
    return new THREE.CanvasTexture(canvas);
}
const glowTex = createGlowTexture();

// ==========================================
// LÕI DẠNG BỘ NÃO (Brain-shaped particle core)
// ==========================================

// Sinh phân bố điểm đều trên mặt cầu rồi biến dạng thành hình não
function buildBrainGeometry(count, baseRadius) {
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const colorRight = new THREE.Color(0x12eaff); // bán cầu phải - cyan
    const colorLeft = new THREE.Color(0xc48bff);  // bán cầu trái - tím
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));

    for (let i = 0; i < count; i++) {
        // Phân bố Fibonacci sphere - đều đặn, không dồn cực
        const uy = 1 - (i / (count - 1)) * 2; // -1..1 (trên -> dưới)
        const radiusAtY = Math.sqrt(Math.max(0, 1 - uy * uy));
        const theta = goldenAngle * i;
        const ux = Math.cos(theta) * radiusAtY;
        const uz = Math.sin(theta) * radiusAtY;

        const phi = Math.acos(THREE.MathUtils.clamp(uy, -1, 1));
        const lon = Math.atan2(uz, ux);

        // Nhiễu nhiều lớp mô phỏng nếp nhăn não (gyri/sulci)
        const wrinkle =
            Math.sin(lon * 8 + phi * 5) * 0.55 +
            Math.sin(lon * 13 - phi * 9) * 0.35 +
            Math.sin(lon * 21 + phi * 3) * 0.18;

        let r = baseRadius * (1 + wrinkle * 0.09);

        let px = ux * r;
        let py = uy * r * 0.86;   // hơi dẹt trên dưới
        let pz = uz * r * 1.15;   // kéo dài trước sau

        // Thu hẹp dần về phía dưới (khu vực thân não)
        const taper = 1 - Math.max(0, -uy) * 0.42;
        px *= taper; pz *= taper;

        // Rãnh dọc giữa 2 bán cầu (longitudinal fissure)
        const fissure = Math.exp(-(ux * ux) / 0.02) * Math.max(0, uy);
        py -= fissure * baseRadius * 0.24;
        px *= (1 - fissure * 0.35);

        positions[i * 3] = px;
        positions[i * 3 + 1] = py;
        positions[i * 3 + 2] = pz;

        const c = px >= 0 ? colorRight : colorLeft;
        colors[i * 3] = c.r;
        colors[i * 3 + 1] = c.g;
        colors[i * 3 + 2] = c.b;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    return { geo, positions };
}

const brainCount = 5200;
const { geo: coreGeo, positions: brainPositions } = buildBrainGeometry(brainCount, 15);
const coreMat = new THREE.PointsMaterial({
    color: 0xffffff,
    size: 1.7,
    map: glowTex,
    vertexColors: true,
    transparent: true,
    opacity: 1.0,
    blending: THREE.AdditiveBlending,
    depthWrite: false
});
const particleCore = new THREE.Points(coreGeo, coreMat);
particleCore.rotation.x = -0.18; // nghiêng nhẹ như não đang "đứng"
scene.add(particleCore);

// --- Mạng synapse: các đường nối phát sáng giữa các cụm hạt gần nhau ---
function buildSynapses(positions, count, numLines) {
    const linePositions = [];
    const lineColors = [];
    const colorA = new THREE.Color(0x12eaff);
    const colorB = new THREE.Color(0xc48bff);
    for (let i = 0; i < numLines; i++) {
        const a = Math.floor(Math.random() * count);
        let bestB = -1, bestD = Infinity;
        for (let s = 0; s < 14; s++) {
            const b = Math.floor(Math.random() * count);
            if (b === a) continue;
            const dx = positions[a * 3] - positions[b * 3];
            const dy = positions[a * 3 + 1] - positions[b * 3 + 1];
            const dz = positions[a * 3 + 2] - positions[b * 3 + 2];
            const d = dx * dx + dy * dy + dz * dz;
            if (d < bestD) { bestD = d; bestB = b; }
        }
        if (bestB === -1) continue;
        linePositions.push(positions[a * 3], positions[a * 3 + 1], positions[a * 3 + 2]);
        linePositions.push(positions[bestB * 3], positions[bestB * 3 + 1], positions[bestB * 3 + 2]);
        const c = Math.random() > 0.5 ? colorA : colorB;
        lineColors.push(c.r, c.g, c.b, c.r, c.g, c.b);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(linePositions, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(lineColors, 3));
    return geo;
}

const synapseGeo = buildSynapses(brainPositions, brainCount, 150);
const synapseMat = new THREE.LineBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.3,
    blending: THREE.AdditiveBlending
});
const synapseLines = new THREE.LineSegments(synapseGeo, synapseMat);
particleCore.add(synapseLines);

// Chớp sáng ngẫu nhiên từng synapse để mô phỏng xung thần kinh
const synapseColorAttr = synapseGeo.attributes.color;
const synapseBaseColors = synapseColorAttr.array.slice();
function flickerSynapse() {
    const numLines = synapseColorAttr.count / 2;
    const li = Math.floor(Math.random() * numLines);
    const off = li * 2 * 3;
    for (let k = 0; k < 6; k++) {
        synapseColorAttr.array[off + k] = Math.min(1, synapseBaseColors[off + k] * 1.8 + 0.35);
    }
    synapseColorAttr.needsUpdate = true;
    setTimeout(() => {
        for (let k = 0; k < 6; k++) {
            synapseColorAttr.array[off + k] = synapseBaseColors[off + k];
        }
        synapseColorAttr.needsUpdate = true;
    }, 220);
}
setInterval(flickerSynapse, 90);

// --- Tín hiệu (xung ánh sáng) chạy dọc theo các synapse ---
const pulseCount = 34;
const pulseGeo = new THREE.BufferGeometry();
const pulsePos = new Float32Array(pulseCount * 3);
pulseGeo.setAttribute('position', new THREE.BufferAttribute(pulsePos, 3));
const pulseMat = new THREE.PointsMaterial({
    color: 0xffffff,
    size: 2.3,
    map: glowTex,
    transparent: true,
    opacity: 1,
    blending: THREE.AdditiveBlending,
    depthWrite: false
});
const synapsePulses = new THREE.Points(pulseGeo, pulseMat);
particleCore.add(synapsePulses);

const numSynapseLines = synapseGeo.attributes.position.count / 2;
const pulseState = [];
for (let i = 0; i < pulseCount; i++) {
    pulseState.push({ line: Math.floor(Math.random() * numSynapseLines), t: Math.random(), speed: 0.006 + Math.random() * 0.012 });
}
function updateSynapsePulses() {
    const posArr = synapseGeo.attributes.position.array;
    const arr = pulseGeo.attributes.position.array;
    for (let i = 0; i < pulseCount; i++) {
        const st = pulseState[i];
        st.t += st.speed;
        if (st.t > 1) { st.t = 0; st.line = Math.floor(Math.random() * numSynapseLines); }
        const a = st.line * 2, b = a + 1;
        const ax = posArr[a * 3], ay = posArr[a * 3 + 1], az = posArr[a * 3 + 2];
        const bx = posArr[b * 3], by = posArr[b * 3 + 1], bz = posArr[b * 3 + 2];
        arr[i * 3] = ax + (bx - ax) * st.t;
        arr[i * 3 + 1] = ay + (by - ay) * st.t;
        arr[i * 3 + 2] = az + (bz - az) * st.t;
    }
    pulseGeo.attributes.position.needsUpdate = true;
}

// Quả địa cầu dạng hạt cyan bao ngoài
// Tăng detail lên 6 (Mật độ hạt cực cao ~40k điểm)
const globeGeo = new THREE.IcosahedronGeometry(24, 6);
const globeMat = new THREE.PointsMaterial({
    color: 0x12eaff,
    size: 1.2,
    map: glowTex,
    transparent: true,
    opacity: 0.9,
    blending: THREE.AdditiveBlending,
    depthWrite: false
});
const particleGlobe = new THREE.Points(globeGeo, globeMat);
scene.add(particleGlobe);

// Các vành đai xoay
const rings = [];
const ringColors = [0x12eaff, 0xc48bff, 0x12eaff];
for (let i = 0; i < 3; i++) {
    const ringGeo = new THREE.TorusGeometry(34 + i * 13, 0.28, 8, 300); // Tăng lượng điểm
    const ringMat = new THREE.PointsMaterial({
        color: ringColors[i],
        size: 2.0,
        map: glowTex,
        transparent: true,
        opacity: 0.9 - i * 0.1,
        blending: THREE.AdditiveBlending,
        depthWrite: false
    });
    const ring = new THREE.Points(ringGeo, ringMat);
    ring.rotation.x = Math.random() * Math.PI;
    ring.rotation.y = Math.random() * Math.PI;
    rings.push({ mesh: ring, speedX: (Math.random() - 0.5) * 0.01, speedY: (Math.random() - 0.5) * 0.015 });
    scene.add(ring);
}

// Bụi sao năng lượng xung quanh
const dustCount = 3000;
const dustGeo = new THREE.BufferGeometry();
const dustPos = new Float32Array(dustCount * 3);
for (let i = 0; i < dustCount * 3; i++) {
    dustPos[i] = (Math.random() - 0.5) * 190;
}
dustGeo.setAttribute('position', new THREE.BufferAttribute(dustPos, 3));
const dustMat = new THREE.PointsMaterial({
    color: 0x12eaff,
    size: 1.5,
    map: glowTex,
    transparent: true,
    opacity: 0.8,
    blending: THREE.AdditiveBlending,
    depthWrite: false
});
const dustSystem = new THREE.Points(dustGeo, dustMat);
scene.add(dustSystem);

// Quầng sáng tím trung tâm cực mạnh
const glowGeo = new THREE.SphereGeometry(12, 32, 32);
const glowMat = new THREE.MeshBasicMaterial({
    color: 0xc48bff,
    transparent: true,
    opacity: 0.5,
    blending: THREE.AdditiveBlending
});
const coreGlow = new THREE.Mesh(glowGeo, glowMat);
scene.add(coreGlow);

function animate3D() {
    requestAnimationFrame(animate3D);
    const t = Date.now() * 0.001;

    particleCore.rotation.y += 0.004;
    const breathe = 1 + Math.sin(t * 1.4) * 0.05;
    particleCore.scale.set(breathe, breathe, breathe);
    coreGlow.scale.set(breathe * 1.1, breathe * 1.1, breathe * 1.1);
    coreMat.opacity = 0.85 + Math.sin(t * 1.4) * 0.15;
    synapseMat.opacity = 0.22 + Math.abs(Math.sin(t * 1.9)) * 0.3;
    updateSynapsePulses();

    particleGlobe.rotation.y += 0.0025;
    particleGlobe.rotation.x += 0.001;

    rings.forEach(r => {
        r.mesh.rotation.x += r.speedX;
        r.mesh.rotation.y += r.speedY;
    });

    dustSystem.rotation.y -= 0.001;
    dustSystem.rotation.x += 0.0005;

    renderer.render(scene, camera);
}
animate3D();


// ==========================================
// 2. PARALLAX EFFECT
// ==========================================
const hudWrapper = document.getElementById('hudWrapper');
let targetX = 0, targetY = 0;
let currentX = 0, currentY = 0;

document.addEventListener('mousemove', (e) => {
    const x = (e.clientX / window.innerWidth - 0.5) * 2;
    const y = (e.clientY / window.innerHeight - 0.5) * 2;
    targetX = x * 10;
    targetY = y * 10;
});

function animateParallax() {
    currentX += (targetX - currentX) * 0.08;
    currentY += (targetY - currentY) * 0.08;

    hudWrapper.style.transform = `rotateX(${-currentY * 0.3}deg) rotateY(${currentX * 0.3}deg)`;

    camera.position.x = currentX * 1.2;
    camera.position.y = -currentY * 1.2;
    camera.lookAt(scene.position);

    requestAnimationFrame(animateParallax);
}
animateParallax();


// ==========================================
// 3. CLOCK
// ==========================================
function updateClock() {
    const now = new Date();
    document.getElementById('clock').textContent = now.toTimeString().split(' ')[0];
    document.getElementById('date').textContent = `${now.getFullYear()}.${String(now.getMonth() + 1).padStart(2, '0')}.${String(now.getDate()).padStart(2, '0')}`;
}
setInterval(updateClock, 1000); updateClock();


// ==========================================
// 4. CIRCULAR GAUGE HELPER (SVG)
// ==========================================
const SVG_NS = 'http://www.w3.org/2000/svg';

function buildGauge({ value, label, size = 74, stroke = 7, colorClass = '' }) {
    const wrap = document.createElement('div');
    wrap.className = 'gauge-item';

    const svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('width', size);
    svg.setAttribute('height', size);
    svg.setAttribute('viewBox', `0 0 ${size} ${size}`);

    const r = (size - stroke) / 2;
    const c = size / 2;
    const circumference = 2 * Math.PI * r;

    const bg = document.createElementNS(SVG_NS, 'circle');
    bg.setAttribute('cx', c); bg.setAttribute('cy', c); bg.setAttribute('r', r);
    bg.setAttribute('stroke-width', stroke);
    bg.setAttribute('class', 'gauge-ring-bg');
    svg.appendChild(bg);

    const fill = document.createElementNS(SVG_NS, 'circle');
    fill.setAttribute('cx', c); fill.setAttribute('cy', c); fill.setAttribute('r', r);
    fill.setAttribute('stroke-width', stroke);
    fill.setAttribute('class', `gauge-ring-fill ${colorClass}`);
    fill.setAttribute('stroke-dasharray', circumference);
    fill.setAttribute('stroke-dashoffset', circumference);
    fill.setAttribute('transform', `rotate(-90 ${c} ${c})`);
    svg.appendChild(fill);

    const text = document.createElementNS(SVG_NS, 'text');
    text.setAttribute('x', c); text.setAttribute('y', c + 1);
    text.setAttribute('class', 'gauge-value');
    text.textContent = `${value}%`;
    svg.appendChild(text);

    wrap.appendChild(svg);

    const labelEl = document.createElement('div');
    labelEl.className = 'gauge-label';
    labelEl.textContent = label;
    wrap.appendChild(labelEl);

    setTimeout(() => {
        const offset = circumference - (value / 100) * circumference;
        fill.style.transition = 'stroke-dashoffset 1.2s cubic-bezier(0.4,0,0.2,1)';
        fill.setAttribute('stroke-dashoffset', offset);
    }, 200);

    return { wrap, fill, text, circumference };
}

function setGaugeValue(gaugeRef, value) {
    const offset = gaugeRef.circumference - (Math.max(0, Math.min(100, value)) / 100) * gaugeRef.circumference;
    gaugeRef.fill.setAttribute('stroke-dashoffset', offset);
    gaugeRef.text.textContent = `${Math.round(value)}%`;
}

// --- AI System Monitor gauges ---
const sysGaugeData = [
    { label: 'CPU', value: 78, colorClass: '' },
    { label: 'GPU', value: 62, colorClass: '' },
    { label: 'NEURAL', value: 45, colorClass: 'warn' }
];
const sysGaugeRefs = [];
const sysGaugesEl = document.getElementById('sysGauges');
sysGaugeData.forEach(g => {
    const ref = buildGauge({ value: g.value, label: g.label, size: 68, stroke: 6, colorClass: g.colorClass });
    sysGaugesEl.appendChild(ref.wrap);
    sysGaugeRefs.push(ref);
});

// --- Mission Dashboard gauges ---
const missionData = [78, 62, 92, 98];
const missionLabels = ['ARMOR', 'FLIGHT', 'TACTICAL', 'LIFE SUPPORT'];
const missionGaugesEl = document.getElementById('missionGauges');
missionData.forEach((v, i) => {
    const ref = buildGauge({ value: v, label: missionLabels[i], size: 76, stroke: 6, colorClass: i === 2 ? 'purple' : '' });
    missionGaugesEl.appendChild(ref.wrap);
});


// ==========================================
// 5. NEURAL ACTIVITY MINI CHART (canvas)
// ==========================================
const naCanvas = document.getElementById('neuralActivityCanvas');
const naCtx = naCanvas.getContext('2d');
let naPhase = 0;

function resizeNA() {
    naCanvas.width = naCanvas.parentElement.clientWidth;
    naCanvas.height = 46;
}
window.addEventListener('resize', resizeNA);
setTimeout(resizeNA, 100);

function drawNeuralActivity() {
    requestAnimationFrame(drawNeuralActivity);
    if (!naCanvas.width) return;
    naCtx.clearRect(0, 0, naCanvas.width, naCanvas.height);
    naCtx.beginPath();
    naPhase += 0.2;
    for (let x = 0; x < naCanvas.width; x++) {
        const y1 = Math.sin(x * 0.15 + naPhase) * 8;
        const y2 = Math.sin(x * 0.05 - naPhase * 0.6) * 6;
        const spike = (Math.random() > 0.96) ? (Math.random() - 0.5) * 20 : 0;
        const y = naCanvas.height / 2 + y1 + y2 + spike;
        if (x === 0) naCtx.moveTo(x, y); else naCtx.lineTo(x, y);
    }
    naCtx.strokeStyle = '#00e5ff';
    naCtx.lineWidth = 1.3;
    naCtx.shadowBlur = 6;
    naCtx.shadowColor = '#00e5ff';
    naCtx.stroke();
    naCtx.shadowBlur = 0;
}
drawNeuralActivity();


// ==========================================
// 6. NODE GRAPHS (Neural Network / Knowledge Graph)
// ==========================================
function drawNodeGraph(svgEl, layers, { animated = true, purpleRatio = 0.25 } = {}) {
    svgEl.innerHTML = '';
    const w = 320, h = 160;
    const margin = 30;
    const layerX = layers.map((_, i) => margin + (i * (w - margin * 2)) / (layers.length - 1));
    const positions = layers.map((count, li) => {
        const gap = h / (count + 1);
        return new Array(count).fill(0).map((_, i) => ({ x: layerX[li], y: gap * (i + 1) }));
    });

    // lines
    const edges = [];
    for (let li = 0; li < positions.length - 1; li++) {
        positions[li].forEach(p1 => {
            positions[li + 1].forEach(p2 => {
                const line = document.createElementNS(SVG_NS, 'line');
                line.setAttribute('x1', p1.x); line.setAttribute('y1', p1.y);
                line.setAttribute('x2', p2.x); line.setAttribute('y2', p2.y);
                const isActive = Math.random() < purpleRatio;
                line.setAttribute('class', `node-line ${isActive ? 'active' : ''}`);
                svgEl.appendChild(line);
                edges.push({ p1, p2 });
            });
        });
    }
    // nodes
    positions.forEach(layer => {
        layer.forEach(p => {
            const ring = document.createElementNS(SVG_NS, 'circle');
            ring.setAttribute('cx', p.x); ring.setAttribute('cy', p.y); ring.setAttribute('r', 7);
            ring.setAttribute('class', 'node-ring');
            svgEl.appendChild(ring);

            const dot = document.createElementNS(SVG_NS, 'circle');
            dot.setAttribute('cx', p.x); dot.setAttribute('cy', p.y); dot.setAttribute('r', 3.2);
            const isPurple = Math.random() < purpleRatio;
            dot.setAttribute('class', `node-dot ${isPurple ? 'purple' : ''}`);
            if (animated) {
                const anim = document.createElementNS(SVG_NS, 'animate');
                anim.setAttribute('attributeName', 'opacity');
                anim.setAttribute('values', '0.5;1;0.5');
                anim.setAttribute('dur', `${2 + Math.random() * 2}s`);
                anim.setAttribute('repeatCount', 'indefinite');
                dot.appendChild(anim);
            }
            svgEl.appendChild(dot);
        });
    });

    return { positions, edges };
}

drawNodeGraph(document.getElementById('knowledgeGraphSvg'), [4, 6, 6, 3], { purpleRatio: 0.35 });

// --- Neural Network Graph: live traveling / brightening pixel particles ---
const neuralGraphData = drawNodeGraph(document.getElementById('neuralGraphSvg'), [3, 5, 4, 2], { purpleRatio: 0.3 });

function startNeuralPulseParticles(svgEl, graphData, maxParticles = 9) {
    const particles = [];

    function spawnParticle() {
        const edge = graphData.edges[Math.floor(Math.random() * graphData.edges.length)];
        const isPurple = Math.random() < 0.4;
        const el = document.createElementNS(SVG_NS, 'circle');
        el.setAttribute('r', 1.6);
        el.setAttribute('class', `node-pulse-dot ${isPurple ? 'purple' : ''}`);
        svgEl.appendChild(el);
        particles.push({
            el,
            p1: edge.p1,
            p2: edge.p2,
            t: 0,
            speed: 0.012 + Math.random() * 0.018
        });
    }

    // seed initial particles
    for (let i = 0; i < maxParticles; i++) setTimeout(spawnParticle, i * 220);
    setInterval(() => {
        if (particles.length < maxParticles) spawnParticle();
    }, 260);

    function tick() {
        requestAnimationFrame(tick);
        for (let i = particles.length - 1; i >= 0; i--) {
            const pt = particles[i];
            pt.t += pt.speed;
            if (pt.t >= 1) {
                pt.el.remove();
                particles.splice(i, 1);
                continue;
            }
            const x = pt.p1.x + (pt.p2.x - pt.p1.x) * pt.t;
            const y = pt.p1.y + (pt.p2.y - pt.p1.y) * pt.t;
            // brightness ramps up then eases off near the destination node
            const brightness = Math.sin(pt.t * Math.PI);
            pt.el.setAttribute('cx', x);
            pt.el.setAttribute('cy', y);
            pt.el.setAttribute('r', 1 + brightness * 2.2);
            pt.el.style.opacity = 0.25 + brightness * 0.95;
        }
    }
    tick();
}
startNeuralPulseParticles(document.getElementById('neuralGraphSvg'), neuralGraphData);


// ==========================================
// 7. NAVIGATION WORLD MAP (stylized SVG)
// ==========================================
function drawWorldMap(svgEl) {
    const w = 320, h = 160;
    svgEl.innerHTML = '';

    // lat/long grid ellipses
    for (let i = 1; i <= 3; i++) {
        const ellipse = document.createElementNS(SVG_NS, 'ellipse');
        ellipse.setAttribute('cx', w / 2); ellipse.setAttribute('cy', h / 2);
        ellipse.setAttribute('rx', (w / 2 - 10) * (i / 3));
        ellipse.setAttribute('ry', (h / 2 - 10) * (i / 3) * 0.7);
        ellipse.setAttribute('class', 'map-grid');
        svgEl.appendChild(ellipse);
    }
    const horizLine = document.createElementNS(SVG_NS, 'line');
    horizLine.setAttribute('x1', 10); horizLine.setAttribute('y1', h / 2);
    horizLine.setAttribute('x2', w - 10); horizLine.setAttribute('y2', h / 2);
    horizLine.setAttribute('class', 'map-grid');
    svgEl.appendChild(horizLine);
    const vertLine = document.createElementNS(SVG_NS, 'line');
    vertLine.setAttribute('x1', w / 2); vertLine.setAttribute('y1', 8);
    vertLine.setAttribute('x2', w / 2); vertLine.setAttribute('y2', h - 8);
    vertLine.setAttribute('class', 'map-grid');
    svgEl.appendChild(vertLine);

    // scattered continent-like dot clusters
    const clusters = [
        { cx: 70, cy: 55, n: 14, spread: 22 },
        { cx: 130, cy: 90, n: 10, spread: 18 },
        { cx: 190, cy: 50, n: 16, spread: 26 },
        { cx: 250, cy: 100, n: 12, spread: 20 },
        { cx: 90, cy: 120, n: 8, spread: 14 }
    ];
    const activeIndices = new Set();
    while (activeIndices.size < 3) activeIndices.add(Math.floor(Math.random() * clusters.length));

    clusters.forEach((cl, ci) => {
        for (let i = 0; i < cl.n; i++) {
            const dot = document.createElementNS(SVG_NS, 'circle');
            const x = cl.cx + (Math.random() - 0.5) * cl.spread;
            const y = cl.cy + (Math.random() - 0.5) * cl.spread * 0.6;
            dot.setAttribute('cx', x); dot.setAttribute('cy', y); dot.setAttribute('r', 1.1);
            const isActive = activeIndices.has(ci) && Math.random() > 0.8;
            dot.setAttribute('class', `map-dot ${isActive ? 'active' : ''}`);
            svgEl.appendChild(dot);
        }
    });

    // pulsing location markers
    activeIndices.forEach(ci => {
        const cl = clusters[ci];
        const pulse = document.createElementNS(SVG_NS, 'circle');
        pulse.setAttribute('cx', cl.cx); pulse.setAttribute('cy', cl.cy); pulse.setAttribute('r', 3);
        pulse.setAttribute('class', 'map-pulse');
        const animR = document.createElementNS(SVG_NS, 'animate');
        animR.setAttribute('attributeName', 'r');
        animR.setAttribute('values', '2;14;2');
        animR.setAttribute('dur', '3s');
        animR.setAttribute('repeatCount', 'indefinite');
        const animO = document.createElementNS(SVG_NS, 'animate');
        animO.setAttribute('attributeName', 'opacity');
        animO.setAttribute('values', '0.8;0;0.8');
        animO.setAttribute('dur', '3s');
        animO.setAttribute('repeatCount', 'indefinite');
        pulse.appendChild(animR);
        pulse.appendChild(animO);
        svgEl.appendChild(pulse);
    });
}
drawWorldMap(document.getElementById('worldMapSvg'));


// ==========================================
// 8. DATA STREAMS PANEL
// ==========================================
const dataStreamData = [
    { label: 'LIVE TELEMETRY', val: 78 },
    { label: 'INDICATORS', val: 89 },
    { label: 'HEARTBEAT', val: 91 }
];
const dataStreamsEl = document.getElementById('dataStreams');
dataStreamData.forEach((p, i) => {
    dataStreamsEl.innerHTML += `
        <div class="power-row">
            <div class="power-label"><span>${p.label}</span> <span id="ds-val-${i}">${p.val}%</span></div>
            <div class="power-bar-bg"><div class="power-bar-fill" id="ds-fill-${i}" style="width: 0%"></div></div>
        </div>`;
});
const dsChartWrap = document.createElement('div');
dsChartWrap.className = 'ds-chart-wrap';
dsChartWrap.innerHTML = '<canvas id="dsMiniCanvas"></canvas>';
dataStreamsEl.appendChild(dsChartWrap);

setTimeout(() => {
    dataStreamData.forEach((p, i) => {
        document.getElementById(`ds-fill-${i}`).style.width = `${p.val}%`;
    });
}, 500);

setInterval(() => {
    dataStreamData.forEach((p, i) => {
        if (Math.random() > 0.6) {
            const fluctuate = Math.floor((Math.random() - 0.5) * 6);
            let newVal = p.val + fluctuate;
            newVal = Math.max(0, Math.min(100, newVal));
            document.getElementById(`ds-val-${i}`).textContent = `${newVal}%`;
            document.getElementById(`ds-fill-${i}`).style.width = `${newVal}%`;
        }
    });
    if (Math.random() > 0.8) {
        document.getElementById('coords').textContent = `LAT: ${(34.0522 + Math.random() * 0.001).toFixed(4)} N | LNG: ${(118.2437 + Math.random() * 0.001).toFixed(4)} W`;
    }
}, 900);

// mini pulse chart for data streams
const dsCanvas = document.getElementById('dsMiniCanvas');
const dsCtx = dsCanvas.getContext('2d');
let dsPhase = 0;
function resizeDS() {
    dsCanvas.width = dsCanvas.parentElement.clientWidth;
    dsCanvas.height = 34;
}
window.addEventListener('resize', resizeDS);
setTimeout(resizeDS, 100);
function drawDsChart() {
    requestAnimationFrame(drawDsChart);
    if (!dsCanvas.width) return;
    dsCtx.clearRect(0, 0, dsCanvas.width, dsCanvas.height);
    dsCtx.beginPath();
    dsPhase += 0.25;
    for (let x = 0; x < dsCanvas.width; x++) {
        const y = dsCanvas.height / 2 + Math.sin(x * 0.2 + dsPhase) * 6 * Math.sin(dsPhase * 0.3 + x * 0.01);
        if (x === 0) dsCtx.moveTo(x, y); else dsCtx.lineTo(x, y);
    }
    dsCtx.strokeStyle = '#b478ff';
    dsCtx.lineWidth = 1.2;
    dsCtx.shadowBlur = 6;
    dsCtx.shadowColor = '#b478ff';
    dsCtx.stroke();
    dsCtx.shadowBlur = 0;
}
drawDsChart();


// ==========================================
// 9. NETWORK STATUS PANEL
// ==========================================
const netRows = [
    { name: 'uplink-01', unit: 'Mb/s' },
    { name: 'uplink-02', unit: 'Mb/s' },
    { name: 'packet-loss', unit: '%' },
    { name: 'latency', unit: 'ms' },
    { name: 'firewall', unit: '' }
];
const netStatusEl = document.getElementById('netStatusList');
function randNetVal(unit) {
    if (unit === 'Mb/s') return `${(400 + Math.random() * 200).toFixed(0)} Mb/s`;
    if (unit === '%') return `${(Math.random() * 0.5).toFixed(2)}%`;
    if (unit === 'ms') return `${(8 + Math.random() * 6).toFixed(0)}ms`;
    return 'SECURE';
}
function renderNetStatus() {
    netStatusEl.innerHTML = netRows.map(r => {
        const slow = Math.random() > 0.85;
        return `<div class="net-row"><span class="n-name">${r.name}</span><span class="n-val ${slow ? 'slow' : ''}">${randNetVal(r.unit)}</span></div>`;
    }).join('');
}
renderNetStatus();
setInterval(renderNetStatus, 1800);


// ==========================================
// 10. NEURAL WAVEFORM (VOICE MODE)
// ==========================================
const waveCanvas = document.getElementById('waveformCanvas');
const waveCtx = waveCanvas.getContext('2d');
let wavePhase = 0;

function resizeWave() {
    waveCanvas.width = waveCanvas.parentElement.clientWidth;
    waveCanvas.height = waveCanvas.parentElement.clientHeight;
}
window.addEventListener('resize', resizeWave);
setTimeout(resizeWave, 100);

function drawWave() {
    requestAnimationFrame(drawWave);
    if (!waveCanvas.width) return;

    waveCtx.clearRect(0, 0, waveCanvas.width, waveCanvas.height);
    waveCtx.beginPath();
    waveCtx.moveTo(0, waveCanvas.height / 2);

    wavePhase += 0.15;

    for (let x = 0; x < waveCanvas.width; x++) {
        const y1 = Math.sin(x * 0.06 + wavePhase) * 15;
        const y2 = Math.sin(x * 0.03 - wavePhase * 0.8) * 10;
        const noise = (Math.random() - 0.5) * 3;
        const envelope = Math.sin((x / waveCanvas.width) * Math.PI);
        const finalY = (waveCanvas.height / 2) + (y1 + y2 + noise) * envelope;
        waveCtx.lineTo(x, finalY);
    }

    waveCtx.strokeStyle = '#00e5ff';
    waveCtx.lineWidth = 1.5;
    waveCtx.shadowBlur = 8;
    waveCtx.shadowColor = '#00e5ff';
    waveCtx.stroke();
    waveCtx.shadowBlur = 0;
}
drawWave();


// ==========================================
// 11. COMMAND TERMINAL (TYPEWRITER + SCROLLING LOGS)
// ==========================================
const termLog = document.getElementById('terminalLog');
const cmdInput = document.getElementById('commandInput');

function logTerminal(msg, color = '#00e5ff', instant = false) {
    const p = document.createElement('p');
    p.style.color = color;
    termLog.appendChild(p);

    if (instant) {
        p.textContent = msg;
        termLog.scrollTop = termLog.scrollHeight;
        return;
    }

    let i = 0;
    function type() {
        if (i < msg.length) {
            p.textContent += msg.charAt(i);
            i++;
            termLog.scrollTop = termLog.scrollHeight;
            setTimeout(type, 8);
        }
    }
    type();
}

setTimeout(() => logTerminal('> AI ENGINE KERNEL V4.0 BOOTING...'), 500);
setTimeout(() => logTerminal('> ESTABLISHING NEURAL HANDSHAKE... SUCCESS.'), 1200);

// ambient scrolling log lines like reference image
const ambientLogs = [
    'Scrolling logs from Processing...',
    'Scrolling logs...',
    'Sync packet received...',
    'Cache flush complete...',
    'Indexing knowledge graph...'
];
let ambientIdx = 0;
setInterval(() => {
    if (termLog.children.length > 40) {
        termLog.removeChild(termLog.firstChild);
    }
    logTerminal(`> ${ambientLogs[ambientIdx % ambientLogs.length]}`, 'rgba(0,229,255,0.5)', true);
    ambientIdx++;
}, 2600);

cmdInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && cmdInput.value.trim() !== '') {
        const cmd = cmdInput.value.trim();
        logTerminal(`> ${cmd}`, '#ffffff');
        cmdInput.value = '';

        setTimeout(() => {
            const lowerCmd = cmd.toLowerCase();
            if (lowerCmd === 'clear') {
                termLog.innerHTML = '';
            } else if (lowerCmd.includes('deploy')) {
                logTerminal('> DEPLOYING MARK LXXXV. STAND CLEAR.', '#ffaa00');
                coreMat.color.setHex(0xffaa00);
                setTimeout(() => coreMat.color.setHex(0xffffff), 2000);
            } else if (lowerCmd.includes('hello')) {
                logTerminal('> GREETINGS. SYSTEMS ARE AT YOUR DISPOSAL.');
            } else {
                logTerminal(`> PROCESSING: "${cmd}"... EXECUTED.`);
            }
        }, 600);
    }
});


// ==========================================
// 12. CENTER CHAT WINDOWS
// ==========================================
const chatInput = document.getElementById('chatInput');
const sendBtn = document.getElementById('sendBtn');
const chatTop = document.getElementById('chatTop');
const chatBottom = document.getElementById('chatBottom');

const aiReplies = [
    'Acknowledged. Running diagnostics now.',
    'Systems nominal. Standing by for further instructions.',
    'Analysis complete. No anomalies detected.',
    'Synchronizing with quantum core... done.',
    'Command received, Mr. Stark.'
];

function appendChat(container, who, text) {
    const p = document.createElement('p');
    p.innerHTML = `<span class="chat-tag">${who}:</span> ${text}`;
    container.appendChild(p);
    container.scrollTop = container.scrollHeight;
}

function sendChatMessage() {
    const val = chatInput.value.trim();
    if (!val) return;
    appendChat(chatBottom, 'YOU', val);
    appendChat(chatTop, 'YOU', val);
    chatInput.value = '';
    setTimeout(() => {
        const reply = aiReplies[Math.floor(Math.random() * aiReplies.length)];
        appendChat(chatBottom, 'AI', reply);
        appendChat(chatTop, 'AI', reply);
    }, 700);
}

sendBtn.addEventListener('click', sendChatMessage);
chatInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') sendChatMessage();
});
