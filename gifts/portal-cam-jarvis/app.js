/**
 * Portal Cam × J.A.R.V.I.S
 * - Xóa nền (Selfie Segmenter) — preload + warmup sẵn
 * - Giơ đủ ~5 ngón (xòe tay) → hiện lõi địa cầu trên tay đó
 * - Thêm tay thứ 2 → hiệu ứng hố đen vỡ
 * - 2 tay chụm (pinch) → hình vuông (tạm TẮT — conflict hố đen)
 */
import {
  FilesetResolver,
  HandLandmarker,
  ImageSegmenter,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
import { createJarvisCore } from "./jarvis-core.js";

/** Tạm tắt khung vuông pinch — bật lại true khi cần */
const ENABLE_SQUARE_FRAME = false;

const PERF = {
  videoW: 960,
  videoH: 540,
  camFps: 60,
  detectEveryN: 2,
  numHands: 2,
  globeSmooth: 0.28,
  globeScale: 3.6,
  globeMinPx: 120,
  globeMaxPx: 340,
  removeBg: true,
  openPalmFingers: 4, // ≥4 ≈ xòe đủ (kể cả thumb)
  // Pinch: khoảng cách ngón cái–trỏ (normalized 0–1)
  pinchThreshold: 0.055,
  // Shatter (hố đen) — ô nhỏ + nhiều = vỡ chân thật hơn
  tileSize: 10, // nhỏ hơn (trước 16)
  shatterRadius: 165,
  maxTiles: 220, // nhiều mảnh hơn
  push: 88, // hơi nhẹ để đống mảnh nhỏ không bay quá rời
  noiseAmp: 22,
  scaleBoost: 0.7,
  spin: 0.85,
  depth: true,
  rim: true,
};

const LM = {
  WRIST: 0,
  THUMB_TIP: 4,
  INDEX_MCP: 5,
  INDEX_TIP: 8,
  MIDDLE_TIP: 12,
  RING_TIP: 16,
  PINKY_TIP: 20,
  MIDDLE_MCP: 9,
  RING_MCP: 13,
  PINKY_MCP: 17,
};

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const videoEl = document.getElementById("webcam");
const canvas = document.getElementById("sceneCanvas");
const ctx = canvas.getContext("2d", { alpha: false, desynchronized: true });
if (ctx) ctx.imageSmoothingEnabled = true;

const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const loadingOverlay = document.getElementById("loadingOverlay");
const loaderText = document.getElementById("loaderText");
const loaderRetry = document.getElementById("loaderRetry");
const errorBanner = document.getElementById("errorBanner");
const fpsEl = document.getElementById("fpsLabel");
const matrixCanvas = document.getElementById("matrixCanvas");

let handLandmarker = null;
let imageSegmenter = null; // tasks-vision ImageSegmenter
let legacySelfie = null; // @mediapipe/selfie_segmentation fallback
let segmentBackend = null; // 'tasks' | 'legacy' | null
let lastHandResult = null;
let frameIndex = 0;
let lastDetectMs = 0;
let lastHandTs = 0;
let lastSegTs = 0;
let jarvis = null;

let fpsFrames = 0;
let fpsLast = performance.now();
let fpsValue = 0;
let segmentOk = false;
let removeBgEnabled = PERF.removeBg;

// Offscreen buffers
let mirrorCanvas = null;
let mirrorCtx = null;
let personCanvas = null;
let personCtx = null;
let maskCanvas = null;
let maskCtx = null;
let lastMask = null; // { data, w, h }
let maskW = 0;
let maskH = 0;

// Globe screen-space (smoothed) — chỉ hiện khi xòe ≥5 ngón
const globeState = {
  x: 0,
  y: 0,
  size: 200,
  visible: false,
  opacity: 0,
  targetX: 0,
  targetY: 0,
  targetSize: 200,
  hasTarget: false,
};

// Hố đen: bật khi có ≥2 tay (và không đang pinch khung)
let shatterActive = false;

// Khung vuông pinch (smooth)
const squareFrame = {
  active: false,
  x: 0,
  y: 0,
  size: 0,
  targetX: 0,
  targetY: 0,
  targetSize: 0,
  c1: null, // góc tay 1
  c2: null, // góc tay 2
  opacity: 0,
};

// ---------- Matrix virtual space ----------
const matrix = {
  cols: 0,
  drops: [],
  chars: "01ABCDEFHJKLMNPQRSTUVWXYZ+-*/#$%◈✦".split(""),
  ready: false,
};

function initMatrix() {
  if (!matrixCanvas) return;
  const mctx = matrixCanvas.getContext("2d");
  function resize() {
    matrixCanvas.width = window.innerWidth;
    matrixCanvas.height = window.innerHeight;
    matrix.cols = Math.floor(matrixCanvas.width / 22);
    matrix.drops = new Array(matrix.cols)
      .fill(0)
      .map(() => Math.random() * -80);
    matrix.ready = true;
  }
  window.addEventListener("resize", resize);
  resize();
  matrix.ctx = mctx;
}

function tickMatrix() {
  if (!matrix.ready || !matrix.ctx) return;
  const mctx = matrix.ctx;
  const w = matrixCanvas.width;
  const h = matrixCanvas.height;
  mctx.fillStyle = "rgba(2, 9, 20, 0.18)";
  mctx.fillRect(0, 0, w, h);
  mctx.font = '13px "Share Tech Mono", monospace';
  for (let i = 0; i < matrix.cols; i++) {
    const ch = matrix.chars[(Math.random() * matrix.chars.length) | 0];
    const roll = Math.random();
    let color = "rgba(0, 229, 255, 0.4)";
    if (roll > 0.985) color = "rgba(255,255,255,0.85)";
    else if (roll > 0.93) color = "rgba(196, 139, 255, 0.55)";
    mctx.fillStyle = color;
    mctx.fillText(ch, i * 22, matrix.drops[i] * 18);
    if (matrix.drops[i] * 18 > h && Math.random() > 0.975) matrix.drops[i] = 0;
    matrix.drops[i] += 0.32;
  }
}

function fitCanvasToWindow() {
  const stageEl = document.getElementById("stage");
  if (!stageEl || !canvas.width) return;
  const vw = stageEl.clientWidth;
  const vh = stageEl.clientHeight;
  const videoAspect = canvas.width / canvas.height;
  const containerAspect = vw / vh;
  let cssWidth;
  let cssHeight;
  if (containerAspect > videoAspect) {
    cssWidth = vw;
    cssHeight = vw / videoAspect;
  } else {
    cssHeight = vh;
    cssWidth = vh * videoAspect;
  }
  canvas.style.width = `${cssWidth}px`;
  canvas.style.height = `${cssHeight}px`;
}

window.addEventListener("resize", fitCanvasToWindow);

async function initWebcam() {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("Trình duyệt không hỗ trợ getUserMedia.");
  }
  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      width: { ideal: PERF.videoW },
      height: { ideal: PERF.videoH },
      facingMode: "user",
      frameRate: { ideal: PERF.camFps, max: 60 },
    },
    audio: false,
  });
  videoEl.srcObject = stream;
  await new Promise((resolve) => {
    videoEl.onloadedmetadata = () => {
      videoEl.play();
      resolve();
    };
  });

  const vw = videoEl.videoWidth || PERF.videoW;
  const vh = videoEl.videoHeight || PERF.videoH;
  const scale = Math.min(1, PERF.videoW / vw);
  canvas.width = Math.round(vw * scale);
  canvas.height = Math.round(vh * scale);

  mirrorCanvas = document.createElement("canvas");
  mirrorCanvas.width = canvas.width;
  mirrorCanvas.height = canvas.height;
  mirrorCtx = mirrorCanvas.getContext("2d", { alpha: false });

  personCanvas = document.createElement("canvas");
  personCanvas.width = canvas.width;
  personCanvas.height = canvas.height;
  personCtx = personCanvas.getContext("2d", { willReadFrequently: false });

  maskCanvas = document.createElement("canvas");
  maskCtx = maskCanvas.getContext("2d", { willReadFrequently: true });

  globeState.x = canvas.width * 0.5;
  globeState.y = canvas.height * 0.55;
  globeState.targetX = globeState.x;
  globeState.targetY = globeState.y;

  fitCanvasToWindow();
}

function withTimeout(promise, ms, msg) {
  let timer;
  const t = new Promise((_, rej) => {
    timer = setTimeout(() => rej(new Error(msg)), ms);
  });
  return Promise.race([promise, t]).finally(() => clearTimeout(timer));
}

async function initModels() {
  const vision = await withTimeout(
    FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm",
    ),
    20000,
    "Quá thời gian tải MediaPipe (WASM).",
  );

  async function createHand(delegate) {
    return HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate,
      },
      runningMode: "VIDEO",
      numHands: PERF.numHands,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
  }

  // .task GCS 404 — dùng .tflite (local + remote). Fallback legacy selfie_segmentation.
  const SEGMENTER_MODELS = [
    "./models/selfie_segmenter.tflite", // local mirror (không phụ thuộc GCS)
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite",
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
  ];

  async function createSegmenter(delegate, modelUrl) {
    return ImageSegmenter.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: modelUrl,
        delegate,
      },
      runningMode: "VIDEO",
      outputCategoryMask: false,
      outputConfidenceMasks: true,
    });
  }

  let hand;
  let segmenter = null;
  try {
    hand = await withTimeout(createHand("GPU"), 20000, "Hand GPU timeout");
  } catch (e) {
    console.warn("[PortalCam] Hand GPU → CPU", e);
    hand = await withTimeout(createHand("CPU"), 20000, "Hand CPU timeout");
  }

  outer: for (const modelUrl of SEGMENTER_MODELS) {
    for (const delegate of ["GPU", "CPU"]) {
      try {
        segmenter = await withTimeout(
          createSegmenter(delegate, modelUrl),
          25000,
          `Segmenter ${delegate} timeout`,
        );
        segmentOk = true;
        segmentBackend = "tasks";
        console.info(`[PortalCam] Segmenter OK · tasks · ${delegate} · ${modelUrl}`);
        break outer;
      } catch (e) {
        console.warn(
          `[PortalCam] Segmenter fail ${delegate}:`,
          modelUrl,
          e?.message || e,
        );
        segmenter = null;
      }
    }
  }

  return { hand, segmenter };
}

/** Load script UMD một lần */
function loadScript(src) {
  return new Promise((resolve, reject) => {
    if (document.querySelector(`script[src="${src}"]`)) {
      resolve();
      return;
    }
    const s = document.createElement("script");
    s.src = src;
    s.async = true;
    s.onload = () => resolve();
    s.onerror = () => reject(new Error(`Không tải được ${src}`));
    document.head.appendChild(s);
  });
}

/**
 * Fallback: package cũ @mediapipe/selfie_segmentation (CDN jsDelivr còn sống)
 * API khác ImageSegmenter nhưng mask vẫn dùng được.
 */
async function initLegacySelfieSegmenter() {
  const base =
    "https://cdn.jsdelivr.net/npm/@mediapipe/selfie_segmentation@0.1.1675465747";
  await loadScript(`${base}/selfie_segmentation.js`);
  const SelfieSegmentation = window.SelfieSegmentation;
  if (!SelfieSegmentation) {
    throw new Error("SelfieSegmentation global không có sau khi load script");
  }

  const seg = new SelfieSegmentation({
    locateFile: (file) => `${base}/${file}`,
  });
  // modelSelection: 1 = landscape (general), 0 = general
  seg.setOptions({ modelSelection: 1, selfie: true });

  await new Promise((resolve, reject) => {
    const t = setTimeout(() => reject(new Error("Legacy selfie init timeout")), 20000);
    seg.onResults((results) => {
      // Chỉ wire handler — kết quả runtime xử lý trong updatePersonMask
      if (results?.segmentationMask) {
        applyLegacyMask(results.segmentationMask);
      }
    });
    // initialize() có trên một số bản
    if (typeof seg.initialize === "function") {
      seg
        .initialize()
        .then(() => {
          clearTimeout(t);
          resolve();
        })
        .catch((e) => {
          clearTimeout(t);
          reject(e);
        });
    } else {
      clearTimeout(t);
      resolve();
    }
  });

  return seg;
}

/** Mask từ legacy API: canvas/image, trắng = người → chuyển sang alpha */
function applyLegacyMask(maskSource) {
  if (!maskSource || !maskCanvas || !maskCtx) return;
  const mw = maskSource.width || maskSource.videoWidth || canvas.width;
  const mh = maskSource.height || maskSource.videoHeight || canvas.height;
  if (mw !== maskW || mh !== maskH) {
    maskW = mw;
    maskH = mh;
    maskCanvas.width = mw;
    maskCanvas.height = mh;
  }

  // Vẽ mask (flip X), rồi convert luminance → alpha (destination-in cần alpha)
  maskCtx.save();
  maskCtx.clearRect(0, 0, mw, mh);
  maskCtx.translate(mw, 0);
  maskCtx.scale(-1, 1);
  maskCtx.drawImage(maskSource, 0, 0, mw, mh);
  maskCtx.restore();

  const img = maskCtx.getImageData(0, 0, mw, mh);
  const d = img.data;
  for (let i = 0; i < d.length; i += 4) {
    // person ≈ white; soft threshold
    const lum = d[i]; // R
    d[i] = 255;
    d[i + 1] = 255;
    d[i + 2] = 255;
    d[i + 3] = lum < 20 ? 0 : lum > 220 ? 255 : lum;
  }
  maskCtx.putImageData(img, 0, 0);
  lastMask = { ready: true };
}

function dist2D(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.sqrt(dx * dx + dy * dy);
}

/** Đếm ngón xòe (0–5). ≥4 ≈ giơ đủ / open palm */
function countFingersUp(landmarks) {
  const wrist = landmarks[LM.WRIST];
  let up = 0;
  for (const [tip, mcp] of [
    [LM.INDEX_TIP, LM.INDEX_MCP],
    [LM.MIDDLE_TIP, LM.MIDDLE_MCP],
    [LM.RING_TIP, LM.RING_MCP],
    [LM.PINKY_TIP, LM.PINKY_MCP],
  ]) {
    if (dist2D(landmarks[tip], wrist) > dist2D(landmarks[mcp], wrist) * 1.25) {
      up++;
    }
  }
  // Ngón cái
  if (
    dist2D(landmarks[LM.THUMB_TIP], landmarks[LM.PINKY_MCP]) >
    dist2D(landmarks[2], landmarks[LM.PINKY_MCP]) * 1.2
  ) {
    up++;
  }
  return up;
}

function isOpenPalm(landmarks) {
  return countFingersUp(landmarks) >= PERF.openPalmFingers;
}

/** Chụm ngón cái + trỏ (pinch) */
function isPinching(landmarks) {
  return (
    dist2D(landmarks[LM.THUMB_TIP], landmarks[LM.INDEX_TIP]) <
    PERF.pinchThreshold
  );
}

/** Điểm chụm trên scene (mid thumb–index, đã mirror) */
function getPinchPoint(landmarks) {
  const t = toScenePixel(landmarks[LM.THUMB_TIP]);
  const i = toScenePixel(landmarks[LM.INDEX_TIP]);
  return { x: (t.x + i.x) * 0.5, y: (t.y + i.y) * 0.5 };
}

/**
 * 2 tay đều pinch → hình vuông axis-aligned.
 * 2 điểm chụm = 2 góc (mở rộng theo cạnh dài hơn → đúng vuông).
 */
function updateSquareFromHands(hands) {
  if (!hands || hands.length < 2) {
    squareFrame.active = false;
    return null;
  }

  const pinches = [];
  for (const lm of hands) {
    if (isPinching(lm)) pinches.push(getPinchPoint(lm));
  }
  if (pinches.length < 2) {
    squareFrame.active = false;
    return null;
  }

  // Lấy 2 điểm xa nhau nhất nếu >2 (an toàn)
  let p1 = pinches[0];
  let p2 = pinches[1];
  if (pinches.length > 2) {
    let best = 0;
    for (let a = 0; a < pinches.length; a++) {
      for (let b = a + 1; b < pinches.length; b++) {
        const d =
          (pinches[a].x - pinches[b].x) ** 2 +
          (pinches[a].y - pinches[b].y) ** 2;
        if (d > best) {
          best = d;
          p1 = pinches[a];
          p2 = pinches[b];
        }
      }
    }
  }

  const cx = (p1.x + p2.x) * 0.5;
  const cy = (p1.y + p2.y) * 0.5;
  // Vuông: cạnh = max(|dx|,|dy|) để 2 góc nằm trên biên khung
  let side = Math.max(Math.abs(p2.x - p1.x), Math.abs(p2.y - p1.y));
  side = Math.max(48, side); // min size

  squareFrame.active = true;
  squareFrame.targetX = cx - side * 0.5;
  squareFrame.targetY = cy - side * 0.5;
  squareFrame.targetSize = side;
  squareFrame.c1 = p1;
  squareFrame.c2 = p2;
  return { x: squareFrame.targetX, y: squareFrame.targetY, size: side, p1, p2 };
}

function smoothSquare() {
  const k = 0.35;
  if (squareFrame.active) {
    if (squareFrame.size < 1) {
      // snap first appear
      squareFrame.x = squareFrame.targetX;
      squareFrame.y = squareFrame.targetY;
      squareFrame.size = squareFrame.targetSize;
    } else {
      squareFrame.x += (squareFrame.targetX - squareFrame.x) * k;
      squareFrame.y += (squareFrame.targetY - squareFrame.y) * k;
      squareFrame.size += (squareFrame.targetSize - squareFrame.size) * k;
    }
    squareFrame.opacity += (1 - squareFrame.opacity) * 0.4;
  } else {
    squareFrame.opacity += (0 - squareFrame.opacity) * 0.3;
    if (squareFrame.opacity < 0.02) {
      squareFrame.opacity = 0;
      squareFrame.size = 0;
    }
  }
}

/** Vẽ khung vuông holographic — 2 góc gắn tay pinch */
function drawSquareFrame() {
  if (squareFrame.opacity <= 0.01 || squareFrame.size < 8) return;

  const x = squareFrame.x;
  const y = squareFrame.y;
  const s = squareFrame.size;
  const a = squareFrame.opacity;
  const t = performance.now() * 0.003;

  ctx.save();
  ctx.globalAlpha = a;

  // Glow fill nhẹ
  ctx.fillStyle = `rgba(18, 234, 255, ${0.06 + 0.03 * Math.sin(t)})`;
  ctx.fillRect(x, y, s, s);

  // Viền chính
  ctx.strokeStyle = "rgba(18, 234, 255, 0.95)";
  ctx.lineWidth = 2.5;
  ctx.strokeRect(x, y, s, s);

  // Viền trong dashed
  ctx.strokeStyle = "rgba(196, 139, 255, 0.55)";
  ctx.lineWidth = 1;
  ctx.setLineDash([6, 6]);
  ctx.lineDashOffset = -t * 20;
  const pad = 8;
  ctx.strokeRect(x + pad, y + pad, s - pad * 2, s - pad * 2);
  ctx.setLineDash([]);

  // 4 góc L-brackets
  const corner = Math.min(28, s * 0.18);
  ctx.strokeStyle = "#12eaff";
  ctx.lineWidth = 3.5;
  ctx.lineCap = "square";
  const corners = [
    [x, y, 1, 1],
    [x + s, y, -1, 1],
    [x, y + s, 1, -1],
    [x + s, y + s, -1, -1],
  ];
  for (const [cx, cy, dx, dy] of corners) {
    ctx.beginPath();
    ctx.moveTo(cx, cy + corner * dy);
    ctx.lineTo(cx, cy);
    ctx.lineTo(cx + corner * dx, cy);
    ctx.stroke();
  }

  // Chấm tại 2 góc tay đang cầm (c1, c2)
  if (squareFrame.c1 && squareFrame.c2) {
    for (const p of [squareFrame.c1, squareFrame.c2]) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, 7 + Math.sin(t * 2) * 1.5, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(196, 139, 255, 0.9)";
      ctx.fill();
      ctx.strokeStyle = "rgba(255,255,255,0.85)";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }

  // Label
  ctx.font = "11px 'Share Tech Mono', monospace";
  ctx.fillStyle = "rgba(18, 234, 255, 0.85)";
  ctx.fillText("FRAME LOCK", x + 10, y + 18);
  ctx.fillStyle = "rgba(196, 139, 255, 0.7)";
  ctx.fillText(`${Math.round(s)}px`, x + s - 52, y + s - 10);

  ctx.restore();
}

function toPixel(n) {
  return { x: n.x * canvas.width, y: n.y * canvas.height };
}
function mirrorX(n) {
  return { x: 1 - n.x, y: n.y };
}
function toScenePixel(n) {
  return toPixel(mirrorX(n));
}

function hashNoise(col, row) {
  const n = Math.sin(col * 127.1 + row * 311.7) * 43758.5453;
  return n - Math.floor(n);
}

function drawMirroredVideo() {
  mirrorCtx.setTransform(-1, 0, 0, 1, canvas.width, 0);
  mirrorCtx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
  mirrorCtx.setTransform(1, 0, 0, 1, 0, 0);
}

/** Virtual space fill vào scene canvas (gradient + nhẹ nhàng copy matrix vibe) */
function drawVirtualSpace() {
  const w = canvas.width;
  const h = canvas.height;
  const g = ctx.createRadialGradient(
    w * 0.5,
    h * 0.45,
    0,
    w * 0.5,
    h * 0.5,
    Math.max(w, h) * 0.7,
  );
  g.addColorStop(0, "#0a2840");
  g.addColorStop(0.45, "#041422");
  g.addColorStop(1, "#01060e");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);

  // Soft cyan/purple holographic bloom
  const bloom = ctx.createRadialGradient(
    w * 0.5,
    h * 0.48,
    10,
    w * 0.5,
    h * 0.48,
    Math.min(w, h) * 0.35,
  );
  bloom.addColorStop(0, "rgba(18, 234, 255, 0.08)");
  bloom.addColorStop(0.5, "rgba(196, 139, 255, 0.05)");
  bloom.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = bloom;
  ctx.fillRect(0, 0, w, h);

  // Sparse star dust
  ctx.fillStyle = "rgba(0, 229, 255, 0.35)";
  const seed = (frameIndex / 4) | 0;
  for (let i = 0; i < 48; i++) {
    const n = Math.sin(i * 12.9898 + seed * 0.01) * 43758.5453;
    const r = n - Math.floor(n);
    const n2 = Math.sin(i * 78.233 + seed * 0.017) * 43758.5453;
    const r2 = n2 - Math.floor(n2);
    const x = r * w;
    const y = r2 * h;
    const s = 0.6 + (r + r2) * 0.8;
    ctx.fillRect(x, y, s, s);
  }
}

/**
 * Cập nhật mask person từ ImageSegmenter (confidence mask)
 * Selfie model: mask[0] = confidence pixel là người
 */
function applySegResult(result) {
  if (!result) return;

  let data = null;
  let mw = 0;
  let mh = 0;
  let toClose = [];

  if (result.confidenceMasks?.length) {
    const mask = result.confidenceMasks[0];
    data = mask.getAsFloat32Array();
    mw = mask.width;
    mh = mask.height;
    toClose = result.confidenceMasks;
  } else if (result.categoryMask) {
    // category: thường 0=bg, 1=person (tùy model)
    const mask = result.categoryMask;
    const cat = mask.getAsUint8Array
      ? mask.getAsUint8Array()
      : mask.getAsFloat32Array();
    mw = mask.width;
    mh = mask.height;
    data = new Float32Array(mw * mh);
    for (let i = 0; i < data.length; i++) {
      const v = cat[i];
      data[i] = v > 0.5 ? 1 : 0;
    }
    toClose = [mask];
  } else {
    return;
  }

  if (mw !== maskW || mh !== maskH) {
    maskW = mw;
    maskH = mh;
    maskCanvas.width = mw;
    maskCanvas.height = mh;
  }

  const img = maskCtx.createImageData(mw, mh);
  const px = img.data;
  // Flip X để khớp video đã mirror
  for (let y = 0; y < mh; y++) {
    const row = y * mw;
    for (let x = 0; x < mw; x++) {
      const src = row + x;
      const dx = mw - 1 - x;
      const dst = (row + dx) * 4;
      // Soft threshold: giữ rìa mượt
      let a = data[src];
      if (a < 0.15) a = 0;
      else if (a > 0.85) a = 1;
      a = (a * 255) | 0;
      px[dst] = 255;
      px[dst + 1] = 255;
      px[dst + 2] = 255;
      px[dst + 3] = a;
    }
  }
  maskCtx.putImageData(img, 0, 0);
  lastMask = { ready: true };

  try {
    toClose.forEach((m) => m.close?.());
  } catch {
    /* ignore */
  }
}

function updatePersonMask(nowMs) {
  if (!removeBgEnabled || !segmentOk) return;
  const ts = Math.max(nowMs, lastSegTs + 1);
  lastSegTs = ts;

  try {
    if (segmentBackend === "tasks" && imageSegmenter) {
      const maybe = imageSegmenter.segmentForVideo(videoEl, ts, (r) => {
        applySegResult(r);
      });
      if (maybe?.confidenceMasks || maybe?.categoryMask) applySegResult(maybe);
      return;
    }

    if (segmentBackend === "legacy" && legacySelfie) {
      // onResults đã gọi applyLegacyMask
      legacySelfie.send({ image: videoEl });
    }
  } catch (err) {
    console.warn("[PortalCam] segment frame failed", err);
  }
}

function drawPersonCutout() {
  const w = canvas.width;
  const h = canvas.height;

  if (!removeBgEnabled || !segmentOk || !lastMask?.ready) {
    // Fallback: full mirrored video
    ctx.drawImage(mirrorCanvas, 0, 0);
    return;
  }

  personCtx.clearRect(0, 0, w, h);
  personCtx.drawImage(mirrorCanvas, 0, 0);
  personCtx.globalCompositeOperation = "destination-in";
  personCtx.drawImage(maskCanvas, 0, 0, maskW, maskH, 0, 0, w, h);
  personCtx.globalCompositeOperation = "source-over";

  // Soft edge glow so person “holographic” sits in virtual space
  ctx.drawImage(personCanvas, 0, 0);
}

function getPalmPose(landmarks) {
  const palmIdx = [0, 1, 5, 9, 13, 17];
  let cx = 0;
  let cy = 0;
  for (const i of palmIdx) {
    const p = toScenePixel(landmarks[i]);
    cx += p.x;
    cy += p.y;
  }
  cx /= palmIdx.length;
  cy /= palmIdx.length;

  // Bề ngang lòng bàn tay (index MCP ↔ pinky MCP)
  const a = toScenePixel(landmarks[LM.INDEX_MCP]);
  const b = toScenePixel(landmarks[LM.PINKY_MCP]);
  const palmW = Math.hypot(a.x - b.x, a.y - b.y) || 40;

  // Slightly above palm center so core sits “trên tay”
  const wrist = toScenePixel(landmarks[LM.WRIST]);
  const mid = toScenePixel(landmarks[LM.MIDDLE_MCP]);
  const upX = mid.x - wrist.x;
  const upY = mid.y - wrist.y;
  const upLen = Math.hypot(upX, upY) || 1;
  const lift = palmW * 0.35;
  cx += (upX / upLen) * lift;
  cy += (upY / upLen) * lift;

  let size = palmW * PERF.globeScale;
  size = Math.max(PERF.globeMinPx, Math.min(PERF.globeMaxPx, size));

  return { x: cx, y: cy, size };
}

/**
 * Lõi chỉ hiện khi có tay xòe đủ ngón.
 * Ưu tiên tay open-palm gần cam nhất.
 */
function updateGlobeFromHands(hands) {
  let best = null;
  let bestScore = -1;

  if (hands?.length) {
    for (const lm of hands) {
      if (!isOpenPalm(lm)) continue;
      const pose = getPalmPose(lm);
      if (pose.size > bestScore) {
        bestScore = pose.size;
        best = pose;
      }
    }
  }

  if (best) {
    globeState.targetX = best.x;
    globeState.targetY = best.y;
    globeState.targetSize = best.size;
    globeState.hasTarget = true;
    globeState.visible = true;
  } else {
    globeState.hasTarget = false;
    globeState.visible = false;
  }
}

function smoothGlobe() {
  const k = PERF.globeSmooth;
  if (globeState.hasTarget) {
    globeState.x += (globeState.targetX - globeState.x) * k;
    globeState.y += (globeState.targetY - globeState.y) * k;
    globeState.size += (globeState.targetSize - globeState.size) * k;
    globeState.opacity += (1 - globeState.opacity) * 0.35;
  } else {
    globeState.opacity += (0 - globeState.opacity) * 0.25;
    if (globeState.opacity < 0.02) globeState.opacity = 0;
  }
}

function drawJarvisGlobe() {
  if (!jarvis || globeState.opacity <= 0.01) return;
  jarvis.tick();
  const s = globeState.size;
  const x = globeState.x - s * 0.5;
  const y = globeState.y - s * 0.5;
  const a = globeState.opacity;

  ctx.save();
  ctx.globalAlpha = a;

  const g = ctx.createRadialGradient(
    globeState.x,
    globeState.y,
    s * 0.1,
    globeState.x,
    globeState.y,
    s * 0.55,
  );
  g.addColorStop(0, "rgba(18, 234, 255, 0.22)");
  g.addColorStop(0.5, "rgba(196, 139, 255, 0.1)");
  g.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(globeState.x, globeState.y, s * 0.55, 0, Math.PI * 2);
  ctx.fill();

  ctx.drawImage(jarvis.canvas, x, y, s, s);
  ctx.restore();
}

/**
 * Hố đen vỡ — kích hoạt khi có ≥2 tay.
 * Tâm = tất cả các tay (hoặc tay không cầm lõi ưu tiên).
 */
function drawShatterEffect(handsLandmarks) {
  if (!handsLandmarks?.length) return;

  const TILE = PERF.tileSize;
  const R = PERF.shatterRadius;
  const R2 = R * R;
  const time = performance.now() * 0.004;

  const centers = [];
  for (const lm of handsLandmarks) {
    let cx = 0;
    let cy = 0;
    const palm = [0, 1, 5, 9, 13, 17];
    for (const i of palm) {
      const p = toScenePixel(lm[i]);
      cx += p.x;
      cy += p.y;
    }
    centers.push({ x: cx / palm.length, y: cy / palm.length });
  }

  const map = new Map();
  for (const c of centers) {
    const c0 = Math.floor((c.x - R) / TILE);
    const c1 = Math.ceil((c.x + R) / TILE);
    const r0 = Math.floor((c.y - R) / TILE);
    const r1 = Math.ceil((c.y + R) / TILE);
    for (let col = c0; col <= c1; col++) {
      for (let row = r0; row <= r1; row++) {
        const tx = col * TILE;
        const ty = row * TILE;
        const mx = tx + TILE * 0.5;
        const my = ty + TILE * 0.5;
        const ddx = mx - c.x;
        const ddy = my - c.y;
        const d2 = ddx * ddx + ddy * ddy;
        if (d2 >= R2) continue;
        const dist = Math.sqrt(d2);
        const key = (col * 73856093) ^ (row * 19349663);
        const prev = map.get(key);
        if (!prev || prev.dist > dist) {
          map.set(key, { tx, ty, col, row, dist, c, mx, my });
        }
      }
    }
  }

  if (map.size === 0) return;

  let tiles = Array.from(map.values());
  tiles.sort((a, b) => a.dist - b.dist);
  if (tiles.length > PERF.maxTiles) tiles = tiles.slice(0, PERF.maxTiles);

  for (const c of centers) {
    const g = ctx.createRadialGradient(c.x, c.y, 0, c.x, c.y, R);
    g.addColorStop(0, "rgba(0,0,0,0.98)");
    g.addColorStop(0.35, "rgba(0,0,0,0.88)");
    g.addColorStop(0.7, "rgba(0,0,0,0.45)");
    g.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(c.x, c.y, R, 0, Math.PI * 2);
    ctx.fill();
  }

  tiles.sort((a, b) => b.dist - a.dist);
  const src = mirrorCanvas;
  const half = TILE * 0.5;

  for (let i = 0; i < tiles.length; i++) {
    const t = tiles[i];
    const u = 1 - t.dist / R;
    const intensity = u * u * (3 - 2 * u);
    const dxDir = t.mx - t.c.x;
    const dyDir = t.my - t.c.y;
    const len = Math.hypot(dxDir, dyDir) || 1;
    const nx = dxDir / len;
    const ny = dyDir / len;
    const h = hashNoise(t.col, t.row);
    const wobble =
      Math.sin(time * 1.7 + h * 6.28) * Math.cos(time + t.row * 0.4);
    const push = intensity * PERF.push + wobble * PERF.noiseAmp * intensity;
    const tang = intensity * 18 * (h - 0.5);
    const ox = nx * push - ny * tang;
    const oy = ny * push + nx * tang;
    const scale = 1 + PERF.scaleBoost * intensity * (0.75 + h * 0.5);
    const size = TILE * scale;
    const rot = (h - 0.5) * 2 * PERF.spin * intensity + wobble * 0.25 * intensity;
    const cx = t.tx + half + ox;
    const cy = t.ty + half + oy;

    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(rot);

    if (intensity > 0.25) {
      const sh = 4 + 10 * intensity;
      ctx.fillStyle = `rgba(0,0,0,${0.25 + 0.4 * intensity})`;
      ctx.fillRect(-size * 0.5 + sh * 0.4, -size * 0.5 + sh * 0.5, size, size);
    }

    if (PERF.depth && intensity > 0.35) {
      const d = 5 + 7 * intensity;
      ctx.fillStyle = "rgba(20,20,20,0.9)";
      ctx.beginPath();
      ctx.moveTo(-size * 0.5, size * 0.5);
      ctx.lineTo(-size * 0.5 + d * 0.3, size * 0.5 + d);
      ctx.lineTo(size * 0.5 + d * 0.3, size * 0.5 + d);
      ctx.lineTo(size * 0.5, size * 0.5);
      ctx.fill();
      ctx.fillStyle = "rgba(55,55,55,0.85)";
      ctx.beginPath();
      ctx.moveTo(size * 0.5, -size * 0.5);
      ctx.lineTo(size * 0.5 + d * 0.3, -size * 0.5 + d * 0.4);
      ctx.lineTo(size * 0.5 + d * 0.3, size * 0.5 + d);
      ctx.lineTo(size * 0.5, size * 0.5);
      ctx.fill();
    }

    ctx.drawImage(src, t.tx, t.ty, TILE, TILE, -size * 0.5, -size * 0.5, size, size);

    if (PERF.rim && intensity > 0.3) {
      ctx.strokeStyle = `rgba(255,255,255,${0.15 + 0.45 * intensity})`;
      ctx.lineWidth = 1 + intensity;
      ctx.strokeRect(-size * 0.5, -size * 0.5, size, size);
    }
    ctx.restore();
  }
}

function drawHandSkeleton(landmarksPx) {
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "rgba(0, 229, 255, 0.55)";
  ctx.lineWidth = 1.6;
  for (const [iA, iB] of HAND_CONNECTIONS) {
    const a = landmarksPx[iA];
    const b = landmarksPx[iB];
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }
  ctx.fillStyle = "rgba(196, 139, 255, 0.85)";
  for (const p of landmarksPx) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, 2.2, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function processFrame(handResult) {
  drawMirroredVideo();
  drawVirtualSpace();
  drawPersonCutout();

  const hands = handResult?.landmarks || [];

  // Khung vuông pinch — tạm tắt (ENABLE_SQUARE_FRAME)
  let framing = false;
  if (ENABLE_SQUARE_FRAME) {
    updateSquareFromHands(hands);
    smoothSquare();
    framing = squareFrame.active && squareFrame.opacity > 0.15;
  } else {
    squareFrame.active = false;
    squareFrame.opacity = 0;
  }

  // 2 tay → hố đen (không bị pinch khung chặn khi flag tắt)
  shatterActive = hands.length >= 2 && !framing;

  updateGlobeFromHands(hands);
  smoothGlobe();

  if (shatterActive) {
    drawShatterEffect(hands);
  }

  if (ENABLE_SQUARE_FRAME) {
    drawSquareFrame();
  }

  if (hands.length) {
    statusDot.className = framing
      ? "status-dot armed"
      : shatterActive
        ? "status-dot armed"
        : "status-dot live";

    if (!globeState.hasTarget || shatterActive || framing) {
      for (const lm of hands) {
        drawHandSkeleton(lm.map((pt) => toScenePixel(pt)));
      }
    }

    if (framing) {
      statusText.textContent = "2 tay chụm · KHUNG VUÔNG (kéo 2 góc)";
    } else if (shatterActive && globeState.hasTarget) {
      statusText.textContent = "2 tay · HỐ ĐEN + lõi Quantum";
    } else if (shatterActive) {
      statusText.textContent = "2 tay · HỐ ĐEN BẬT";
    } else if (globeState.hasTarget) {
      statusText.textContent = "Xòe 5 ngón · lõi J.A.R.V.I.S trên tay";
    } else {
      statusText.textContent = "Xòe 5 ngón = lõi · 2 tay = hố đen";
    }
  } else {
    statusDot.className = "status-dot";
    statusText.textContent = segmentOk && removeBgEnabled
      ? "Không gian ảo · xòe 5 ngón / 2 tay hố đen"
      : "Đang tìm bàn tay…";
  }

  drawJarvisGlobe();
}

function tickFps() {
  fpsFrames++;
  const now = performance.now();
  if (now - fpsLast >= 400) {
    fpsValue = Math.round((fpsFrames * 1000) / (now - fpsLast));
    fpsFrames = 0;
    fpsLast = now;
    if (fpsEl) {
      const bg =
        segmentOk && removeBgEnabled
          ? `no-bg:${segmentBackend || "?"}`
          : "cam-bg";
      fpsEl.textContent = `${fpsValue} FPS · ${bg} · ${canvas.width}×${canvas.height}`;
      fpsEl.style.color =
        fpsValue >= 50
          ? "#6ee7b7"
          : fpsValue >= 28
            ? "#fcd34d"
            : "#f87171";
    }
  }
}

function renderLoop() {
  tickFps();
  tickMatrix();
  frameIndex++;

  if (videoEl.readyState >= 2 && handLandmarker) {
    const nowMs = performance.now();
    if (frameIndex % PERF.detectEveryN === 0 || !lastHandResult) {
      if (nowMs > lastDetectMs) {
        const handTs = Math.max(nowMs, lastHandTs + 1);
        lastHandTs = handTs;
        lastHandResult = handLandmarker.detectForVideo(videoEl, handTs);
        if (imageSegmenter && removeBgEnabled) {
          updatePersonMask(handTs + 16);
        }
        lastDetectMs = nowMs;
      }
    }
    processFrame(lastHandResult);
  }

  requestAnimationFrame(renderLoop);
}

function showLoaderError(message) {
  loaderText.textContent = message;
  loaderText.style.color = "#e0533d";
  loaderRetry.classList.remove("hidden");
}

function resetLoaderUI() {
  loadingOverlay.classList.remove("hidden");
  loaderText.style.color = "";
  loaderText.textContent = "Đang tải J.A.R.V.I.S + mô hình tay…";
  loaderRetry.classList.add("hidden");
  errorBanner.style.display = "none";
}

// Toggle nền: phím B
window.addEventListener("keydown", (e) => {
  if (e.key === "b" || e.key === "B") {
    removeBgEnabled = !removeBgEnabled;
    statusText.textContent = removeBgEnabled
      ? "Xóa nền: BẬT"
      : "Xóa nền: TẮT (hiện cam)";
  }
});

function waitFrame() {
  return new Promise((r) => requestAnimationFrame(() => r()));
}

/** Warmup xóa nền: chạy vài frame segmenter trước khi vào UI */
async function warmupSegmenter(frames = 6) {
  if (!segmentOk || !removeBgEnabled) return;
  loaderText.textContent = `Warmup xóa nền (${segmentBackend})…`;
  for (let i = 0; i < frames; i++) {
    await waitFrame();
    if (videoEl.readyState < 2) continue;
    updatePersonMask(performance.now());
    // legacy send là async qua onResults — đợi thêm 1 frame
    if (segmentBackend === "legacy") await waitFrame();
  }
}

async function boot() {
  resetLoaderUI();
  initMatrix();
  let settled = false;
  const watchdog = setTimeout(() => {
    if (!settled) showLoaderError("Tải quá lâu. Kiểm tra mạng (CDN MediaPipe/Three).");
  }, 45000);

  try {
    loaderText.textContent = "Mở camera…";
    if (!videoEl.srcObject) await initWebcam();

    loaderText.textContent = "Tải Hand + Selfie Segmenter (xóa nền)…";
    const { hand, segmenter } = await initModels();
    handLandmarker = hand;
    imageSegmenter = segmenter;

    // Fallback nếu tasks-vision + .tflite fail → package cũ (jsDelivr)
    if (!segmentOk) {
      loaderText.textContent = "Fallback: legacy Selfie Segmentation…";
      try {
        legacySelfie = await withTimeout(
          initLegacySelfieSegmenter(),
          30000,
          "Legacy selfie timeout",
        );
        segmentOk = true;
        segmentBackend = "legacy";
        console.info("[PortalCam] Segmenter OK · legacy selfie_segmentation");
      } catch (e) {
        console.warn("[PortalCam] Legacy segmenter cũng fail — giữ nền cam", e);
        segmentOk = false;
        segmentBackend = null;
      }
    }

    if (segmentOk) {
      await warmupSegmenter(8);
    }

    loaderText.textContent = "Khởi tạo lõi Quantum J.A.R.V.I.S…";
    jarvis = createJarvisCore({ size: 480, quality: "hand" });
    jarvis.tick();

    settled = true;
    clearTimeout(watchdog);
    loadingOverlay.classList.add("hidden");
    const bgHint = segmentOk
      ? `nền ảo OK (${segmentBackend})`
      : "nền cam (segmenter fail)";
    statusText.textContent = `Sẵn sàng · xòe 5 ngón = lõi · 2 tay = hố đen · ${bgHint}`;
    requestAnimationFrame(renderLoop);
  } catch (err) {
    settled = true;
    clearTimeout(watchdog);
    if (err?.name === "NotAllowedError") showLoaderError("Chưa cấp quyền camera.");
    else showLoaderError(err?.message || "Lỗi khởi động.");
  }
}

loaderRetry.addEventListener("click", () => boot());
boot();
