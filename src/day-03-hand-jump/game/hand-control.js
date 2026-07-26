/**
 * Day 03 — MediaPipe Hands → jump (same as Space).
 *
 * Gesture: PINCH (thumb + index tip close) edge-trigger = one jump.
 * Draws hand skeleton on a canvas over the webcam preview.
 */

const LM = {
  WRIST: 0,
  THUMB_CMC: 1,
  THUMB_MCP: 2,
  THUMB_IP: 3,
  THUMB_TIP: 4,
  INDEX_MCP: 5,
  INDEX_PIP: 6,
  INDEX_DIP: 7,
  INDEX_TIP: 8,
  MIDDLE_MCP: 9,
  MIDDLE_PIP: 10,
  MIDDLE_DIP: 11,
  MIDDLE_TIP: 12,
  RING_MCP: 13,
  RING_PIP: 14,
  RING_DIP: 15,
  RING_TIP: 16,
  PINKY_MCP: 17,
  PINKY_PIP: 18,
  PINKY_DIP: 19,
  PINKY_TIP: 20,
};

/** MediaPipe hand connections (skeleton edges). */
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

function dist2(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/**
 * Sensitive pinch: thumb tip ↔ index tip relative to hand size.
 * Loose threshold so light chụm still counts.
 */
function isPinching(landmarks) {
  const wrist = landmarks[LM.WRIST];
  const midMcp = landmarks[LM.MIDDLE_MCP];
  const handSize = Math.max(dist2(wrist, midMcp), 0.04);
  const pinchDist = dist2(landmarks[LM.THUMB_TIP], landmarks[LM.INDEX_TIP]);
  // ~0.55 of palm span — easy to trigger
  return pinchDist < handSize * 0.58;
}

function pinchStrength(landmarks) {
  const wrist = landmarks[LM.WRIST];
  const midMcp = landmarks[LM.MIDDLE_MCP];
  const handSize = Math.max(dist2(wrist, midMcp), 0.04);
  const pinchDist = dist2(landmarks[LM.THUMB_TIP], landmarks[LM.INDEX_TIP]);
  // 1 = fully pinched, 0 = open
  return Math.max(0, Math.min(1, 1 - pinchDist / (handSize * 0.9)));
}

async function createLandmarker(delegate) {
  const vision = await import(
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm'
  );
  const { FilesetResolver, HandLandmarker } = vision;
  const fileset = await FilesetResolver.forVisionTasks(
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'
  );
  return HandLandmarker.createFromOptions(fileset, {
    baseOptions: {
      modelAssetPath:
        'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
      delegate,
    },
    runningMode: 'VIDEO',
    numHands: 1,
    minHandDetectionConfidence: 0.4,
    minHandPresenceConfidence: 0.4,
    minTrackingConfidence: 0.4,
  });
}

function ensureOverlayCanvas(video) {
  const wrap = document.getElementById('hand-cam-wrap');
  if (!wrap || !video) return null;

  let canvas = document.getElementById('hand-overlay');
  if (!canvas) {
    canvas = document.createElement('canvas');
    canvas.id = 'hand-overlay';
    wrap.appendChild(canvas);
  }

  // Match display box; draw in video intrinsic resolution
  const w = video.videoWidth || 640;
  const h = video.videoHeight || 480;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  return canvas;
}

/**
 * Draw skeleton. Video CSS is scaleX(-1) mirrored; canvas sits on top
 * with the same mirror so we draw in video-normalized coords as-is.
 */
function drawSkeleton(ctx, landmarks, w, h, pinching) {
  ctx.clearRect(0, 0, w, h);
  if (!landmarks?.length) return;

  const line = pinching ? 'rgba(80, 255, 140, 0.95)' : 'rgba(255, 200, 120, 0.9)';
  const joint = pinching ? 'rgba(120, 255, 180, 1)' : 'rgba(255, 230, 180, 1)';

  ctx.lineWidth = Math.max(2, w * 0.008);
  ctx.lineCap = 'round';
  ctx.strokeStyle = line;

  for (const [a, b] of HAND_CONNECTIONS) {
    const pa = landmarks[a];
    const pb = landmarks[b];
    ctx.beginPath();
    ctx.moveTo(pa.x * w, pa.y * h);
    ctx.lineTo(pb.x * w, pb.y * h);
    ctx.stroke();
  }

  for (let i = 0; i < landmarks.length; i++) {
    const p = landmarks[i];
    const r =
      i === LM.THUMB_TIP || i === LM.INDEX_TIP
        ? Math.max(4, w * 0.014)
        : Math.max(2.5, w * 0.009);
    ctx.beginPath();
    ctx.fillStyle =
      i === LM.THUMB_TIP || i === LM.INDEX_TIP
        ? pinching
          ? '#5dff9a'
          : '#ff6b4a'
        : joint;
    ctx.arc(p.x * w, p.y * h, r, 0, Math.PI * 2);
    ctx.fill();
  }

  // pinch line between thumb & index
  const t = landmarks[LM.THUMB_TIP];
  const ix = landmarks[LM.INDEX_TIP];
  ctx.beginPath();
  ctx.strokeStyle = pinching ? 'rgba(80,255,140,0.95)' : 'rgba(255,100,80,0.7)';
  ctx.lineWidth = Math.max(2, w * 0.01);
  ctx.setLineDash(pinching ? [] : [6, 4]);
  ctx.moveTo(t.x * w, t.y * h);
  ctx.lineTo(ix.x * w, ix.y * h);
  ctx.stroke();
  ctx.setLineDash([]);
}

/**
 * @param {{ onAction: () => void, statusEl?: HTMLElement | null }} opts
 */
export async function startHandControl({ onAction, statusEl = null }) {
  const setStatus = (t) => {
    if (statusEl) statusEl.textContent = t;
  };

  setStatus('hand: loading model…');

  let landmarker;
  try {
    landmarker = await createLandmarker('GPU');
  } catch (e) {
    console.warn('Hand GPU failed, retry CPU', e);
    landmarker = await createLandmarker('CPU');
  }

  const video = document.getElementById('hand-cam');
  if (!video) {
    setStatus('hand: no #hand-cam video');
    return;
  }

  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
    audio: false,
  });
  video.srcObject = stream;
  await video.play();

  // Wait for dimensions
  if (!video.videoWidth) {
    await new Promise((resolve) => {
      video.onloadedmetadata = () => resolve();
    });
  }

  let lastPinching = false;
  let lastTs = 0;
  let cooldownUntil = 0;
  // short cooldown = snappier jumps
  const COOLDOWN_MS = 160;

  setStatus('hand: chụm ngón cái + trỏ = nhảy');

  const loop = () => {
    const now = performance.now();
    const canvas = ensureOverlayCanvas(video);
    const ctx = canvas?.getContext('2d');

    if (video.readyState >= 2) {
      const ts = Math.max(now, lastTs + 1);
      lastTs = ts;
      let result = null;
      try {
        result = landmarker.detectForVideo(video, ts);
      } catch {
        result = null;
      }

      const lm = result?.landmarks?.[0] ?? null;
      const pinching = lm ? isPinching(lm) : false;
      const strength = lm ? pinchStrength(lm) : 0;

      if (canvas && ctx) {
        drawSkeleton(ctx, lm, canvas.width, canvas.height, pinching);
      }

      // edge: not-pinch → pinch = one jump (nhạy)
      if (pinching && !lastPinching && now >= cooldownUntil) {
        onAction?.();
        cooldownUntil = now + COOLDOWN_MS;
        setStatus('hand: JUMP ✦  (chụm)');
      } else if (pinching) {
        setStatus(`hand: đang chụm (${Math.round(strength * 100)}%) · mở tay để re-arm`);
      } else if (lm) {
        setStatus('hand: tracking · chụm cái+trỏ để nhảy');
      } else {
        setStatus('hand: đưa tay vào camera');
        if (canvas && ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
      }

      lastPinching = pinching;
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}
