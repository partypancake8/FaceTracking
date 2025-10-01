// Copyright 2023 The MediaPipe Authors.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//      http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import vision from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3";

const { FaceLandmarker, FilesetResolver, DrawingUtils } = vision;
const demosSection = document.getElementById("demos");
const videoBlendShapes = document.getElementById("video-blend-shapes");
const expressionLabel = document.getElementById("expression-label");
const expressionScoresList = document.getElementById("expression-scores");
const expressionChartCanvas = document.getElementById("expressionChart");
const expressionLegend = document.getElementById("expressionLegend");
const blinkCountEl = document.getElementById("blinkCount");
const blinkRateEl = document.getElementById("blinkRate");
const blinkStatusEl = document.getElementById("blinkStatus");

let faceLandmarker;
let runningMode = "IMAGE";
let enableWebcamButton;
let webcamRunning = false;
let webcamStream;
const videoWidth = 480;

// Before we can use HandLandmarker class we must wait for it to finish
// loading. Machine Learning models can be large and take a moment to
// get everything needed to run.
async function createFaceLandmarker() {
  try {
    const filesetResolver = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
    );

    faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        delegate: "GPU"
      },
      outputFaceBlendshapes: true,
      runningMode,
      numFaces: 1
    });

    if (demosSection) {
      demosSection.classList.remove("invisible");
    }
  } catch (error) {
    console.error("Failed to initialize MediaPipe FaceLandmarker", error);
  }
}
createFaceLandmarker();

/********************************************************************
// Webcam demo: Continuously grab frames from webcam stream and detect.
********************************************************************/

const video = document.getElementById("webcam");
const canvasElement = document.getElementById("output_canvas");
const canvasCtx = canvasElement ? canvasElement.getContext("2d") : null;
const videoPlaceholder = document.getElementById("video-placeholder");

// Check if webcam access is supported.
function hasGetUserMedia() {
  return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
}

// If webcam supported, add event listener to button for when user
// wants to activate it.
if (hasGetUserMedia()) {
  enableWebcamButton = document.getElementById("webcamButton");
  if (enableWebcamButton) {
    enableWebcamButton.addEventListener("click", enableCam);
  }
} else {
  console.warn("getUserMedia() is not supported by your browser");
}

// Enable the live webcam view and start detection.
function enableCam(event) {
  if (!faceLandmarker) {
    console.log("Wait! faceLandmarker not loaded yet.");
    return;
  }

  webcamRunning = !webcamRunning;

  if (enableWebcamButton) {
    enableWebcamButton.innerText = webcamRunning
      ? "DISABLE WEBCAM"
      : "ENABLE WEBCAM";
  }

  if (!webcamRunning) {
    if (webcamStream) {
      webcamStream.getTracks().forEach((track) => track.stop());
      webcamStream = null;
    }
    if (video) {
      video.pause();
      video.srcObject = null;
      video.removeEventListener("loadeddata", predictWebcam);
    }
    if (expressionLabel) {
      expressionLabel.textContent = "Webcam disabled";
    }
    if (expressionScoresList) {
      expressionScoresList.innerHTML = "";
    }
    return;
  }

  // getUsermedia parameters.
  const constraints = {
    video: true
  };

  // Activate the webcam stream.
  navigator.mediaDevices
    .getUserMedia(constraints)
    .then((stream) => {
      webcamStream = stream;
      if (!video) {
        return;
      }
      video.srcObject = stream;
      video.removeEventListener("loadeddata", predictWebcam);
      video.addEventListener("loadeddata", predictWebcam);
      video.onplaying = () => {
        if (videoPlaceholder) videoPlaceholder.style.display = "none";
      };
    })
    .catch((err) => {
      console.error("Error accessing webcam", err);
      webcamRunning = false;
      if (enableWebcamButton) {
        enableWebcamButton.innerText = "ENABLE WEBCAM";
      }
      if (videoPlaceholder) videoPlaceholder.textContent = "Webcam access denied";
    });
}

let lastVideoTime = -1;
let results;
const drawingUtils = canvasCtx ? new DrawingUtils(canvasCtx) : null;
const EXPRESSION_WEIGHTS = {
  Happy: {
    mouthSmileLeft: 1.0,
    mouthSmileRight: 1.0,
    cheekPuff: 0.2,
    eyeSquintLeft: 0.4,
    eyeSquintRight: 0.4
  },
  Sad: {
    mouthFrownLeft: 0.9,
    mouthFrownRight: 0.9,
    browInnerUp: -0.3,
    mouthPressLeft: 0.4,
    mouthPressRight: 0.4
  },
  Angry: {
    browDownLeft: 1.0,
    browDownRight: 1.0,
    mouthPressLeft: 0.5,
    mouthPressRight: 0.5,
    eyeSquintLeft: 0.3,
    eyeSquintRight: 0.3
  },
  Surprised: {
    browInnerUp: 0.9,
    browOuterUpLeft: 0.8,
    browOuterUpRight: 0.8,
    jawOpen: 1.0,
    eyeWideLeft: 0.6,
    eyeWideRight: 0.6
  },
  Disgusted: {
    noseSneerLeft: 1.0,
    noseSneerRight: 1.0,
    mouthUpperUpLeft: 0.5,
    mouthUpperUpRight: 0.5
  }
};
// Sensitivity tuning: lower baseline so expressions trigger sooner
const EXPRESSION_BASELINE = 0.08;
// Temperature controls sharpness when normalizing ( >1 exaggerates differences )
const EXPRESSION_TEMPERATURE = 1.35;

// Graph config
const GRAPH_HISTORY_SECONDS = 20; // window length approx
const GRAPH_TARGET_FPS = 15; // sample rate for graph (Hz)
const GRAPH_MAX_POINTS = GRAPH_HISTORY_SECONDS * GRAPH_TARGET_FPS;
const GRAPH_COLORS = {
  Happy: "#ffd166",
  Sad: "#118ab2",
  Angry: "#ef476f",
  Surprised: "#06d6a0",
  Disgusted: "#a061d1",
  Neutral: "#999999"
};

let graphLastSampleTime = 0;
const expressionHistory = []; // array of { t, scores: {Name: value}}

// Blink detection state
let blinkCount = 0;
let blinkWindow = []; // timestamps (ms) of blinks
let isBlinking = false;
const BLINK_CLOSE_THRESHOLD = 0.55; // score above this suggests closed
const BLINK_OPEN_THRESHOLD = 0.25; // drop back below to re-arm
const BLINK_MIN_DURATION_MS = 40; // avoid micro flickers
let blinkStartTime = 0;

function updateBlinkMetrics(shapeMap) {
  if (!shapeMap) return;
  // Typical MediaPipe blendshape names: eyeBlinkLeft / eyeBlinkRight OR eyeSquint; we try variants.
  const left =
    shapeMap.get("eyeBlinkLeft") ?? shapeMap.get("eyeSquintLeft") ?? 0;
  const right =
    shapeMap.get("eyeBlinkRight") ?? shapeMap.get("eyeSquintRight") ?? 0;
  const avg = (left + right) / 2;
  const now = performance.now();

  if (!isBlinking && avg >= BLINK_CLOSE_THRESHOLD) {
    isBlinking = true;
    blinkStartTime = now;
    if (blinkStatusEl) blinkStatusEl.textContent = "Status: closing";
  } else if (isBlinking && avg <= BLINK_OPEN_THRESHOLD) {
    const duration = now - blinkStartTime;
    if (duration >= BLINK_MIN_DURATION_MS) {
      blinkCount++;
      blinkWindow.push(now);
      if (blinkCountEl) blinkCountEl.textContent = String(blinkCount);
    }
    isBlinking = false;
    if (blinkStatusEl) blinkStatusEl.textContent = "Status: open";
  }

  // Prune old blinks (older than 60s)
  const cutoff = now - 60000;
  while (blinkWindow.length && blinkWindow[0] < cutoff) {
    blinkWindow.shift();
  }
  const perMinute = (blinkWindow.length * 60000) / (now - (blinkWindow[0] || now));
  if (blinkRateEl && isFinite(perMinute)) {
    blinkRateEl.textContent = perMinute.toFixed(1);
  }
  if (blinkStatusEl && isBlinking) {
    blinkStatusEl.textContent = "Status: closed";
  }
}

function ensureLegend(names) {
  if (!expressionLegend) return;
  if (expressionLegend.dataset.rendered === "true") return;
  expressionLegend.innerHTML = names
    .map(
      (n) => `
      <div class="legend-item"><span class="swatch" style="background:${
        GRAPH_COLORS[n] || "#ccc"
      }"></span>${n}</div>`
    )
    .join("");
  expressionLegend.dataset.rendered = "true";
}

function addHistorySample(scoresArr) {
  const now = performance.now();
  if (now - graphLastSampleTime < 1000 / GRAPH_TARGET_FPS) return; // throttle
  graphLastSampleTime = now;
  const entry = { t: now, scores: {} };
  scoresArr.forEach((s) => (entry.scores[s.name] = s.score));
  expressionHistory.push(entry);
  while (expressionHistory.length > GRAPH_MAX_POINTS) {
    expressionHistory.shift();
  }
}

function drawExpressionGraph() {
  if (!expressionChartCanvas) return;
  const ctx = expressionChartCanvas.getContext("2d");
  if (!ctx) return;
  const W = expressionChartCanvas.width;
  const H = expressionChartCanvas.height;
  ctx.clearRect(0, 0, W, H);

  if (expressionHistory.length < 2) {
    ctx.fillStyle = "#6b7c85";
    ctx.font = "12px system-ui, sans-serif";
    ctx.fillText("Collecting data…", 10, H - 10);
    return;
  }

  const now = performance.now();
  const minTime = now - GRAPH_HISTORY_SECONDS * 1000;
  const visible = expressionHistory.filter((e) => e.t >= minTime);
  if (!visible.length) return;
  const firstTime = visible[0].t;
  const lastTime = visible[visible.length - 1].t;
  const timeSpan = lastTime - firstTime || 1;

  // grid
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#1d353c";
  const horizontalLines = 4;
  for (let i = 0; i <= horizontalLines; i++) {
    const y = (H * i) / horizontalLines;
    ctx.beginPath();
    ctx.moveTo(0, y + 0.5);
    ctx.lineTo(W, y + 0.5);
    ctx.stroke();
  }
  ctx.fillStyle = "#5f7d85";
  ctx.font = "10px system-ui, sans-serif";
  ctx.fillText("1.0", 2, 10);
  ctx.fillText("0.0", 2, H - 4);

  // expressions to plot
  const names = Object.keys(GRAPH_COLORS);
  names.forEach((name) => {
    ctx.beginPath();
    ctx.lineWidth = 2;
    ctx.strokeStyle = GRAPH_COLORS[name];
    let started = false;
    visible.forEach((e) => {
      const x = ((e.t - firstTime) / timeSpan) * (W - 10) + 5;
      const val = e.scores[name] ?? 0;
      const y = H - val * (H - 10) - 5;
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    });
    ctx.stroke();
  });
}

async function predictWebcam() {
  if (!video || !canvasElement || !canvasCtx || !drawingUtils) {
    return;
  }
  if (video.videoWidth && video.videoHeight) {
    canvasElement.width = video.videoWidth;
    canvasElement.height = video.videoHeight;
  }
  canvasCtx.save();
  canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
  // Now let's start detecting the stream.
  if (runningMode === "IMAGE") {
    runningMode = "VIDEO";
    await faceLandmarker.setOptions({ runningMode: runningMode });
  }
  let startTimeMs = performance.now();
  if (lastVideoTime !== video.currentTime) {
    lastVideoTime = video.currentTime;
    results = faceLandmarker.detectForVideo(video, startTimeMs);
  }
  if (results && results.faceLandmarks) {
    for (const landmarks of results.faceLandmarks) {
      drawingUtils.drawConnectors(
        landmarks,
        FaceLandmarker.FACE_LANDMARKS_TESSELATION,
        { color: "#C0C0C070", lineWidth: 1 }
      );
      drawingUtils.drawConnectors(
        landmarks,
        FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE,
        { color: "#FF3030" }
      );
      drawingUtils.drawConnectors(
        landmarks,
        FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW,
        { color: "#FF3030" }
      );
      drawingUtils.drawConnectors(
        landmarks,
        FaceLandmarker.FACE_LANDMARKS_LEFT_EYE,
        { color: "#30FF30" }
      );
      drawingUtils.drawConnectors(
        landmarks,
        FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW,
        { color: "#30FF30" }
      );
      drawingUtils.drawConnectors(
        landmarks,
        FaceLandmarker.FACE_LANDMARKS_FACE_OVAL,
        { color: "#E0E0E0" }
      );
      drawingUtils.drawConnectors(
        landmarks,
        FaceLandmarker.FACE_LANDMARKS_LIPS,
        { color: "#E0E0E0" }
      );
      drawingUtils.drawConnectors(
        landmarks,
        FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS,
        { color: "#FF3030" }
      );
      drawingUtils.drawConnectors(
        landmarks,
        FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS,
        { color: "#30FF30" }
      );
    }
  }
  canvasCtx.restore();
  const blendShapes = results && results.faceBlendshapes;
  drawBlendShapes(videoBlendShapes, blendShapes);
  updateExpressions(blendShapes);

  // Call this function again to keep predicting when the browser is ready.
  if (webcamRunning === true) {
    window.requestAnimationFrame(predictWebcam);
  }
}

function drawBlendShapes(el, blendShapes = []) {
  if (!el || !blendShapes.length) {
    return;
  }
  
  const topShapeItems = blendShapes[0].categories
    .slice()
    .sort((a, b) => b.score - a.score)
    .slice(0, 10);

  const htmlMaker = topShapeItems
    .map((shape) => {
      const percent = Math.max(shape.score, 0) * 100;
      return `
      <li class="blend-shapes-item">
        <span class="blend-shapes-label">${
          shape.displayName || shape.categoryName
        }</span>
        <span class="blend-shapes-value" style="--fill:${percent.toFixed(1)}%">${percent.toFixed(1)}%</span>
      </li>`;
    })
    .join("");

  el.innerHTML = htmlMaker;
}

function updateExpressions(blendShapes = []) {
  if (!expressionLabel || !expressionScoresList) {
    return;
  }

  if (!blendShapes.length) {
    expressionLabel.textContent = "Waiting for webcam…";
    expressionScoresList.innerHTML = "";
    return;
  }

  const shapeMap = new Map(
    blendShapes[0].categories.map((shape) => [shape.categoryName, shape.score])
  );

  // Blink detection prior to expression normalization (raw scores)
  updateBlinkMetrics(shapeMap);

  const scores = Object.entries(EXPRESSION_WEIGHTS).map(([name, weights]) => {
    let score = 0;
    let weightSum = 0;
    Object.entries(weights).forEach(([shapeName, weight]) => {
      const blendScore = shapeMap.get(shapeName) || 0;
      score += blendScore * weight;
      weightSum += Math.abs(weight);
    });
    score = weightSum ? score / weightSum : 0;
    return { name, score: Math.max(score, 0) };
  });

  // Add neutral baseline as catch-all
  const neutralScore = Math.max(
    0,
    1 -
      scores.reduce((acc, { score }) => acc + score, 0) /
        (scores.length || 1)
  );
  scores.push({ name: "Neutral", score: neutralScore });

  const normalized = normalizeScores(scores, EXPRESSION_TEMPERATURE);
  const dominant = normalized[0];

  expressionLabel.textContent =
    dominant && dominant.score > EXPRESSION_BASELINE
      ? `${dominant.name}`
      : "Neutral";
  if (dominant && dominant.score > EXPRESSION_BASELINE) {
    expressionLabel.textContent += ` · ${(dominant.score * 100).toFixed(0)}%`;
  }

  const displayScores = normalized.slice(0, 5);

  expressionScoresList.innerHTML = displayScores
    .map(({ name, score }) => {
      const color = GRAPH_COLORS[name] || "#64748b";
      const percent = Math.round(score * 100);
      const dominantClass = name === dominant.name ? " dominant-exp" : "";
      return `
        <li class="exp-item${dominantClass}" data-exp="${name}">
          <span class="exp-left"><span class="exp-dot" style="--exp-color:${color}"></span>${name}</span>
          <span class="exp-value">${percent}%</span>
        </li>`;
    })
    .join("");

  // Color the dominant expression label via inline style (non-destructive)
  if (dominant && GRAPH_COLORS[dominant.name]) {
    expressionLabel.style.color = GRAPH_COLORS[dominant.name];
  } else {
    expressionLabel.style.color = "#111";
  }

  // History & graph
  ensureLegend(Object.keys(GRAPH_COLORS));
  addHistorySample(normalized);
  drawExpressionGraph();
}

function normalizeScores(entries, temperature = 1) {
  // Apply temperature scaling (softmax-like sharpening without exp for stability)
  const powered = entries.map((e) => ({ ...e, score: Math.pow(e.score, temperature) }));
  const total = powered.reduce((acc, item) => acc + item.score, 0) || 1;
  return powered
    .map((item) => ({ ...item, score: item.score / total }))
    .sort((a, b) => b.score - a.score);
}
