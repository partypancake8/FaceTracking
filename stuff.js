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
    })
    .catch((err) => {
      console.error("Error accessing webcam", err);
      webcamRunning = false;
      if (enableWebcamButton) {
        enableWebcamButton.innerText = "ENABLE WEBCAM";
      }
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
const EXPRESSION_BASELINE = 0.15;

async function predictWebcam() {
  if (!video || !canvasElement || !canvasCtx || !drawingUtils) {
    return;
  }
  const radio = video.videoHeight / video.videoWidth;
  video.style.width = videoWidth + "px";
  video.style.height = videoWidth * radio + "px";
  canvasElement.style.width = videoWidth + "px";
  canvasElement.style.height = videoWidth * radio + "px";
  canvasElement.width = video.videoWidth;
  canvasElement.height = video.videoHeight;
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

  const normalized = normalizeScores(scores);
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
    .map(
      ({ name, score }) => `
      <li>
        <span>${name}</span>
        <span>${Math.round(score * 100)}%</span>
      </li>`
    )
    .join("");
}

function normalizeScores(entries) {
  const total = entries.reduce((acc, item) => acc + item.score, 0) || 1;
  return entries
    .map((item) => ({ ...item, score: item.score / total }))
    .sort((a, b) => b.score - a.score);
}
