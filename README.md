# Live Facial Expression Tracker

Real-time webcam facial landmarking and expression inference powered by the MediaPipe Tasks Face Landmarker. This project includes:

- `face.html` – webcam-centric UI with expression dashboard
- `stuff.js` – JavaScript that boots the MediaPipe model, renders landmarks, and classifies expressions
- `style.css` – styling for the video viewport and insights panel

## Prerequisites

- A modern browser that supports `getUserMedia` (Chrome, Edge, Safari, or Firefox)
- A webcam (built-in or USB)
- VS Code with either the [Live Server](https://marketplace.visualstudio.com/items?itemName=ritwickdey.LiveServer) extension **or** Node.js installed so you can run a static server

> **Why you need a server:** Browsers block webcam access for `file://` URLs. Serving the files from `http://localhost` (or `https://`) keeps everything secure and lets the MediaPipe WASM assets load correctly.

## Run from VS Code (recommended)

1. Open this folder in VS Code (`File → Open Folder…`).
2. Install the *Live Server* extension if you don't already have it.
3. Right-click `face.html` in the Explorer and choose **Open with Live Server**.
4. Your browser will open to `http://127.0.0.1:5500/face.html` (port may vary). Grant the webcam permission when prompted.
5. Click **ENABLE WEBCAM** in the page to start live face tracking. The overlay canvas should follow your facial landmarks while the right-hand dashboard reports dominant expressions and top blendshapes in real time.

## Alternative: use a lightweight local server

If you prefer not to use the Live Server extension, launch a simple static server from the workspace root:

```bash
npx serve .
```

Then open the printed URL (usually `http://localhost:3000/face.html`) in your browser and enable the webcam.

## Tips

- If you see a blank page, wait a few seconds for the MediaPipe WASM files to download.
- To stop streaming, click **DISABLE WEBCAM**; this also releases the webcam hardware.
- Dominant expression switching is based on MediaPipe blendshape scores. Try smiling, frowning, or widening your eyes to see the changes.
- The expression history panel plots normalized scores (temperature-scaled) for the past ~20 seconds; Neutral may still appear when no strong signal is present.
 - Blink counter and per‑minute rate are derived from eye blink blendshape signals with hysteresis filtering (close/open thresholds) and a rolling 60s window.

Enjoy exploring real-time face tracking! :)
