# gradio-camera-quickstart 🎥🤖

A minimal, clean QuickStart repository designed for learning **Gradio's live video feed capabilities**. This repository demonstrates real-time frame capture from connected physical hardware cameras (UVC/USB) using OpenCV, displayed inside a minimal Gradio web UI. 

It serves as an instructional stepping stone for developers preparing to integrate **Vision-Language-Action (VLA)** robotic foundation models (such as OpenVLA, Octo, or RT-1) with real-time browser supervision interfaces.

---

## 📁 Repository Structure

```text
gradio-camera-quickstart/
├── pixi.toml          # Pixi workspace and dependency manifest (Python 3.12, Gradio, OpenCV, NumPy, Ruff)
├── .gitignore         # Configured Python and Pixi ignore rules (.pixi, __pycache__, etc.)
├── LICENSE            # Standard Apache License 2.0
├── README.md          # Project documentation and streaming architecture breakdown
└── app.py             # Minimal live UVC camera streaming application with inline VLA tutorial comments
```

---

## 🛠️ Environment Setup

This project uses [pixi](https://pixi.sh/) for ultra-fast, cross-platform package management and environment isolation.

### 1. Install Dependencies
To create the isolated Python 3.12 virtual environment and install all core dependencies (`gradio`, `opencv-python`, `numpy`, and `ruff`), run:

```bash
pixi install
```

---

## 🚀 Launching the Application

To start the Gradio live streaming server, execute:

```bash
pixi run python app.py
```
*(Or use the pre-configured pixi task shortcut: `pixi run start`)*

Once launched, navigate your browser to **http://127.0.0.1:7860**. The minimal interface displays the live camera feed along with a video source selection dropdown.

> [!NOTE]
> **Cross-Platform Hardware Identification & Interactive Controls:** The application cleanly isolates hardware device enumeration across different operating systems: on **macOS**, it queries Apple's native **AVFoundation** framework (sorting devices identically to OpenCV's internal `uniqueID` ordering); on **Linux**, it inspects **Video4Linux (V4L2)** sysfs entries; and on **Windows**, it delegates to active hardware probing placeholders. The UI includes interactive controls to select **Capture Resolution & Aspect Ratio** (eliminating zoomed-in/cropped webcam feeds by activating hardware **Motion JPEG (MJPG)** compression at up to 4:3 uncropped resolutions) and a **Target Frame Rate (FPS)** slider to customize streaming fluidity.

---

## 🔬 How Gradio Video Streaming Operates (VLA Primer)

Understanding how Gradio transports high-frequency video streams under the hood is critical before adding compute-heavy Vision-Language-Action (VLA) inference loops.

### 1. Server-Side Generator Streams (Our Implementation)
In hardware robotic control and server-side VLA deployments, cameras are connected via USB/UVC directly to the inference machine. In `app.py`, we implement an **OpenCV Stream Loop Function** (`stream_uvc_camera`):
- **Continuous Yielding:** Instead of a simple return statement, the Python function acts as an infinite generator (`while True: yield frame`).
- **Server-Sent Events (SSE) & WebSockets:** When an output `gr.Image` is bound to a generator via `demo.load()`, Gradio registers an asynchronous event listener. Each time Python yields an `RGB` NumPy array, Gradio serializes the frame in memory and pushes it across the open buffer connection.
- **Client-Side Replacement:** The browser receives each video frame packet and replaces the existing `<img>` buffer directly in DOM memory. This provides smooth playback without creating thousands of distinct HTTP GET requests or memory leakage.
- **Two-Stage Instant Source & Parameter Switching:** When an event listener directly triggers a generator function over an open SSE connection, consecutive client updates can get blocked by frontend socket concurrency rules. To guarantee zero-latency switching between camera options, resolutions, or framerates without requiring server restarts or manual refreshing, our controls use a **Two-Stage Switching Pattern**: `.change()` first fires a lightning-fast `<1ms` non-streaming function (`prepare_stream_switch`) that invalidates an atomic stream token and immediately terminates the running capture loop, before initiating the newly configured video stream inside a subsequent `.then()` block.

### 2. The VLA Integration Blueprint
When you are ready to embed your VLA robot models into this stream loop, simply insert your inference step before yielding:

```python
while True:
    ret, frame_bgr = cap.read()
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    
    # 1. Prepare visual observation for the VLA model
    observation = vla_preprocessor(frame_rgb)
    
    # 2. Predict robot action token trajectory
    actions = vla_model.predict(observation, instruction="pick up the red block")
    
    # 3. Optional: Annotate frame with planned action overlay before streaming to UI
    annotated_frame = overlay_action_waypoints(frame_rgb, actions)
    
    # 4. Stream real-time supervision back to Gradio UI
    yield annotated_frame
```

### 3. Alternative: Browser-Based Webcam Capture
If you ever need to capture video directly from a client user's webcam rather than a server-attached UVC hardware device, Gradio offers a native frontend stream interface:
```python
gr.Image(sources=["webcam"], streaming=True)
```
When configured this way, WebRTC Media Devices capture frames in the browser and stream them over a WebSocket *to* your Python backend, triggering your processing function once per incoming frame buffer.

---

## 🧪 Developer Tools

To check code quality and formatting with `ruff` (included as a dev feature):

```bash
# Run syntax and linter checks
pixi run lint

# Format code automatically
pixi run format
```
