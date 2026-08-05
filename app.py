"""
gradio-camera-quickstart: A minimal QuickStart for learning Gradio's live video feed capabilities.

This script demonstrates continuous real-time video frame capture from a connected UVC/USB hardware
camera (with interactive source selection via a dropdown) using OpenCV, displayed in a minimal Gradio web interface.
It serves as an introductory building block for developing Vision-Language-Action (VLA) model interfaces.
"""

import sys
import threading
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

# Synchronization lock and stream session token to ensure rapid, clean transitions during interactive
# dropdown switching without hardware bus lockouts or queuing delays.
_stream_lock = threading.Lock()
_current_stream_id = 0
_device_names: dict[int, str] = {}


def _enumerate_cameras_macos() -> list[tuple[str, int]]:
    """Enumerate hardware camera devices on macOS via AVFoundation.

    Queries Apple's AVFoundation framework and sorts returned devices by their
    uniqueID string to guarantee 1-to-1 matching with OpenCV's internal indexing order.

    Returns:
        List of tuples containing formatted dropdown labels and device index integers.
    """
    choices: list[tuple[str, int]] = []
    try:
        import AVFoundation as av

        devices = av.AVCaptureDevice.devicesWithMediaType_(
            av.AVMediaTypeVideo
        ) + av.AVCaptureDevice.devicesWithMediaType_(av.AVMediaTypeMuxed)
        # IMPORTANT: OpenCV's AVFoundation backend (cap_avfoundation.mm) internally sorts camera devices
        # by their uniqueID string. To match OpenCV's numerical capture indexing 1-to-1, we must sort identical to OpenCV!
        devices = sorted(devices, key=lambda d: str(d.uniqueID()))
        for idx, device in enumerate(devices):
            name = device.localizedName()
            _device_names[idx] = name
            choices.append((f"{name} (Index {idx})", idx))
    except (ImportError, AttributeError, RuntimeError, OSError) as e:
        print(
            f"[INFO] AVFoundation enumeration unavailable on macOS ({e}). Falling back to active probing..."
        )
        return _enumerate_cameras_fallback()
    return choices


def _enumerate_cameras_linux() -> list[tuple[str, int]]:
    """Enumerate physical video devices on Linux via Video4Linux (V4L2) sysfs.

    Inspects `/sys/class/video4linux` for video capture devices and extracts hardware
    names from sysfs entries without requiring external dependencies.

    Returns:
        List of tuples containing formatted dropdown labels and device index integers.
    """
    choices: list[tuple[str, int]] = []
    try:
        v4l_dir = Path("/sys/class/video4linux")
        if v4l_dir.exists():
            for dev_path in sorted(
                v4l_dir.glob("video*"),
                key=lambda p: (
                    int(p.name.replace("video", ""))
                    if p.name.replace("video", "").isdigit()
                    else p.name
                ),
            ):
                idx_str = dev_path.name.replace("video", "")
                if idx_str.isdigit():
                    idx = int(idx_str)
                    name_file = dev_path / "name"
                    if name_file.exists():
                        name = name_file.read_text(
                            encoding="utf-8", errors="ignore"
                        ).strip()
                    else:
                        name = f"Linux V4L2 Device (video{idx})"
                    # Verify camera device opens cleanly
                    cap = cv2.VideoCapture(idx)
                    if cap.isOpened():
                        _device_names[idx] = name
                        choices.append((f"{name} (Index {idx})", idx))
                        cap.release()
    except (OSError, RuntimeError, AttributeError, ValueError, PermissionError) as e:
        print(
            f"[INFO] Linux V4L2 sysfs enumeration error ({e}). Falling back to active probing..."
        )
    if not choices:
        return _enumerate_cameras_fallback()
    return choices


def _enumerate_cameras_windows() -> list[tuple[str, int]]:
    """Enumerate video capture devices on Windows.

    Delegates to active hardware probing as a fallback implementation for Windows environments.

    Returns:
        List of tuples containing formatted dropdown labels and device index integers.
    """
    return _enumerate_cameras_fallback()


def _enumerate_cameras_fallback() -> list[tuple[str, int]]:
    """Probe video capture hardware indices as a cross-platform fallback.

    Attempts to open OpenCV VideoCapture handles sequentially for indices 0 through 3.

    Returns:
        List of tuples containing formatted dropdown labels and device index integers.
    """
    choices: list[tuple[str, int]] = []
    for idx in range(4):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            name = f"Hardware Camera {idx}"
            _device_names[idx] = name
            choices.append((f"{name} (Index {idx})", idx))
            cap.release()
    return choices


def get_available_camera_choices() -> list[tuple[str, int]]:
    """Enumerate physical video capture devices across operating systems.

    Delegates to OS-specific enumeration functions based on `sys.platform` and adds
    placeholders for fallback states or synthetic mock test feeds.

    Returns:
        List of tuples containing formatted dropdown labels and device index integers.
    """
    _device_names.clear()
    choices: list[tuple[str, int]] = []

    if sys.platform == "darwin":
        choices = _enumerate_cameras_macos()
    elif sys.platform.startswith("linux"):
        choices = _enumerate_cameras_linux()
    elif sys.platform == "win32":
        choices = _enumerate_cameras_windows()
    else:
        choices = _enumerate_cameras_fallback()

    if not choices:
        _device_names[-2] = "No cameras detected"
        choices.append(
            ("🚫 No cameras detected (Connect device and click Refresh)", -2)
        )

    choices.append(("Synthetic Mock Test Feed", -1))
    return choices


def get_camera_name(index: int) -> str:
    """Retrieve the localized hardware device name for a given camera index.

    Args:
        index: Integer camera index or sentinel status value (-1 for mock, -2 for none).

    Returns:
        Human-readable hardware camera name or status string.
    """
    if index == -2:
        return "No Cameras Detected"
    if index < 0:
        return "Synthetic Mock Test Feed"
    return _device_names.get(index, f"Hardware Camera Index {index}")


def generate_mock_test_pattern(camera_index: int = -1) -> np.ndarray:
    """Generate an animated synthetic test pattern frame.

    Used when physical hardware is unavailable or when the synthetic mock feed is selected.

    Args:
        camera_index: Camera index being simulated. Defaults to -1.

    Returns:
        RGB image frame as a NumPy uint8 array of shape (480, 640, 3).
    """
    height, width = 480, 640
    t = time.time()
    # Create a simple animated gradient background
    x = np.linspace(0, 255, width)
    y = np.linspace(0, 255, height)
    xx, yy = np.meshgrid(x, y)
    frame = np.dstack(
        [
            (xx + (t * 50)) % 256,
            (yy + (t * 50)) % 256,
            np.full_like(xx, 128 + 127 * np.sin(t)),
        ]
    ).astype(np.uint8)

    # Overlay informational text
    cam_name = get_camera_name(camera_index)
    status_text = (
        f"{cam_name} (Index {camera_index}) Unavailable"
        if camera_index >= 0
        else "Synthetic Mock Test Feed Active"
    )
    cv2.putText(
        frame,
        status_text,
        (30, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Streaming Mock VLA Observation Feed",
        (30, 260),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Timestamp: {t:.2f}s",
        (30, 430),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 255, 200),
        1,
        cv2.LINE_AA,
    )
    return frame


def generate_no_camera_pattern() -> np.ndarray:
    """Generate a static instruction frame when no cameras are detected.

    Returns:
        RGB image frame as a NumPy uint8 array of shape (480, 640, 3).
    """
    height, width = 480, 640
    frame = np.full((height, width, 3), (35, 30, 35), dtype=np.uint8)
    frame[0:60, :] = (60, 45, 55)

    cv2.putText(
        frame,
        "VLA QUICKSTART: HARDWARE DETECTION",
        (25, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (230, 220, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        "No Hardware Cameras Detected",
        (40, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (100, 140, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        "1. Connect a physical USB/UVC camera to your machine.",
        (40, 250),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "2. Click '🔄 Refresh Camera List' above to rescan.",
        (40, 290),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "3. Or switch to 'Synthetic Mock Test Feed' in dropdown.",
        (40, 330),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (200, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return frame


def generate_loading_pattern(
    camera_index: int, status_message: str = "Connecting to source..."
) -> np.ndarray:
    """Generate a visual loading screen frame during stream initialization.

    Args:
        camera_index: Target camera index being connected.
        status_message: Informational status string displayed on the frame.

    Returns:
        RGB image frame as a NumPy uint8 array of shape (480, 640, 3).
    """
    height, width = 480, 640
    # Create a sleek, professional dark slate canvas
    frame = np.full((height, width, 3), (30, 35, 45), dtype=np.uint8)

    # Accent top banner
    frame[0:60, :] = (45, 55, 75)

    # Title text
    cv2.putText(
        frame,
        "VLA QUICKSTART: STREAM SWITCHING",
        (25, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (230, 240, 255),
        2,
        cv2.LINE_AA,
    )

    # Camera source selection display
    cam_name = get_camera_name(camera_index)
    source_name = (
        f"{cam_name} (Index {camera_index})"
        if camera_index >= 0
        else "Synthetic Mock Test Feed"
    )
    cv2.putText(
        frame,
        f"Selected Source: {source_name}",
        (40, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Dynamic status message
    cv2.putText(
        frame,
        f"Status: {status_message}",
        (40, 260),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (100, 220, 255),
        2,
        cv2.LINE_AA,
    )

    # Instructional hint
    cv2.putText(
        frame,
        "Please wait while video buffer initializes...",
        (40, 420),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (180, 190, 200),
        1,
        cv2.LINE_AA,
    )
    return frame


def stream_uvc_camera(
    camera_index: int = 0,
    fps_target: int = 30,
    resolution_str: str = "1600x1200 (4:3 HD - Uncropped)",
):
    """Capture real-time video frames from OpenCV and yield them to Gradio.

    Continuous stream generator function that opens the selected hardware camera,
    configures Motion JPEG compression and aspect ratio resolution, and yields RGB
    frames for live browser streaming over Server-Sent Events (SSE).

    Under the Hood: How Gradio Handles Streaming Video Buffers
    ----------------------------------------------------------
    1. Generator Streaming (Server -> Client):
       When a Python generator function is attached to a Gradio output via `demo.load()`
       or an event trigger, Gradio does NOT wait for the function to terminate. Instead,
       Gradio leverages Server-Sent Events (SSE) or WebSockets over an async event loop
       to stream each intermediate yielded result directly to the frontend buffer.

    2. Frame Serialization & Buffer Updates:
       - Each yielded `numpy.ndarray` frame (in RGB color space) is efficiently encoded in
         memory (typically as compressed JPEG byte buffers).
       - The packet is transmitted over the open connection to the client's web browser.
       - The frontend JavaScript handler replaces the current `<img>` src buffer immediately
         upon receiving a new frame packet. This avoids creating thousands of heavy,
         independent HTTP requests or causing DOM memory leaks, ensuring smooth playback.

    3. VLA Model Extension Pattern:
       When transitioning to Vision-Language-Action (VLA) robot models (e.g., OpenVLA, RT-1):
       - Insert your VLA model preprocessing and forward pass inside this `while True` loop:
           observation = preprocess_frame(frame_rgb)
           action = vla_model.predict(observation, instruction="pick up the apple")
       - You can simultaneously yield the annotated frame back to Gradio for continuous visual supervision.

    4. Interactive Source Switching & Low-Latency Loading:
       When switching inputs via a Gradio Dropdown, we use an atomic stream session ID (`_current_stream_id`)
       and a thread lock (`_stream_lock`). The function instantly yields a loading screen frame so the user
       gets immediate visual feedback while OpenCV initializes the hardware camera in the background.

    Args:
        camera_index: Integer index of the target video capture device.
        fps_target: Target frame rate cap for the streaming loop.
        resolution_str: Resolution option string (e.g., '1600x1200 (4:3 HD - Uncropped)').

    Yields:
        NumPy array of shape (H, W, 3) containing RGB video frames.
    """
    global _current_stream_id
    my_stream_id = time.time_ns()
    _current_stream_id = my_stream_id

    if camera_index == -2:
        print(
            "[INFO] No physical camera devices found on system. Displaying instructions."
        )
        yield generate_no_camera_pattern()
        return

    # IMMEDIATELY yield a responsive loading screen frame before taking locks or opening hardware!
    # This ensures zero perceived UI delay when switching dropdown options.
    yield generate_loading_pattern(
        camera_index, "Acquiring hardware camera stream lock..."
    )

    camera_active = False
    cap = None

    # Use a synchronization lock to guarantee the previous video stream releases hardware handles
    # cleanly before initiating a new OpenCV capture connection.
    with _stream_lock:
        # Check if the user switched sources again while we were waiting for the lock
        if _current_stream_id != my_stream_id:
            return

        cam_name = get_camera_name(camera_index)

        if camera_index >= 0:
            yield generate_loading_pattern(
                camera_index, f"Initializing OpenCV VideoCapture({camera_index})..."
            )
            print(
                f"[INFO] Attempting to initialize {cam_name} at index {camera_index}..."
            )
            cap = cv2.VideoCapture(camera_index)
            camera_active = cap.isOpened()

            if not camera_active:
                print(
                    f"[WARN] Could not connect to {cam_name} (index {camera_index}). Falling back to synthetic mock video feed."
                )
            else:
                # 1. Enable Motion JPEG (MJPG) hardware video codec in OpenCV.
                # Without MJPG, uncompressed YUY2 streams over USB 2.0 / UVC endpoints are severely throttled
                # down to 5 or 10 FPS at high resolutions by camera firmware. MJPG enables fluid 30+ FPS streaming!
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc("M", "J", "P", "G"))

                # 2. Configure target capture dimensions from user-selected aspect ratio.
                # Default OpenCV 16:9 requests (like 1920x1080) cause 4:3 webcams to digitally crop the sensor,
                # making them appear heavily 'zoomed in' compared to apps like QuickTime. Requesting 4:3 uncrops the feed!
                try:
                    width_str, height_str = resolution_str.split(" ")[0].split("x")
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width_str))
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height_str))
                except (ValueError, IndexError, AttributeError):
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1600)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1200)

                # 3. Request target frames per second from hardware firmware
                cap.set(cv2.CAP_PROP_FPS, int(fps_target))

                real_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                real_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                real_fps = cap.get(cv2.CAP_PROP_FPS)
                print(
                    f"[INFO] Successfully connected to {cam_name} (index {camera_index}) at {real_w}x{real_h} (~{real_fps:.0f} FPS)."
                )
        else:
            print("[INFO] Synthetic mock video feed selected.")

    frame_interval = 1.0 / max(1, int(fps_target))

    try:
        while True:
            # If another stream session was initiated by the user switching dropdowns, break instantly
            if _current_stream_id != my_stream_id:
                print(
                    f"[INFO] Terminating stream session for {cam_name} (index {camera_index}) due to source switch."
                )
                break

            start_time = time.time()

            if camera_active and cap is not None:
                ret, frame = cap.read()
                if not ret or frame is None:
                    print(
                        f"[WARN] Failed to read hardware camera frame from {cam_name} (index {camera_index}); dropping back to synthetic test feed."
                    )
                    camera_active = False
                    frame_rgb = generate_mock_test_pattern(camera_index)
                else:
                    # OpenCV natively captures in BGR color space; web displays (and Gradio / VLA models)
                    # expect RGB color space. We convert every streaming frame before yielding.
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                frame_rgb = generate_mock_test_pattern(camera_index)

            # Yield the RGB frame to Gradio's streaming buffer
            yield frame_rgb

            # Cap streaming frequency to maintain stable loop latency and prevent cpu overutilization
            elapsed = time.time() - start_time
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)
    finally:
        if cap is not None and cap.isOpened():
            cap.release()
            print(
                f"[INFO] Released OpenCV camera device resource for {get_camera_name(camera_index)} (index {camera_index})."
            )


# ----------------------------------------------------------------------------------------------------
# MINIMAL GRADIO UI DESIGN
# Requirement: Keep the UI as minimal as possible—display ONLY a live video camera feed interface,
# with an interactive dropdown selector to switch between connected camera devices.
# ----------------------------------------------------------------------------------------------------
with gr.Blocks(title="Gradio Live Camera Feed QuickStart") as demo:
    initial_choices = get_available_camera_choices()
    initial_value = initial_choices[0][1] if initial_choices else 0

    with gr.Row():
        camera_dropdown = gr.Dropdown(
            choices=initial_choices,
            value=initial_value,
            label="Select Video Source (Hardware Device Name)",
            interactive=True,
            scale=3,
        )
        resolution_dropdown = gr.Dropdown(
            choices=[
                "1600x1200 (4:3 HD - Uncropped)",
                "1920x1080 (16:9 Full HD)",
                "3264x2448 (4:3 Max Sensor)",
                "1280x720 (16:9 HD)",
                "640x480 (4:3 SD)",
            ],
            value="1600x1200 (4:3 HD - Uncropped)",
            label="Capture Resolution (Aspect Ratio)",
            interactive=True,
            scale=2,
        )
        fps_slider = gr.Slider(
            minimum=5,
            maximum=60,
            step=5,
            value=30,
            label="Target Frame Rate (FPS)",
            interactive=True,
            scale=2,
        )
        refresh_button = gr.Button(
            "🔄 Refresh Camera List",
            variant="secondary",
            scale=1,
        )

    # Allow on-demand refreshing of the connected camera device list without server restarts
    def refresh_camera_list(current_val: int) -> gr.Dropdown:
        """Rescan connected video hardware and update the camera dropdown choices.

        Args:
            current_val: Currently selected camera index.

        Returns:
            Updated Gradio Dropdown component with fresh choices and value.
        """
        updated = get_available_camera_choices()
        valid_vals = {c[1] for c in updated}
        new_val = current_val
        # If currently on the 'No cameras detected' (-2) placeholder and real hardware is now plugged in,
        # automatically switch to the newly detected camera!
        if (current_val == -2 and updated[0][1] != -2) or (
            current_val not in valid_vals
        ):
            new_val = updated[0][1]
        return gr.Dropdown(choices=updated, value=new_val)

    refresh_event = refresh_button.click(
        fn=refresh_camera_list,
        inputs=[camera_dropdown],
        outputs=[camera_dropdown],
    )

    # A single clean Image output container configured to receive live streamed frame buffers.
    video_feed = gr.Image(
        label="LIVE Camera Feed",
        show_label=True,
        interactive=False,  # Read-only live display
    )

    # Automatically trigger stream switch if refreshing detected newly plugged in hardware
    refresh_event.then(
        fn=stream_uvc_camera,
        inputs=[camera_dropdown, fps_slider, resolution_dropdown],
        outputs=[video_feed],
        concurrency_limit=None,
    )

    # Automatically initialize and trigger the continuous stream generator when the web client loads
    demo.load(
        fn=stream_uvc_camera,
        inputs=[camera_dropdown, fps_slider, resolution_dropdown],
        outputs=[video_feed],
        concurrency_limit=None,
    )

    def prepare_stream_switch() -> None:
        """Invalidate the atomic stream session token to trigger immediate generator teardown."""
        global _current_stream_id
        _current_stream_id = time.time_ns()

    # TWO-STAGE INSTANT SWITCHING PATTERN:
    # When switching options while a video generator is actively streaming over SSE, calling a generator function
    # directly can be blocked by frontend socket concurrency rules. We trigger a fast non-streaming function
    # (prepare_stream_switch) first to invalidate the atomic stream token and close the old connection instantly,
    # then initiate the new video stream in a subsequent .then() block!
    for ctrl in [camera_dropdown, resolution_dropdown, fps_slider]:
        switch_event = ctrl.change(
            fn=prepare_stream_switch,
            inputs=None,
            outputs=None,
        )
        switch_event.then(
            fn=stream_uvc_camera,
            inputs=[camera_dropdown, fps_slider, resolution_dropdown],
            outputs=[video_feed],
            concurrency_limit=None,
        )

if __name__ == "__main__":
    # Launch the lightweight Gradio development server with TehnoX theme
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=gr.Theme.from_hub("YTheme/TehnoX"),
    )
