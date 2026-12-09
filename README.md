# Step 1: Trial window annotation

## Requirements

```bash
python3 -m pip install opencv-python
```

Requires a graphical desktop session (OpenCV's HighGUI window).

## Run

```bash
python3 main.py --step "video_annotation" --video slow_elbow.mp4
```

Optional output path:

```bash
python3 main.py --step "video_annotation" --video slow_elbow.mp4 --annotations trial_window.json
```

## Controls

- Space: play/pause
- A / D: backward/forward one frame
- J / L: backward/forward approximately one second
- Video trackbar: seek to a frame (pauses)
- `[` : mark start at current frame
- `]` : mark end at current frame
- C: toggle playback of selected clip only, beginning at start
- S: save both marks to JSON
- R: clear marks in the GUI (does not alter saved JSON until you save)
- Q or Escape: quit

The original video is never modified. The app automatically reloads a previously saved JSON when opened with the same video and annotation path.

For downstream analysis use **only frames `start_frame` through `end_frame`, inclusive**. Times are *estimates* based on `frame / FPS`, not guaranteed native iPhone presentation timestamps.

This first step does not detect ArUco markers, annotate anatomy, or trim/export video files.
