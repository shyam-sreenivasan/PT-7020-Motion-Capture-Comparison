# PT 7020 – Motion Capture Comparison

## Project Overview

This project compares three methods for tracking human arm movement: **OptiTrack, ArUco markers, and MediaPipe markerless tracking**.  
We record elbow flexion and shoulder abduction using an iPhone camera and OptiTrack simultaneously.  
Each method estimates shoulder, elbow, and wrist positions, along with joint angles.  
Our goal is to compare their accuracy and consistency across repeated trials.

## Implemented Systems

### 1. ArUco Marker-Based Tracking

**Script:** `aruco_main.py`

Uses two ArUco markers attached to the upper arm and forearm. An initial anatomical calibration determines the relationship between the markers and joint positions. A 2D geometric model reconstructs the shoulder, elbow, and wrist throughout the movement.

### 2. MediaPipe Markerless Tracking

**Script:** `markerless/markerless_main.py`

Uses MediaPipe Pose Landmarker Heavy to detect shoulder, elbow, and wrist landmarks directly from video, without requiring physical markers.

Both systems have processed five elbow flexion–extension trials using the same video frames.

## Running the Pipelines

### Requirements

```bash
pip install opencv-contrib-python mediapipe numpy matplotlib
```

The ArUco annotation interface requires a graphical desktop.

### ArUco Pipeline

Run the complete pipeline:

```bash
python3 aruco_main.py \
  --trial data/elbow-flexion-extension/trial1 \
  --show
```

Run an individual stage:

```bash
python3 aruco_main.py \
  --trial data/elbow-flexion-extension/trial1 \
  --step plot
```

Available stages: `trim`, `detect`, `calibrate`, `reconstruct`, `plot`, `all`.

**Video trimming controls:**

| Key | Action |
|---|---|
| Space | Play/pause |
| A / D | Previous/next frame |
| J / L | Move approximately one second |
| `[` / `]` | Mark start/end frame |
| S | Save selection |
| R | Clear selections |
| Q / Esc | Exit |

Use the video slider to seek to a particular frame. The original video remains unchanged, and saved trimming information is reused.

### MediaPipe Markerless Pipeline

Process one trial:

```bash
python3 markerless/markerless_main.py \
  --trial data/elbow-flexion-extension/trial1
```

Process all trials:

```bash
python3 markerless/markerless_main.py --all
```

The markerless pipeline reads the trial boundaries from `aruco_metadata.json`, ensuring both systems process the same frames.

## Output Files

Each trial stores its results in the same folder.

**ArUco outputs:**
- `aruco_metadata.json`
- `aruco_markers.csv`
- `aruco_joints.csv`
- `aruco_joint_plots.png`
- `aruco_reconstruction.mp4`

**Markerless outputs:**
- `markerless_metadata.json`
- `markerless_joints.csv`
- `markerless_joint_plots.png`
- `markerless_reconstruction.mp4`

Video outputs may be excluded from GitHub because of their size.

Joint coordinates are reported in pixels relative to each method's initial shoulder reference. X points downward and Y points rightward.

## Next Milestones

1. Process OptiTrack data as the reference system.
2. Synchronize and spatially align all three tracking methods.
3. Compare joint-position error, elbow-angle error, and range of motion.
4. Extend processing to shoulder abduction–adduction trials.