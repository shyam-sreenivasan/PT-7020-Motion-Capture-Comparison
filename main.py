#!/usr/bin/env python3
"""Per-trial 2D ArUco arm reconstruction.

Usage: python3 main.py --trial data/elbow-flexion-extension/trial1

Trial directory stores input.mp4, aruco_metadata.json, aruco_markers.csv,
aruco_joints.csv, aruco_reconstruction.mp4, and aruco_joint_plots.png. Use --step to run stages separately.

Controls in video window: [ start, ] end, S save, Q quit.
Controls in anatomy window: click SHOULDER, ELBOW, WRIST; S save, Q quit.
"""
import argparse
from functools import lru_cache
import csv
import math
import json
import tempfile
from pathlib import Path
import cv2
import numpy as np

WINDOW = "Trial annotation | elbow movement"
TRACKING_WINDOW = "ArUco tracking"

def _preview_limits():
    """Portrait previews target 1200 px high, capped to the usable screen."""
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        # Reserve space for window decorations, the trackbar, and the desktop panels.
        return max(240, int(screen_w * 0.92)), max(240, min(1200, screen_h - 150))
    except Exception:
        return 1000, 900


def _fit_preview(frame):
    """Fit the preview within the screen and preserve the source aspect ratio.

    Portrait recordings target a preview height of 1200px when screen space allows.
    Exported video always retains the source resolution.
    """
    max_w, max_h = _preview_limits()
    h, w = frame.shape[:2]
    scale = min(1.0, max_w / w, max_h / h)
    if scale >= 1.0:
        return frame
    return cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def default_annotation_path(video: Path) -> Path:
    return video.with_name(video.stem + "_annotations.json")


def read_annotations(path: Path, video: Path, total: int):
    if not path.exists():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        start, end = data.get("start_frame"), data.get("end_frame")
        if start is not None:
            start = int(start)
        if end is not None:
            end = int(end)
        if (start is not None and not 0 <= start < total) or (end is not None and not 0 <= end < total):
            raise ValueError("saved frame outside video range")
        if start is not None and end is not None and start > end:
            raise ValueError("start frame is after end frame")
        stored_video = data.get("video_path")
        if stored_video and Path(stored_video).resolve() != video.resolve():
            print("WARNING: saved annotation references a different video; ignoring it.")
            return None, None
        print(f"Loaded annotations from {path}")
        return start, end
    except (ValueError, TypeError, OSError, json.JSONDecodeError) as exc:
        print(f"WARNING: could not load {path}: {exc}")
        return None, None


def run_video_annotation(video: Path, annotation_path: Path, initial_frame: int):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or total <= 0:
        cap.release()
        raise RuntimeError("Video has missing/invalid FPS or frame count")

    start, end = read_annotations(annotation_path, video, total)
    cursor = max(0, min(initial_frame, total - 1))
    playing = False
    clip_only = False
    trackbar_setting = False
    writer_message = ""

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    preview_limits = _preview_limits()

    def on_seek(position):
        nonlocal cursor, playing
        if trackbar_setting:
            return
        cursor = max(0, min(int(position), total - 1))
        playing = False

    cv2.createTrackbar("Frame", WINDOW, cursor, max(1, total - 1), on_seek)

    def save():
        nonlocal writer_message
        if start is None or end is None:
            writer_message = "Mark both START [ and END ] before saving."
            print(writer_message)
            return
        if start >= end:
            writer_message = "START must precede END."
            print(writer_message)
            return
        result = {
            "schema_version": 1,
            "step": "video_annotation",
            "video_path": str(video.resolve()),
            "movement": "elbow_flexion_extension",
            "condition": "slow",
            "frame_rate_fps_nominal": fps,
            "total_frames": total,
            "start_frame": start,
            "end_frame": end,
            "end_inclusive": True,
            "start_time_s_estimated": start / fps,
            "end_time_s_estimated": end / fps,
            "duration_s_estimated": (end - start) / fps,
            "timestamp_note": "Times estimated using frame/fps. Use native frame presentation timestamps if later available.",
        }
        annotation_path.parent.mkdir(parents=True, exist_ok=True)
        annotation_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        writer_message = f"Saved {annotation_path.name}"
        print(f"Saved: {annotation_path}")

    print("Keys: SPACE=play/pause  A/D=frame -/+1  J/L=-/+1 sec  [=START  ]=END")
    print("      C=play selected clip (toggle)  S=save  R=clear marks  Q/Esc=quit")

    try:
        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, cursor)
            ok, frame = cap.read()
            if not ok:
                # End-of-stream or unsupported seek; stop gracefully
                playing = False
                cursor = max(0, min(cursor - 1, total - 1))
                cap.set(cv2.CAP_PROP_POS_FRAMES, cursor)
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"Could not decode frame {cursor}")

            height, width = frame.shape[:2]
            # Use a footer so no overlay obscures video pixels.
            footer_h = 118
            view = cv2.copyMakeBorder(frame, 0, footer_h, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
            line1 = f"Frame {cursor}/{total - 1} | t≈{cursor / fps:.3f}s | {'PLAY' if playing else 'PAUSE'} | {'CLIP' if clip_only else 'FULL'}"
            mark_label = lambda v: "unset" if v is None else f"{v} ({v / fps:.3f}s)"
            line2 = f"START [ : {mark_label(start)}     END ] : {mark_label(end)}"
            line3 = "Space play/pause | A/D +/-frame | J/L +/-sec | [ start | ] end | C clip | S save | R clear | Q quit"
            lines = [line1, line2, line3, writer_message]
            for i, line in enumerate(lines):
                if line:
                    font_scale = min(0.59, max(0.30, width / max(1, len(line)) / 11))
                    cv2.putText(view, line, (10, height + 23 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX,
                                font_scale, (230, 230, 230) if i != 3 else (90, 220, 130), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, _fit_preview(view))

            trackbar_setting = True
            cv2.setTrackbarPos("Frame", WINDOW, cursor)
            trackbar_setting = False

            delay = max(1, round(1000 / fps)) if playing else 30
            key = cv2.waitKey(delay) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                playing = not playing
                if playing and clip_only and start is not None and end is not None and not (start <= cursor < end):
                    cursor = start
            elif key in (ord("a"), ord("d"), ord("j"), ord("l")):
                offset = {ord("a"): -1, ord("d"): 1, ord("j"): -round(fps), ord("l"): round(fps)}[key]
                cursor = max(0, min(total - 1, cursor + offset))
                playing = False
            elif key == ord("["):
                if end is not None and cursor >= end:
                    writer_message = "START must be before END; clear END first."
                else:
                    start = cursor
                    writer_message = "START marked"
            elif key == ord("]"):
                if start is not None and cursor <= start:
                    writer_message = "END must be after START."
                else:
                    end = cursor
                    writer_message = "END marked"
            elif key == ord("r"):
                start, end = None, None
                clip_only = False
                playing = False
                writer_message = "Marks cleared (saved file unchanged until S)"
            elif key == ord("s"):
                save()
            elif key == ord("c"):
                if start is None or end is None or start >= end:
                    writer_message = "Set START and END to enable clip playback."
                else:
                    clip_only = not clip_only
                    playing = False
                    if clip_only:
                        cursor = start
                    writer_message = "Clip playback " + ("enabled" if clip_only else "disabled")

            if playing:
                cursor += 1
                if clip_only and end is not None and cursor > end:
                    cursor = start if start is not None else 0
                    playing = False
                elif cursor >= total:
                    cursor = total - 1
                    playing = False

            # Handle user clicking the window X button.
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _build_detector(dictionary_name):
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("OpenCV ArUco module is missing. Install opencv-contrib-python.")
    if not hasattr(cv2.aruco, dictionary_name):
        raise ValueError(f"Invalid ArUco dictionary {dictionary_name!r}")
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    parameters = cv2.aruco.DetectorParameters()
    return cv2.aruco.ArucoDetector(dictionary, parameters)


def _marker_properties(corners):
    """OpenCV canonical ArUco corners are TL,TR,BR,BL in printed orientation.

    Orientation is for vector BOTTOM -> TOP (canonical TOP is forward), relative to image DOWN:
    0=down, +90=right, +/-180=up. This is 2D projected orientation.
    """
    p = np.asarray(corners, dtype=float).reshape(4, 2)
    top = (p[0] + p[1]) / 2
    bottom = (p[2] + p[3]) / 2
    vec = top - bottom
    angle = math.degrees(math.atan2(float(vec[0]), float(vec[1])))
    center = p.mean(axis=0)
    return {
        "center_col_px": float(center[0]),
        "center_row_px": float(center[1]),
        "orientation_deg": angle,
        "corners": p,
        "top": top,
        "bottom": bottom,
    }


def _resolve_marker_ids(cap, detector, start, end, fps, upper_id, forearm_id):
    """Identify two markers from first ~3s of selected window, using vertical position.

    Infer anatomy ONLY when upper/forearm markers are clearly vertically separated.
    Explicit IDs take precedence. Do not infer from dictionary ID number.
    """
    observed = {}
    last = min(end, start + max(0, round(3 * fps) - 1))
    stride = max(1, round(fps / 10))
    for idx in range(start, last + 1, stride):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        corners, ids, _ = detector.detectMarkers(frame)
        if ids is None:
            continue
        for marker_id, pts in zip(ids.flatten(), corners):
            marker_id = int(marker_id)
            observed.setdefault(marker_id, []).append(_marker_properties(pts)["center_row_px"])

    if upper_id is not None and forearm_id is not None:
        if upper_id == forearm_id:
            raise ValueError("--upper-id and --forearm-id must be different")
        return upper_id, forearm_id

    # If an ID is explicitly given, use the other observed ID only if unambiguous.
    if upper_id is not None or forearm_id is not None:
        exclude = upper_id if upper_id is not None else forearm_id
        other = [k for k, values in observed.items() if k != exclude and len(values) >= 2]
        if len(other) != 1:
            raise ValueError(f"Could not unambiguously infer other marker ID from {sorted(observed)}; provide both IDs")
        return (upper_id, other[0]) if upper_id is not None else (other[0], forearm_id)

    common = [(k, float(np.median(v))) for k,v in observed.items() if len(v) >= 2]
    if len(common) != 2:
        raise ValueError(
            f"Expected exactly 2 repeatedly visible ArUco IDs near trial start; got {sorted(observed)}. "
            "Supply --upper-id and --forearm-id explicitly."
        )
    common.sort(key=lambda item: item[1])  # smaller row is higher on screen
    if abs(common[0][1] - common[1][1]) < 15:
        raise ValueError("Marker centers too close vertically for automatic assignment. Supply explicit IDs.")
    return common[0][0], common[1][0]


def run_aruco_detection(video, annotation_path, upper_id=None, forearm_id=None,
                        dictionary_name="DICT_4X4_50", csv_path=None, annotated_path=None,
                        show=False, no_video=False):
    if not annotation_path.is_file():
        raise RuntimeError(f"Annotation JSON not found: {annotation_path}. Complete Step 1 first.")
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or total <= 0:
            raise ValueError("Invalid video frame rate or frame count")
        original = annotation.get("video_path")
        if original and Path(original).resolve() != video.resolve():
            raise ValueError("Annotation belongs to another video")
        if int(annotation.get("total_frames", total)) != total:
            raise ValueError("Video frame count changed since annotation")
        start, end = int(annotation["start_frame"]), int(annotation["end_frame"])
        if not annotation.get("end_inclusive", False):
            end -= 1
        if not 0 <= start <= end < total:
            raise ValueError("Invalid selected window in annotation JSON")
        detector = _build_detector(dictionary_name)
        upper_id, forearm_id = _resolve_marker_ids(cap, detector, start, end, fps, upper_id, forearm_id)
        print(f"Upper arm ID={upper_id}; forearm ID={forearm_id}")
        output_csv = csv_path or video.with_name(video.stem + "_aruco.csv")
        output_video = annotated_path or video.with_name(video.stem + "_aruco_annotated.mp4")
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        output_video.parent.mkdir(parents=True, exist_ok=True)
        fields = ["frame", "time_s_estimated", "time_from_window_start_s_estimated"]
        for label in ("upper", "forearm"):
            fields += [f"{label}_id", f"{label}_detected", f"{label}_x_down_px", f"{label}_y_right_px",
                       f"{label}_orientation_deg", f"{label}_corners_xy_json"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        if show:
            preview_limits = _preview_limits()
            cv2.namedWindow(TRACKING_WINDOW, cv2.WINDOW_NORMAL)
        count = 0
        preview_active = show
        tracked = {"upper": 0, "forearm": 0}
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            csv_writer = csv.DictWriter(f, fieldnames=fields)
            csv_writer.writeheader()
            for i in range(start, end + 1):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"Video ended before selected frame {i}")
                if writer is None and not no_video:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError(f"Cannot create annotated video: {output_video}")
                corners, ids, _ = detector.detectMarkers(frame)
                detected = {} if ids is None else {int(k): pts for k, pts in zip(ids.flatten(), corners)}
                row = {"frame": i, "time_s_estimated": round(i/fps, 8),
                       "time_from_window_start_s_estimated": round((i-start)/fps, 8)}
                for label, marker_id, color in (("upper", upper_id, (255, 160, 55)),
                                                ("forearm", forearm_id, (70, 220, 130))):
                    row[f"{label}_id"] = marker_id
                    row[f"{label}_detected"] = int(marker_id in detected)
                    if marker_id not in detected:
                        for suffix in ("x_down_px", "y_right_px", "orientation_deg", "corners_xy_json"):
                            row[f"{label}_{suffix}"] = ""
                        continue
                    tracked[label] += 1
                    prop = _marker_properties(detected[marker_id])
                    row[f"{label}_x_down_px"] = round(prop["center_row_px"], 4)
                    row[f"{label}_y_right_px"] = round(prop["center_col_px"], 4)
                    row[f"{label}_orientation_deg"] = round(prop["orientation_deg"], 4)
                    row[f"{label}_corners_xy_json"] = json.dumps(np.round(prop["corners"], 3).tolist())
                    pts = np.round(prop["corners"]).astype(np.int32)
                    cv2.polylines(frame, [pts], True, color, 2)
                    center = np.rint([prop["center_col_px"], prop["center_row_px"]]).astype(int)
                    end_arrow = np.rint(prop["top"] + (prop["top"]-prop["bottom"]) * 0.4).astype(int)
                    origin_arrow = np.rint(prop["bottom"]).astype(int)
                    cv2.arrowedLine(frame, tuple(origin_arrow), tuple(end_arrow), color, 3, tipLength=0.25)
                    cv2.circle(frame, tuple(center), 4, color, -1)
                    cv2.putText(frame, f"{label} ID{marker_id} {prop['orientation_deg']:+.1f} deg",
                                (max(5, int(center[0])-55), max(18, int(center[1])-15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
                csv_writer.writerow(row)
                count += 1
                cv2.rectangle(frame, (0, 0), (min(frame.shape[1]-1, 720), 52), (22,22,22), -1)
                cv2.putText(frame, f"Frame {i} / {total-1} | Window {i-start+1}/{end-start+1}",
                            (10,21),cv2.FONT_HERSHEY_SIMPLEX,0.56,(250,250,250),2)
                cv2.putText(frame, "Canonical TOP arrow | 0=down, +90=right",
                            (10,44),cv2.FONT_HERSHEY_SIMPLEX,0.46,(230,230,230),1)
                if writer is not None:
                    writer.write(frame)
                if preview_active:
                    cv2.imshow(TRACKING_WINDOW, _fit_preview(frame))
                    if (cv2.waitKey(max(1,int(1000/fps))) & 0xFF) in (ord('q'), 27):
                        # Hide preview only; continue processing the entire annotated window.
                        print("Preview closed; continuing detection and export...")
                        preview_active = False
                        cv2.destroyWindow(TRACKING_WINDOW)
        print(f"CSV: {output_csv} ({count} frames)")
        if writer is not None:
            print(f"Annotated MP4: {output_video}")
        if count:
            for label in tracked:
                print(f"{label} detection: {tracked[label]}/{count} frames ({100*tracked[label]/count:.1f}%)")
        print("X=down image row; Y=right image column. Raw orientation is marker-local, not anatomical elbow flexion.")
        print("Timestamps estimated by frame / nominal FPS; original frame indices preserved.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()


def _read_trial_window(video, annotation_path, cap):
    if not annotation_path.is_file():
        raise RuntimeError(f"Missing trial-window annotations: {annotation_path}")
    metadata = json.loads(annotation_path.read_text(encoding="utf-8"))
    if metadata.get("video_path") and Path(metadata["video_path"]).resolve() != video.resolve():
        raise ValueError("Trial annotations reference a different video")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if int(metadata.get("total_frames", total)) != total:
        raise ValueError("Video frame count does not match annotations")
    first, last = int(metadata["start_frame"]), int(metadata["end_frame"])
    if not metadata.get("end_inclusive", False):
        last -= 1
    if not 0 <= first <= last < total:
        raise ValueError("Invalid annotated trial range")
    return first, last


def _read_marker_ids_from_csv(path):
    """Step 2 CSV has anatomical labels and marker IDs, including on missed-detection rows."""
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("upper_id", "").strip() and row.get("forearm_id", "").strip():
                return int(row["upper_id"]), int(row["forearm_id"])
    raise ValueError(f"No marker IDs in {path}")


def _unit_vector(vec):
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        raise ValueError("Zero-length vector; check landmark selection")
    return np.asarray(vec, dtype=float) / norm


def _compute_anatomical_calibration(landmarks, detections, ids):
    """Preserve IMAGE (column,row) coordinates for each 2D geometric quantity."""
    joints = {name: np.asarray(point, dtype=float) for name, point in landmarks.items()}
    pairings = {
        "upper_arm": ("shoulder", "elbow", ids[0]),
        "forearm": ("elbow", "wrist", ids[1]),
    }
    segments = {}
    for label, (origin_name, endpoint_name, marker_id) in pairings.items():
        start, finish = joints[origin_name], joints[endpoint_name]
        direction = _unit_vector(finish - start)
        length_px = float(np.linalg.norm(finish - start))
        prop = _marker_properties(detections[marker_id])
        center = np.array([prop["center_col_px"], prop["center_row_px"]], dtype=float)
        marker_forward = _unit_vector(prop["top"] - prop["bottom"])
        marker_right = np.array([marker_forward[1], -marker_forward[0]])
        # Direction of each anatomical segment and marker axis in 0=down,+90=right convention.
        segment_angle = math.degrees(math.atan2(direction[0], direction[1]))
        angular_offset = (segment_angle - prop["orientation_deg"] + 180) % 360 - 180
        projection = float(np.dot(center - start, direction))
        foot = start + projection * direction
        displacement = center - foot
        # Signed perpendicular offset: right-of-anatomical-segment positive.
        segment_right = np.array([direction[1], -direction[0]])
        perpendicular = float(np.dot(center - start, segment_right))
        # These landmark vectors are stored in the marker's own axes, to support later rigid tracking.
        joint_offsets = {}
        for joint in (origin_name, endpoint_name):
            v = joints[joint] - center
            joint_offsets[joint] = {
                "forward_px": round(float(np.dot(v, marker_forward)), 5),
                "right_px": round(float(np.dot(v, marker_right)), 5),
            }
        segments[label] = {
            "marker_id": marker_id,
            "start_joint": origin_name,
            "end_joint": endpoint_name,
            "known_length_mm": 320.0 if label == "upper_arm" else 270.0,
            "known_marker_distance_from_start_mm": 160.0 if label == "upper_arm" else 135.0,
            "annotated_segment_length_px": round(length_px, 5),
            "segment_orientation_deg": round(segment_angle, 5),
            "marker_orientation_deg": round(prop["orientation_deg"], 5),
            "angular_offset_deg": round(angular_offset, 5),
            "marker_center_xy_px": [round(float(v), 5) for v in center],
            "marker_projection_from_segment_start_px": round(projection, 5),
            "marker_fraction_along_segment": round(projection / length_px, 6),
            "marker_perpendicular_offset_px": round(perpendicular, 5),
            "marker_center_to_joint_offsets_local_px": joint_offsets,
            "marker_corners_xy_px": np.asarray(detections[marker_id]).reshape(4, 2).round(4).tolist(),
        }
    return segments


def run_anatomical_calibration(video, annotation_path, csv_path, output_path,
                               annotated_image_path, upper_id, forearm_id,
                               dictionary_name, requested_frame=None):
    """Manually mark three anatomy points on one still frame; Step 4 is intentionally excluded."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    window = "Step 3 | shoulder -> elbow -> wrist | S save, Q quit"
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            raise ValueError("Video FPS is unavailable")
        start, end = _read_trial_window(video, annotation_path, cap)
        from_csv = _read_marker_ids_from_csv(csv_path) if csv_path and csv_path.is_file() else None
        if upper_id is None and from_csv is not None:
            upper_id = from_csv[0]
        if forearm_id is None and from_csv is not None:
            forearm_id = from_csv[1]
        detector = _build_detector(dictionary_name)
        if upper_id is None or forearm_id is None:
            upper_id, forearm_id = _resolve_marker_ids(cap, detector, start, end, fps, upper_id, forearm_id)
        if upper_id == forearm_id:
            raise ValueError("Two different marker IDs required")
        print(f"Upper-arm marker ID={upper_id}; forearm marker ID={forearm_id}")
        # Default to an early trial frame. User can browse to a genuinely stationary pose.
        cursor = int(np.clip(requested_frame if requested_frame is not None else start + round(fps), start, end))
        points = []
        message = "Click SHOULDER, then ELBOW, then WRIST"
        window_size = _preview_limits()
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cached = {"scale": 1.0, "frame_shape": None, "preview_shape": None}

        def on_mouse(event, x, y, _flags, _userdata):
            nonlocal message
            if event != cv2.EVENT_LBUTTONDOWN or len(points) >= 3:
                return
            if cached["frame_shape"] is None:
                return
            scale = cached["scale"]
            h, w = cached["frame_shape"]
            # Click locations use actual displayed image pixels, mapped to full-resolution video.
            ix = float(x / scale)
            iy = float(y / scale)
            if not (0 <= ix < w and 0 <= iy < h):
                return
            points.append([ix, iy])
            message = ("Click " + ["SHOULDER", "ELBOW", "WRIST"][len(points)]) if len(points) < 3 else "S save | U undo | R reset"

        cv2.setMouseCallback(window, on_mouse)
        print("Choose a STATIONARY frame. A/D: previous/next frame; J/L: -/+1 second")
        print("Click SHOULDER -> ELBOW -> WRIST; U=undo R=reset S=save Q=quit")
        print("Changing frames clears clicked anatomy points.")
        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, cursor)
            ok, original = cap.read()
            if not ok:
                raise RuntimeError(f"Cannot read video frame {cursor}")
            height, width = original.shape[:2]
            corners, detected_ids, _ = detector.detectMarkers(original)
            found = {} if detected_ids is None else {int(k): pts for k, pts in zip(detected_ids.flatten(), corners)}
            both_visible = all(i in found for i in (upper_id, forearm_id))
            view = original.copy()
            for label, marker_id, color in (("upper", upper_id, (255, 160, 55)),
                                            ("forearm", forearm_id, (70, 220, 130))):
                if marker_id not in found:
                    continue
                prop = _marker_properties(found[marker_id])
                poly = np.rint(prop["corners"]).astype(np.int32)
                cv2.polylines(view, [poly], True, color, 3)
                a = np.rint(prop["bottom"]).astype(int)
                b = np.rint(prop["top"] + (prop["top"] - prop["bottom"]) * 0.5).astype(int)
                cv2.arrowedLine(view, tuple(a), tuple(b), color, 3, tipLength=0.24)
                center = np.rint([prop["center_col_px"], prop["center_row_px"]]).astype(int)
                cv2.circle(view, tuple(center), 5, color, -1)
                cv2.putText(view, f"{label} ID {marker_id}", (center[0] + 10, center[1] - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            for idx, p in enumerate(points):
                q = tuple(np.rint(p).astype(int))
                cv2.circle(view, q, 8, (0, 215, 255), -1)
                cv2.putText(view, ["S", "E", "W"][idx], (q[0] + 12, q[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 215, 255), 2)
                if idx:
                    cv2.line(view, tuple(np.rint(points[idx-1]).astype(int)), q,
                             (0, 215, 255), 4, cv2.LINE_AA)
            if len(points) == 3 and both_visible:
                shapes = _compute_anatomical_calibration(
                    dict(zip(("shoulder", "elbow", "wrist"), points)), found,
                    (upper_id, forearm_id))
                for i, label in enumerate(("upper_arm", "forearm")):
                    text = f"{label} angular offset: {shapes[label]['angular_offset_deg']:+.1f} deg"
                    cv2.putText(view, text, (15, 55 + 33*i), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (245, 245, 245), 2)
            footer = np.full((95, width, 3), (24, 24, 24), dtype=np.uint8)
            cv2.putText(footer, f"Frame {cursor} / [{start},{end}]  t={cursor/fps:.2f}s  "
                        + ("Both IDs visible" if both_visible else "MARKER MISSING: choose another frame"),
                        (12, 26), cv2.FONT_HERSHEY_SIMPLEX, min(0.7, max(0.3, width/900)),
                        (235, 235, 235), 2)
            cv2.putText(footer, "A/D frame  J/L second  Click S,E,W  U undo  R reset  S save  Q quit",
                        (12, 54), cv2.FONT_HERSHEY_SIMPLEX, min(0.65, max(0.3, width/1050)),
                        (230, 230, 230), 1)
            cv2.putText(footer, message, (12, 81), cv2.FONT_HERSHEY_SIMPLEX,
                        min(0.65, max(0.3, width/1000)), (95, 225, 160), 1)
            display = np.concatenate([view, footer], axis=0)
            max_w, max_h = window_size
            scale = min(1., max_w / display.shape[1], max_h / display.shape[0])
            resized = (cv2.resize(display, (round(display.shape[1]*scale),round(display.shape[0]*scale)),
                                  interpolation=cv2.INTER_AREA) if scale < 1 else display)
            cached.update(scale=scale, frame_shape=(height,width), preview_shape=resized.shape[:2])
            cv2.imshow(window, resized)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord('q'),27):
                break
            if key in (ord('a'), ord('d'), ord('j'), ord('l')):
                step = {ord('a'):-1, ord('d'):1, ord('j'):-round(fps), ord('l'):round(fps)}[key]
                cursor = int(np.clip(cursor + step, start, end))
                points.clear()
                message = "Click SHOULDER, then ELBOW, then WRIST"
            elif key in (ord('u'),8) and points:
                points.pop()
                message = "Click " + ["SHOULDER", "ELBOW", "WRIST"][len(points)]
            elif key == ord('r'):
                points.clear()
                message = "Click SHOULDER, then ELBOW, then WRIST"
            elif key == ord('s'):
                if len(points) != 3:
                    message = "Need all 3 landmarks before saving"
                    continue
                if not both_visible:
                    message = "Both markers must be visible on calibration frame"
                    continue
                landmarks = dict(zip(("shoulder", "elbow", "wrist"), points))
                shapes = _compute_anatomical_calibration(landmarks, found, (upper_id, forearm_id))
                output = {
                    "schema_version": 1,
                    "step": "anatomical_calibration",
                    "video_path": str(video.resolve()),
                    "annotations_path": str(annotation_path.resolve()),
                    "aruco_csv_path": str(csv_path.resolve()) if csv_path and csv_path.is_file() else None,
                    "movement": "elbow_flexion_extension",
                    "condition": "slow",
                    "reference_frame_original": cursor,
                    "reference_time_s_estimated": round(cursor / fps, 7),
                    "image_width_px": width,
                    "image_height_px": height,
                    "coordinate_convention": "Stored XY=(image column rightward, image row downward); angle 0=down,+90=right",
                    "anatomical_landmarks_xy_px": {name: [round(float(v), 5) for v in xy]
                                                   for name, xy in landmarks.items()},
                    "segments": shapes,
                    "assumptions": ["2D projected motion", "marker rigidly fixed to each segment",
                                    "anatomical joint centers approximated manually", "fixed shoulder for elbow-flexion trials"],
                    "calibration_note": "Offsets are in image pixels and degrees, not 3D anatomical offsets."
                }
                output_path.parent.mkdir(parents=True, exist_ok=True)
                annotated_image_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(json.dumps(output, indent=2)+"\n", encoding="utf-8")
                cv2.imwrite(str(annotated_image_path), view)
                print(f"Saved calibration: {output_path}")
                print(f"Saved annotated image: {annotated_image_path}")
                for label, geo in shapes.items():
                    print(f"{label}: angular={geo['angular_offset_deg']:+.2f} deg, "
                          f"perpendicular={geo['marker_perpendicular_offset_px']:+.2f} px, "
                          f"along={100*geo['marker_fraction_along_segment']:.1f}%")
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _angle_wrap_deg(deg):
    return (float(deg) + 180.0) % 360.0 - 180.0


def _rot2d_deg(vector_xy, delta_deg):
    """Rotate an image (right,down) vector; positive theta rotates DOWN toward RIGHT."""
    a = math.radians(delta_deg)
    c, s = math.cos(a), math.sin(a)
    v = np.asarray(vector_xy, dtype=float)
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])


def _anatomical_angle_deg(upper_dir_xy, forearm_dir_xy):
    """Signed flexion: 0 for aligned directions; +90 when down forearm bends right."""
    u = _unit_vector(upper_dir_xy)
    f = _unit_vector(forearm_dir_xy)
    return math.degrees(math.atan2(u[1]*f[0] - u[0]*f[1], float(np.dot(u,f))))


def _read_step2_tracking(csv_file, start, end, upper_id, forearm_id):
    if not csv_file.is_file():
        raise RuntimeError(f"Step 2 CSV missing: {csv_file}")
    data = {}
    with csv_file.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"frame", "upper_id", "forearm_id", "upper_detected", "forearm_detected", "upper_orientation_deg", "forearm_orientation_deg", "upper_x_down_px", "upper_y_right_px", "forearm_x_down_px", "forearm_y_right_px"}
        absent = required - set(reader.fieldnames or [])
        if absent:
            raise ValueError(f"Step 2 CSV missing fields: {sorted(absent)}")
        for row in reader:
            frame = int(row['frame'])
            if frame < start or frame > end:
                continue
            if int(row['upper_id']) != upper_id or int(row['forearm_id']) != forearm_id:
                raise ValueError(f"Marker IDs in Step 2 CSV differ from calibration at frame {frame}. Re-run Step 2 with --upper-id {upper_id} --forearm-id {forearm_id}.")
            if frame in data:
                raise ValueError(f"Duplicate frame {frame} in tracking CSV")
            data[frame] = row
    missing = [i for i in range(start,end+1) if i not in data]
    if missing:
        raise ValueError(f"Tracking CSV is incomplete ({len(missing)} absent frames, first={missing[0]}). Re-run Step 2 without exiting early.")
    return data


def _marker_geometry_prediction(calibration, record):
    """Estimate elbow independently from upper and forearm ArUco pose.

    Rigid offsets were measured in the Step 3 calibration image. Here we
    translate + rotate them with each observed marker. Joint angle and wrist
    follow from calibrated rigid geometry, not a manually tracked elbow.
    Image coordinates are (column/right, row/down) in original pixels.
    """
    upper = calibration['segments']['upper_arm']
    fore = calibration['segments']['forearm']
    initial = calibration['anatomical_landmarks_xy_px']
    e0=np.asarray(initial['elbow'],float)
    s0=np.asarray(initial['shoulder'],float)
    w0=np.asarray(initial['wrist'],float)
    result=dict(valid=False, shoulder=None, elbow=None, wrist=None,
                elbow_upper=None, elbow_forearm=None,
                shoulder_upper=None, wrist_forearm=None,
                marker_elbow_disagreement_px=None,
                upper_marker_residual_px=None, forearm_marker_residual_px=None,
                upper_rotation_deg=None, forearm_rotation_deg=None,
                elbow_angle_deg=None)
    if int(record['upper_detected'])!=1 or int(record['forearm_detected'])!=1:
        return result
    mu=np.array([float(record['upper_y_right_px']),float(record['upper_x_down_px'])])
    mf=np.array([float(record['forearm_y_right_px']),float(record['forearm_x_down_px'])])
    mu0=np.asarray(upper['marker_center_xy_px'],float)
    mf0=np.asarray(fore['marker_center_xy_px'],float)
    du=_angle_wrap_deg(float(record['upper_orientation_deg'])-float(upper['marker_orientation_deg']))
    df=_angle_wrap_deg(float(record['forearm_orientation_deg'])-float(fore['marker_orientation_deg']))
    # Each ArUco predicts elbow using its own calibrated marker-to-joint offset.
    eu=mu+_rot2d_deg(e0-mu0,du)
    ef=mf+_rot2d_deg(e0-mf0,df)
    # Equal-weight fusion: explicit diagnostic choice, not a ground-truth elbow.
    e=(eu+ef)/2
    # Reconstruct both links with their original pixel lengths and current
    # marker-measured orientations. No elbow-keyframe interpolation.
    s=e+_rot2d_deg(s0-e0,du)
    w=e+_rot2d_deg(w0-e0,df)
    # Residual of the observed center to the reconciled elbow/segment geometry.
    muph=e+_rot2d_deg(mu0-e0,du)
    mfph=e+_rot2d_deg(mf0-e0,df)
    result.update(valid=True,shoulder=s,elbow=e,wrist=w,elbow_upper=eu,
                  elbow_forearm=ef,shoulder_upper=mu+_rot2d_deg(s0-mu0,du),
                  wrist_forearm=mf+_rot2d_deg(w0-mf0,df),
                  marker_elbow_disagreement_px=float(np.linalg.norm(eu-ef)),
                  upper_marker_residual_px=float(np.linalg.norm(mu-muph)),
                  forearm_marker_residual_px=float(np.linalg.norm(mf-mfph)),
                  upper_rotation_deg=du,forearm_rotation_deg=df,
                  elbow_angle_deg=_anatomical_angle_deg(e-s,w-e))
    return result



def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def _video_info(video):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {video}')
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or total <= 0:
            raise RuntimeError('Video FPS/frame count unavailable')
        return fps, total
    finally:
        cap.release()


def _video_in_trial(trial, metadata):
    # The selected source is recorded so a later replay will not guess.
    stored = metadata.get('source_video')
    if stored:
        path = trial / stored
        if not path.is_file():
            raise FileNotFoundError(f'Configured source video missing: {path}')
        return path.resolve()
    videos = sorted(p for p in trial.glob('*.mp4') if p.name not in ('reconstruction.mp4', 'aruco_reconstruction.mp4'))
    if len(videos) != 1:
        raise ValueError(f'Expected exactly one source MP4 in {trial}; found {[p.name for p in videos]}')
    return videos[0].resolve()


def _initial_metadata(trial, video, fps, total, args):
    return {
        'schema_version': 1,
        'movement': trial.parent.name,
        'trial_id': trial.name,
        'condition': args.condition,
        'source_video': video.name,
        'video': {'fps_nominal': fps, 'total_frames': total},
        'aruco': {'dictionary': args.dictionary, 'upper_arm_id': 1 if args.upper_id is None else args.upper_id,
                  'forearm_id': 0 if args.forearm_id is None else args.forearm_id},
        'reference': {'method': 'mean reconstructed shoulder position over first 3 seconds',
                      'duration_s': 3.0},
        'reconstruction': {'method': 'two calibrated marker rigid offsets; equal-weight elbow fusion',
                           'assumptions': ['planar 2D projection',
                                           'rigid marker-to-bone attachment',
                                           'calibration pixel lengths constant over trial',
                                           'shoulder and elbow both allowed to translate']},
        'coordinates': {'csv_axes': 'x down, y right', 'units': 'pixels',
                        'origin': 'mean reconstructed shoulder over first 3 seconds of trial',
                        'timestamps': 'nominal frame index divided by video FPS; not presentation timestamps'},
        'outputs': {'marker_tracking_csv': 'aruco_markers.csv', 'joints_csv': 'aruco_joints.csv',
                    'reconstructed_video': 'aruco_reconstruction.mp4', 'joint_plots_png': 'aruco_joint_plots.png'}
    }


def _validate_metadata(metadata, video, fps, total):
    if metadata.get('source_video') != video.name:
        raise ValueError('metadata source video does not match file')
    recorded = metadata.get('video', {})
    if int(recorded.get('total_frames', total)) != total or abs(float(recorded.get('fps_nominal', fps))-fps) > 0.01:
        raise ValueError('Source video differs from the video recorded in metadata')


def _reconstruct(video, start, end, fps, tracking_csv, calibration, out_csv, out_video, show):
    ids = [int(calibration['segments'][name]['marker_id']) for name in ('upper_arm', 'forearm')]
    tracks = _read_step2_tracking(tracking_csv, start, end, *ids)
    n = end-start+1
    # Compute a stationary reference from the first 3 seconds, independent of future movement.
    baseline_end = min(end, start + max(1, round(3.0*fps))-1)
    ref_positions = []
    for i in range(start, baseline_end+1):
        g = _marker_geometry_prediction(calibration, tracks[i])
        if g['valid']:
            ref_positions.append(g['shoulder'])
    if not ref_positions:
        raise RuntimeError('No valid two-marker frames during first 3 seconds; cannot set shoulder origin')
    reference_xy = np.mean(ref_positions, axis=0)

    fields = ['frame', 'timestamp_s', 'video_timestamp_s_estimated',
              'shoulder_x', 'shoulder_y', 'elbow_x', 'elbow_y',
              'wrist_x', 'wrist_y', 'elbow_angle_deg', 'tracking_valid',
              'upper_detected', 'forearm_detected', 'elbow_estimate_disagreement_px']
    cap = cv2.VideoCapture(str(video))
    writer = None
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open: {video}')
    valid_count = 0
    discrepancy = []
    window = 'Reconstruction | Q closes preview'
    preview = bool(show)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        with out_csv.open('w', newline='', encoding='utf-8') as output:
            csv_writer = csv.DictWriter(output, fieldnames=fields)
            csv_writer.writeheader()
            if preview:
                cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            for frame_id in range(start, end+1):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f'Cannot decode frame {frame_id}')
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width,height))
                    if not writer.isOpened():
                        raise RuntimeError(f'Cannot write video {out_video}')
                track = tracks[frame_id]
                g = _marker_geometry_prediction(calibration, track)
                row = {field: '' for field in fields}
                row.update(frame=frame_id,
                           timestamp_s=round((frame_id-start)/fps, 7),
                           video_timestamp_s_estimated=round(frame_id/fps, 7),
                           tracking_valid=int(g['valid']),
                           upper_detected=int(track['upper_detected']),
                           forearm_detected=int(track['forearm_detected']))
                view = frame.copy()
                if g['valid']:
                    valid_count += 1
                    for name in ('shoulder','elbow','wrist'):
                        xy = g[name]-reference_xy
                        # CSV convention: x down, y right; underlying OpenCV arrays are (right,down).
                        row[f'{name}_x'] = round(float(xy[1]), 4)
                        row[f'{name}_y'] = round(float(xy[0]), 4)
                    row['elbow_angle_deg'] = round(float(g['elbow_angle_deg']), 4)
                    d = float(g['marker_elbow_disagreement_px'])
                    discrepancy.append(d)
                    row['elbow_estimate_disagreement_px'] = round(d, 4)
                    def pt(arr):
                        return tuple(np.rint(arr).astype(int))
                    cv2.line(view, pt(g['shoulder']), pt(g['elbow']), (255,160,40), 5, cv2.LINE_AA)
                    cv2.line(view, pt(g['elbow']), pt(g['wrist']), (40,210,90), 5, cv2.LINE_AA)
                    for label, color, p in (('S',(255,160,40),g['shoulder']),
                                            ('E',(20,210,240),g['elbow']),
                                            ('W',(40,210,90),g['wrist'])):
                        cv2.circle(view, pt(p), 7, color, -1, cv2.LINE_AA)
                        cv2.putText(view,label,(pt(p)[0]+9,pt(p)[1]-8),
                                    cv2.FONT_HERSHEY_SIMPLEX,.8,color,2,cv2.LINE_AA)
                    text = f'Frame {frame_id} | Angle {g["elbow_angle_deg"]:.1f} deg | Elbow disagreement {d:.1f} px'
                else:
                    text = f'Frame {frame_id} | MARKER MISSING - joint positions unavailable'
                csv_writer.writerow(row)
                cv2.rectangle(view,(0,0),(min(view.shape[1]-1,950),45),(20,20,20),-1)
                cv2.putText(view,text,(10,29),cv2.FONT_HERSHEY_SIMPLEX,.58,(245,245,245),2,cv2.LINE_AA)
                writer.write(view)
                if preview:
                    cv2.imshow(window,_fit_preview(view))
                    if (cv2.waitKey(max(1,round(1000/fps))) & 255) in (ord('q'),27):
                        cv2.destroyWindow(window)
                        preview = False
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if preview:
            cv2.destroyAllWindows()
    return {'shoulder_xy_image_px': np.round(reference_xy, 5).tolist(),
            'baseline_start_frame': start, 'baseline_end_frame': baseline_end,
            'baseline_valid_frames': len(ref_positions)}, {
            'frame_count': n, 'valid_frames': valid_count,
            'mean_elbow_estimate_disagreement_px': round(float(np.mean(discrepancy)), 4) if discrepancy else None}


def plot_joint_mosaic(joints_csv: Path, output_png: Path):
    """Render a 2x2 summary directly from the final aruco_joints.csv (no video required)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if not joints_csv.is_file():
        raise FileNotFoundError(f'Joint CSV missing: {joints_csv}. Run --step reconstruct first.')
    with joints_csv.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        required = {'timestamp_s', 'shoulder_x', 'shoulder_y', 'elbow_x', 'elbow_y',
                    'wrist_x', 'wrist_y', 'elbow_angle_deg', 'tracking_valid'}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'aruco_joints.csv lacks columns: {sorted(missing)}')
        rows = list(reader)
    if not rows:
        raise ValueError('aruco_joints.csv is empty')

    def num(value):
        try:
            return float(value) if value not in ('', None) else np.nan
        except (TypeError, ValueError):
            return np.nan

    t = np.asarray([num(r['timestamp_s']) for r in rows])
    valid = np.asarray([r.get('tracking_valid', '').strip() == '1' for r in rows])
    def series(col):
        values = np.asarray([num(r[col]) for r in rows])
        values[~valid] = np.nan  # leave visual gaps where detection failed
        return values
    points = {joint: (series(f'{joint}_x'), series(f'{joint}_y'))
              for joint in ('shoulder', 'elbow', 'wrist')}
    angles = series('elbow_angle_deg')
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    palette = {'shoulder': 'tab:blue', 'elbow': 'tab:orange', 'wrist': 'tab:green'}
    for joint, (x, y) in points.items():
        axes[0, 0].plot(t, x, label=joint.title(), color=palette[joint], linewidth=1.4)
        axes[0, 1].plot(t, y, label=joint.title(), color=palette[joint], linewidth=1.4)
        axes[1, 0].plot(y, x, label=joint.title(), color=palette[joint], linewidth=1.4)
    axes[0, 0].set(title='Vertical position over time', xlabel='Trial time (s)', ylabel='X: down (px)')
    axes[0, 1].set(title='Horizontal position over time', xlabel='Trial time (s)', ylabel='Y: right (px)')
    axes[1, 0].set(title='Joint trajectories (relative to initial shoulder)',
                   xlabel='Y: right (px)', ylabel='X: down (px)')
    axes[1, 0].invert_yaxis()  # screen/anatomical image convention: down is positive
    axes[1, 0].set_aspect('equal', adjustable='datalim')
    axes[1, 1].plot(t, angles, color='tab:purple', linewidth=1.5)
    axes[1, 1].set(title='Elbow angle over time', xlabel='Trial time (s)', ylabel='Angle (degrees)')
    for ax in axes.flat:
        ax.grid(True, alpha=0.25)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.legend(loc='best')
    valid_count = int(np.sum(valid))
    fig.suptitle(f'Joint reconstruction | {valid_count}/{len(rows)} valid frames | pixel coordinates', fontsize=15)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=160)
    plt.close(fig)
    return {'frames': len(rows), 'valid_frames': valid_count, 'plot': str(output_png)}


def run_trial(args):
    trial = args.trial.expanduser().resolve()
    if not trial.is_dir():
        raise NotADirectoryError(f'Trial directory missing: {trial}')
    metadata_path = trial / 'aruco_metadata.json'
    joints_csv = trial / 'aruco_joints.csv'
    plot_png = trial / 'aruco_joint_plots.png'
    step = args.step

    # Plotting is strictly post-processing: do not read the video or run detection.
    if step == 'plot':
        outcome = plot_joint_mosaic(joints_csv, plot_png)
        print(f'Plot saved: {outcome["plot"]} ({outcome["valid_frames"]}/{outcome["frames"]} valid frames)')
        return

    metadata = json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.is_file() else {}
    video = _video_in_trial(trial, metadata)
    fps, total = _video_info(video)
    if not metadata:
        metadata = _initial_metadata(trial, video, fps, total, args)
    _validate_metadata(metadata, video, fps, total)
    if args.retrim:
        metadata.pop('trim', None)
        metadata.pop('calibration', None)
    if args.recalibrate:
        metadata.pop('calibration', None)
    aruco = metadata['aruco']
    if args.upper_id is not None:
        aruco['upper_arm_id'] = args.upper_id
    if args.forearm_id is not None:
        aruco['forearm_id'] = args.forearm_id
    _write_json(metadata_path, metadata)

    def get_trim():
        if 'trim' not in metadata:
            raise RuntimeError('Trial not trimmed. Run --step trim first.')
        start, end = int(metadata['trim']['start_frame']), int(metadata['trim']['end_frame'])
        if start < 0 or end >= total or start >= end:
            raise ValueError('Invalid trim window in metadata')
        return start, end

    marker_csv = trial / 'aruco_markers.csv'  # persistent so stages can run independently
    with tempfile.TemporaryDirectory(prefix='mocap_') as work_dir:
        work = Path(work_dir)
        annotations_path = work / 'annotations.json'

        if step in ('all', 'trim'):
            if 'trim' not in metadata:
                print('STEP 1: Mark START [ and END ], then S to save.')
                run_video_annotation(video, annotations_path, 0)
                if not annotations_path.is_file():
                    raise RuntimeError('Trim not saved. Press S in the video annotation window.')
                metadata['trim'] = json.loads(annotations_path.read_text(encoding='utf-8'))
                metadata['trim'].pop('video_path', None)
                _write_json(metadata_path, metadata)
            else:
                print('STEP 1: Reusing saved trim. Use --retrim to redo it.')
            if step == 'trim':
                print('Trim saved in:', metadata_path)
                return

        start, end = get_trim()
        _write_json(annotations_path, metadata['trim'])

        if step in ('all', 'detect'):
            print('STEP 2: Detecting ArUco markers...')
            run_aruco_detection(video, annotations_path, aruco.get('upper_arm_id'),
                                aruco.get('forearm_id'), aruco.get('dictionary', 'DICT_4X4_50'),
                                marker_csv, None, False, True)
            ids = _read_marker_ids_from_csv(marker_csv)
            aruco['upper_arm_id'], aruco['forearm_id'] = ids
            _write_json(metadata_path, metadata)
            print('Saved:', marker_csv)
            if step == 'detect':
                return
        elif not marker_csv.is_file():
            raise FileNotFoundError(f'Missing {marker_csv}. Run --step detect first.')

        ids = _read_marker_ids_from_csv(marker_csv)
        if (int(aruco['upper_arm_id']), int(aruco['forearm_id'])) != ids:
            raise ValueError('Marker IDs in aruco_markers.csv disagree with metadata. Rerun --step detect.')

        if step in ('all', 'calibrate'):
            if 'calibration' not in metadata:
                cal_json = work / 'calibration.json'
                print('STEP 3: Click shoulder, elbow, wrist in a stationary frame; S saves.')
                run_anatomical_calibration(video, annotations_path, marker_csv, cal_json,
                                           work / 'calibration_preview.png', ids[0], ids[1],
                                           aruco.get('dictionary', 'DICT_4X4_50'), args.frame)
                if not cal_json.is_file():
                    raise RuntimeError('Calibration not saved. Press S in anatomy window.')
                metadata['calibration'] = json.loads(cal_json.read_text(encoding='utf-8'))
                for volatile in ('video_path', 'annotations_path', 'aruco_csv_path'):
                    metadata['calibration'].pop(volatile, None)
                metadata['calibration']['assumptions'] = [
                    a for a in metadata['calibration'].get('assumptions', [])
                    if 'fixed shoulder' not in a.lower()]
                _write_json(metadata_path, metadata)
            else:
                print('STEP 3: Reusing saved calibration. Use --recalibrate to redo it.')
            if step == 'calibrate':
                print('Calibration saved in:', metadata_path)
                return

        if 'calibration' not in metadata:
            raise RuntimeError('Missing anatomical calibration. Run --step calibrate first.')
        cal = metadata['calibration']
        for segment, mid in [('upper_arm', ids[0]), ('forearm', ids[1])]:
            if int(cal['segments'][segment]['marker_id']) != mid:
                raise ValueError('Marker ID changed; run --step calibrate --recalibrate')

        if step in ('all', 'reconstruct'):
            print('STEP 4: Reconstructing aruco_joints.csv and aruco_reconstruction.mp4...')
            ref, quality = _reconstruct(video, start, end, fps, marker_csv, cal,
                                        joints_csv, trial / 'aruco_reconstruction.mp4', args.show)
            metadata['reference'].update(ref)
            metadata['results'] = quality
            _write_json(metadata_path, metadata)
            print(f'Valid frames: {quality["valid_frames"]}/{quality["frame_count"]}')
            print('CSV coordinates: x=down, y=right, relative to initial shoulder (px).')
            if step == 'reconstruct':
                return

        if step == 'all':
            outcome = plot_joint_mosaic(joints_csv, plot_png)
            print('Completed: aruco_metadata.json, aruco_markers.csv, aruco_joints.csv, aruco_reconstruction.mp4, aruco_joint_plots.png')
            print('Plot saved:', outcome['plot'])
            print('No OptiTrack spatial or temporal alignment has been applied.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--trial', required=True, type=Path,
                        help='Trial directory containing one source MP4')
    parser.add_argument('--step', choices=('all', 'trim', 'detect', 'calibrate', 'reconstruct', 'plot'),
                        default='all', help='Stage to run (default: all)')
    parser.add_argument('--upper-id', type=int, default=None, help='Upper-arm ArUco marker ID (default: 1)')
    parser.add_argument('--forearm-id', type=int, default=None, help='Forearm ArUco marker ID (default: 0)')
    parser.add_argument('--dictionary', default='DICT_4X4_50')
    parser.add_argument('--frame', type=int, default=None, help='Initial stationary calibration frame')
    parser.add_argument('--condition', default=None, help='Experimental condition, e.g. slow')
    parser.add_argument('--show', action='store_true', help='Preview reconstruction (Q closes preview only)')
    parser.add_argument('--retrim', action='store_true', help='Redo trial trim and anatomical calibration')
    parser.add_argument('--recalibrate', action='store_true', help='Redo anatomical calibration')
    args = parser.parse_args()
    run_trial(args)


if __name__ == '__main__':
    main()
