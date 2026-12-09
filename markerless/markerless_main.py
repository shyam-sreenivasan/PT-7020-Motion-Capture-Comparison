import os
import csv
import glob
import json
import argparse

import cv2
import numpy as np
import mediapipe as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mediapipe.tasks.python import vision, BaseOptions


here       = os.path.dirname(os.path.abspath(__file__))
root       = os.path.dirname(here)
model_path = os.path.join(here, "models", "pose_landmarker_heavy.task")
vis_thresh = 0.5

#mediapipe pose indices for shoulder, elbow, wrist on each side
sides  = {"left": (11, 13, 15), "right": (12, 14, 16)}
joints = ("shoulder", "elbow", "wrist")

fields = ["frame", "timestamp_s",
          "shoulder_x", "shoulder_y", "elbow_x", "elbow_y", "wrist_x", "wrist_y",
          "elbow_angle_deg", "tracking_valid",
          "shoulder_visibility", "elbow_visibility", "wrist_visibility"]


def unit(v):

    n = float(np.linalg.norm(v))
    if n < 1e-8:
        raise ValueError("zero length vector")

    return np.asarray(v, dtype=float) / n


#same math as _anatomical_angle_deg in aruco_main.py, vectors are (col, row)
def elbow_angle(u, f):

    u = unit(u)
    f = unit(f)

    return np.degrees(np.arctan2(u[1] * f[0] - u[0] * f[1], np.dot(u, f)))


def detect(video, start, end, fps):

    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1)
    lmk = vision.PoseLandmarker.create_from_options(opts)

    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    #pixel xy and visibility for both arms, None if no pose found
    raw = {}

    for f in range(start, end + 1):

        ok, img = cap.read()
        if not ok:
            raise RuntimeError("cannot read frame %s" % f)

        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        im = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        #video mode needs a timestamp in ms, use frame over fps
        ts = int(round(f * 1000.0 / fps))
        res = lmk.detect_for_video(im, ts)

        if not res.pose_landmarks:
            raw[f] = None
            continue

        pose = res.pose_landmarks[0]
        raw[f] = {}

        for s, idx in sides.items():

            pts = np.array([[pose[i].x * w, pose[i].y * h] for i in idx])
            vis = np.array([pose[i].visibility or 0.0 for i in idx])
            raw[f][s] = (pts, vis)

    cap.release()
    lmk.close()

    return raw


#arm facing the camera is the side with higher mean visibility, missing poses count as 0
def pick_side(raw):

    means = {}
    for s in sides:

        tot = [v[s][1].mean() if v is not None else 0.0 for v in raw.values()]
        means[s] = float(np.mean(tot))

    side = max(means, key=means.get)

    return side, means


def build_rows(raw, side, start, end, fps):

    valid = {}
    for f in range(start, end + 1):

        valid[f] = raw[f] is not None and bool(np.all(raw[f][side][1] >= vis_thresh))

    #reference shoulder is the mean over the first 3 s of the trim window, like aruco_main.py
    base_end = min(end, start + max(1, round(3.0 * fps)) - 1)
    ref_pts = [raw[f][side][0][0] for f in range(start, base_end + 1) if valid[f]]
    if not ref_pts:
        raise RuntimeError("no valid frames in first 3 s, cannot set shoulder origin")

    ref = np.mean(ref_pts, axis=0)

    rows = []
    for f in range(start, end + 1):

        row = {k: "" for k in fields}
        row["frame"] = f
        row["timestamp_s"] = round((f - start) / fps, 7)
        row["tracking_valid"] = int(valid[f])

        if raw[f] is not None:

            pts, vis = raw[f][side]
            for j, name in enumerate(joints):
                row[name + "_visibility"] = round(float(vis[j]), 4)

        if valid[f]:

            #csv x is down (row) and y is right (col), relative to reference shoulder
            for j, name in enumerate(joints):

                d = pts[j] - ref
                row[name + "_x"] = round(float(d[1]), 4)
                row[name + "_y"] = round(float(d[0]), 4)

            row["elbow_angle_deg"] = round(float(elbow_angle(pts[1] - pts[0], pts[2] - pts[1])), 4)

        rows.append(row)

    return rows, ref, base_end, len(ref_pts)


def write_video(video, out, raw, side, rows, start, fps):

    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    wr = None

    cols = [(255, 160, 40), (20, 210, 240), (40, 210, 90)]

    for row in rows:

        f = row["frame"]
        ok, img = cap.read()
        if not ok:
            raise RuntimeError("cannot read frame %s" % f)

        if wr is None:

            h, w = img.shape[:2]
            wr = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        if raw[f] is not None:

            p = [tuple(int(round(c)) for c in q) for q in raw[f][side][0]]

            #gray when below the visibility threshold so dropouts are easy to see
            if row["tracking_valid"]:
                c1, c2, cj = cols[0], cols[2], cols
            else:
                c1, c2, cj = (140, 140, 140), (140, 140, 140), [(140, 140, 140)] * 3

            cv2.line(img, p[0], p[1], c1, 5, cv2.LINE_AA)
            cv2.line(img, p[1], p[2], c2, 5, cv2.LINE_AA)

            for q, lab, c in zip(p, "SEW", cj):

                cv2.circle(img, q, 7, c, -1, cv2.LINE_AA)
                cv2.putText(img, lab, (q[0] + 9, q[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2, cv2.LINE_AA)

        if row["tracking_valid"]:
            txt = "frame %s  %s arm  angle %.1f deg" % (f, side, row["elbow_angle_deg"])
        else:
            txt = "frame %s  %s arm  low visibility, no output" % (f, side)

        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, 45), (20, 20, 20), -1)
        cv2.putText(img, txt, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 245, 245), 2, cv2.LINE_AA)

        wr.write(img)

    cap.release()
    wr.release()


def read_col(rows, col):

    return np.array([float(r[col]) if r[col] != "" else np.nan for r in rows])


#position and angle panels from aruco_joint_plots.png, without the trajectory panel
def plot_joints(csv_path, png, side):

    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))

    t = read_col(rows, "timestamp_s")
    ang = read_col(rows, "elbow_angle_deg")
    n_valid = sum(r["tracking_valid"] == "1" for r in rows)

    fig = plt.figure(figsize=(15, 10))
    gs  = fig.add_gridspec(2, 2)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])
    pal = {"shoulder": "tab:blue", "elbow": "tab:orange", "wrist": "tab:green"}

    for j in joints:

        ax1.plot(t, read_col(rows, j + "_x"), label=j.title(), color=pal[j], linewidth=1.4)
        ax2.plot(t, read_col(rows, j + "_y"), label=j.title(), color=pal[j], linewidth=1.4)

    ax1.set(title="Vertical position over time", xlabel="Trial time (s)", ylabel="X: down (px)")
    ax2.set(title="Horizontal position over time", xlabel="Trial time (s)", ylabel="Y: right (px)")

    ax3.plot(t, ang, color="tab:purple", linewidth=1.5)
    ax3.set(title="Elbow angle over time", xlabel="Trial time (s)", ylabel="Angle (degrees)")

    for ax in (ax1, ax2, ax3):
        ax.grid(True, alpha=0.25)

    ax1.legend(loc="best")
    ax2.legend(loc="best")

    fig.suptitle("Markerless joint reconstruction (MediaPipe, %s arm) | %s/%s valid frames | pixel coordinates" % (side, n_valid, len(rows)), fontsize=15)

    plt.tight_layout()
    fig.savefig(png, dpi=160)
    plt.close(fig)


def run_trial(trial):

    meta = json.load(open(os.path.join(trial, "aruco_metadata.json")))
    video = os.path.join(trial, meta.get("source_video", "input.mp4"))

    start = int(meta["trim"]["start_frame"])
    end   = int(meta["trim"]["end_frame"])

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    #make sure this is the same video shyam processed
    if total != int(meta["video"]["total_frames"]) or abs(fps - float(meta["video"]["fps_nominal"])) > 0.01:
        raise ValueError("video in %s does not match aruco_metadata.json" % trial)

    raw = detect(video, start, end, fps)
    side, means = pick_side(raw)
    rows, ref, base_end, n_ref = build_rows(raw, side, start, end, fps)

    csv_path = os.path.join(trial, "markerless_joints.csv")
    with open(csv_path, "w", newline="") as fh:

        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)

    n_valid = sum(r["tracking_valid"] for r in rows)
    n_pose = sum(v is not None for v in raw.values())

    out = {
        "method": "markerless",
        "trial_id": os.path.basename(os.path.normpath(trial)),
        "source_video": os.path.basename(video),
        "model": {
            "name": "mediapipe pose landmarker heavy",
            "file": os.path.basename(model_path),
            "mediapipe_version": mp.__version__,
            "running_mode": "VIDEO",
            "timestamps": "round(frame * 1000 / fps) ms",
            "num_poses": 1,
        },
        "side": side,
        "side_rule": "higher mean visibility of shoulder, elbow, wrist over the trim window",
        "mean_visibility": {s: round(v, 4) for s, v in means.items()},
        "landmark_indices": dict(zip(joints, sides[side])),
        "visibility_threshold": vis_thresh,
        "video": {"fps_nominal": fps, "total_frames": total, "width_px": w, "height_px": h},
        "trim": {"start_frame": start, "end_frame": end, "end_inclusive": True, "source": "aruco_metadata.json trim"},
        "reference": {
            "method": "mean markerless shoulder position over first 3 seconds of trim window",
            "shoulder_xy_image_px": np.round(ref, 5).tolist(),
            "xy_order": "image column rightward, image row downward",
            "baseline_start_frame": start,
            "baseline_end_frame": base_end,
            "baseline_valid_frames": n_ref,
        },
        "coordinates": {"csv_axes": "x down, y right", "units": "pixels", "origin": "reference shoulder"},
        "angle": "same as _anatomical_angle_deg in aruco_main.py, signed, 0 = straight, from elbow minus shoulder and wrist minus elbow",
        "filtering": "no filtering added by this script, but mediapipe VIDEO mode tracks across frames and smooths landmarks internally",
        "results": {"frame_count": len(rows), "pose_detected_frames": n_pose, "valid_frames": n_valid},
        "outputs": {
            "joints_csv": "markerless_joints.csv",
            "joint_plots_png": "markerless_joint_plots.png",
            "reconstructed_video": "markerless_reconstruction.mp4",
        },
    }
    with open(os.path.join(trial, "markerless_metadata.json"), "w") as fh:
        json.dump(out, fh, indent=2)

    plot_joints(csv_path, os.path.join(trial, "markerless_joint_plots.png"), side)
    write_video(video, os.path.join(trial, "markerless_reconstruction.mp4"), raw, side, rows, start, fps)

    print("%s side %s valid %s/%s" % (out["trial_id"], side, n_valid, len(rows)))


if __name__ == "__main__":

    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", help="trial folder, e.g. data/elbow-flexion-extension/trial1")
    ap.add_argument("--all", action="store_true", help="run every trial folder under data")
    args = ap.parse_args()

    if args.all:
        trials = sorted(glob.glob(os.path.join(root, "data", "*", "trial*")))
    elif args.trial:
        trials = [args.trial]
    else:
        ap.error("give --trial or --all")

    for trial in trials:
        run_trial(trial)
