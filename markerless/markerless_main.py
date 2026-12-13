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


here = os.path.dirname(os.path.abspath(__file__))

#data lives one folder up from this script in the repo
root = os.path.dirname(here)
model_path = os.path.join(here, "models", "pose_landmarker_heavy.task")
vis_thresh = 0.5

#mediapipe pose indices for shoulder, elbow, wrist, hip on each side
sides = {"left": (11, 13, 15, 23), "right": (12, 14, 16, 24)}
joints = ("shoulder", "elbow", "wrist")

fields = ["frame", "timestamp_s",
          "shoulder_x", "shoulder_y", "elbow_x", "elbow_y", "wrist_x", "wrist_y",
          "elbow_angle_deg", "tracking_valid",
          "shoulder_visibility", "elbow_visibility", "wrist_visibility"]

#shoulder trials also get the hip, the body midline and a shoulder angle
shoulder_fields = ["hip_x", "hip_y", "mid_shoulder_x", "mid_shoulder_y", "mid_hip_x", "mid_hip_y",
                   "shoulder_angle_deg", "hip_visibility", "other_shoulder_visibility", "other_hip_visibility"]

#csv names are motion_mode_mocap_trial.csv
name_map = {
    "elbow-flexion-extension": ("elbowflexion", "slowmo"),
    "elbow-flexion-extension-fast": ("elbowflexion", "fastmo"),
    "elbow-static": ("elbowflexion", "static"),
    "shoulder-abduction": ("shoulderabduction", "slowmo"),
    "shoulder-abduction-fast": ("shoulderabduction", "fastmo"),
    "shoulder-static": ("shoulderabduction", "static"),
}


def csv_name(trial):

    motion, mode = name_map[os.path.basename(os.path.dirname(trial))]

    return "%s_%s_markerless_%s.csv" % (motion, mode, os.path.basename(trial))


def unit(v):

    n = float(np.linalg.norm(v))
    if n < 1e-8:
        raise ValueError("zero length vector")

    return np.asarray(v, dtype=float) / n


#signed angle between two segments, 0 when they point the same way, vectors are (col, row)
def elbow_angle(u, f):

    u = unit(u)
    f = unit(f)

    return np.degrees(np.arctan2(u[1] * f[0] - u[0] * f[1], np.dot(u, f)))


#upper arm against the body midline (mid shoulders to mid hips) so it matches the chest markers
#0 with the arm down at the side, abduction of the right arm in the frontal view is positive
def shoulder_angle(s, e, mid_s, mid_h):

    return elbow_angle(e - s, mid_h - mid_s)


def detect(video, start, end, fps):

    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1)
    lmk = vision.PoseLandmarker.create_from_options(opts)

    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    #pixel xy and visibility for both sides, None if no pose found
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


#arm facing the camera is the side with higher mean arm visibility, missing poses count as 0
def pick_side(raw):

    means = {}
    for s in sides:

        tot = [v[s][1][:3].mean() if v is not None else 0.0 for v in raw.values()]
        means[s] = float(np.mean(tot))

    side = max(means, key=means.get)

    return side, means


def build_rows(raw, side, start, end, fps, shoulder):

    cols = fields + shoulder_fields if shoulder else fields

    #elbow trials need shoulder, elbow, wrist, shoulder trials need shoulder, elbow, hip
    need = [0, 1, 3] if shoulder else [0, 1, 2]
    names = joints + ("hip",) if shoulder else joints

    #the midline also needs the shoulder and hip on the other side
    other = "left" if side == "right" else "right"

    valid = {}
    for f in range(start, end + 1):

        valid[f] = raw[f] is not None and bool(np.all(raw[f][side][1][need] >= vis_thresh))

        if shoulder and valid[f]:
            valid[f] = bool(np.all(raw[f][other][1][[0, 3]] >= vis_thresh))

    #reference shoulder is the mean over the first 3 s of the trim window
    base_end = min(end, start + max(1, round(3.0 * fps)) - 1)
    ref_pts = [raw[f][side][0][0] for f in range(start, base_end + 1) if valid[f]]
    if not ref_pts:
        raise RuntimeError("no valid frames in first 3 s, cannot set shoulder origin")

    ref = np.mean(ref_pts, axis=0)

    rows = []
    for f in range(start, end + 1):

        row = {k: "" for k in cols}
        row["frame"] = f
        row["timestamp_s"] = round((f - start) / fps, 7)
        row["tracking_valid"] = int(valid[f])

        if raw[f] is not None:

            pts, vis = raw[f][side]
            for j, name in enumerate(joints):
                row[name + "_visibility"] = round(float(vis[j]), 4)

            if shoulder:

                ovis = raw[f][other][1]
                row["hip_visibility"] = round(float(vis[3]), 4)
                row["other_shoulder_visibility"] = round(float(ovis[0]), 4)
                row["other_hip_visibility"] = round(float(ovis[3]), 4)

        if valid[f]:

            #csv x is down (row) and y is right (col), relative to reference shoulder
            #each landmark is written when it is visible, the wrist leaves the frame in shoulder trials
            for j, name in enumerate(names):

                if vis[j] < vis_thresh:
                    continue

                d = pts[j] - ref
                row[name + "_x"] = round(float(d[1]), 4)
                row[name + "_y"] = round(float(d[0]), 4)

            if np.all(vis[:3] >= vis_thresh):
                row["elbow_angle_deg"] = round(float(elbow_angle(pts[1] - pts[0], pts[2] - pts[1])), 4)

            #shoulder angle is upper arm against the midline, no wrist needed
            if shoulder:

                opts = raw[f][other][0]
                mid_s = (pts[0] + opts[0]) / 2
                mid_h = (pts[3] + opts[3]) / 2

                for name, q in (("mid_shoulder", mid_s), ("mid_hip", mid_h)):

                    d = q - ref
                    row[name + "_x"] = round(float(d[1]), 4)
                    row[name + "_y"] = round(float(d[0]), 4)

                row["shoulder_angle_deg"] = round(float(shoulder_angle(pts[0], pts[1], mid_s, mid_h)), 4)

        rows.append(row)

    return rows, cols, ref, base_end, len(ref_pts)


def write_video(video, out, raw, side, rows, start, fps, shoulder):

    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    wr = None

    cols = [(255, 160, 40), (20, 210, 240), (40, 210, 90)]
    gray = (140, 140, 140)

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
            wv = row["wrist_x"] != ""
            if row["tracking_valid"]:
                c1, c2, cj = cols[0], cols[2] if wv else gray, [cols[0], cols[1], cols[2] if wv else gray]
            else:
                c1, c2, cj = gray, gray, [gray] * 3

            #shoulder trials draw the body midline the shoulder angle is measured from
            if shoulder:

                other = "left" if side == "right" else "right"
                o = raw[f][other][0]
                ms = tuple(int(round(c)) for c in (raw[f][side][0][0] + o[0]) / 2)
                mh = tuple(int(round(c)) for c in (raw[f][side][0][3] + o[3]) / 2)

                ch = (230, 230, 230) if row["shoulder_angle_deg"] != "" else gray
                cv2.line(img, ms, mh, ch, 3, cv2.LINE_AA)
                cv2.circle(img, ms, 7, ch, -1, cv2.LINE_AA)
                cv2.circle(img, mh, 7, ch, -1, cv2.LINE_AA)
                cv2.putText(img, "M", (mh[0] + 9, mh[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ch, 2, cv2.LINE_AA)

            cv2.line(img, p[0], p[1], c1, 5, cv2.LINE_AA)
            cv2.line(img, p[1], p[2], c2, 5, cv2.LINE_AA)

            for q, lab, c in zip(p[:3], "SEW", cj):

                cv2.circle(img, q, 7, c, -1, cv2.LINE_AA)
                cv2.putText(img, lab, (q[0] + 9, q[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2, cv2.LINE_AA)

        if shoulder and row["tracking_valid"] and row["elbow_angle_deg"] != "":
            txt = "frame %s  %s arm  shoulder %.1f  elbow %.1f deg" % (f, side, row["shoulder_angle_deg"], row["elbow_angle_deg"])
        elif shoulder and row["tracking_valid"]:
            txt = "frame %s  %s arm  shoulder %.1f deg  wrist not visible" % (f, side, row["shoulder_angle_deg"])
        elif not row["tracking_valid"]:
            txt = "frame %s  %s arm  low visibility, no output" % (f, side)
        else:
            txt = "frame %s  %s arm  angle %.1f deg" % (f, side, row["elbow_angle_deg"])

        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, 45), (20, 20, 20), -1)
        cv2.putText(img, txt, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 245, 245), 2, cv2.LINE_AA)

        wr.write(img)

    cap.release()
    wr.release()


def read_col(rows, col):

    return np.array([float(r[col]) if r[col] != "" else np.nan for r in rows])


#2x2 plot of joint positions over time, joint paths and angles
def plot_joints(csv_path, png, side, shoulder):

    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))

    t = read_col(rows, "timestamp_s")
    n_valid = sum(r["tracking_valid"] == "1" for r in rows)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    pal = {"shoulder": "tab:blue", "elbow": "tab:orange", "wrist": "tab:green", "hip": "tab:gray",
           "mid_shoulder": "tab:cyan", "mid_hip": "tab:brown"}

    for j in (joints + ("hip", "mid_shoulder", "mid_hip") if shoulder else joints):

        x = read_col(rows, j + "_x")
        y = read_col(rows, j + "_y")

        lab = j.replace("_", " ").title()
        axes[0, 0].plot(t, x, label=lab, color=pal[j], linewidth=1.4)
        axes[0, 1].plot(t, y, label=lab, color=pal[j], linewidth=1.4)
        axes[1, 0].plot(y, x, label=lab, color=pal[j], linewidth=1.4)

    axes[0, 0].set(title="Vertical position over time", xlabel="Trial time (s)", ylabel="X: down (px)")
    axes[0, 1].set(title="Horizontal position over time", xlabel="Trial time (s)", ylabel="Y: right (px)")
    axes[1, 0].set(title="Joint trajectories (relative to initial shoulder)", xlabel="Y: right (px)", ylabel="X: down (px)")
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_aspect("equal", adjustable="datalim")

    if shoulder:

        axes[1, 1].plot(t, read_col(rows, "shoulder_angle_deg"), color="tab:red", linewidth=1.5, label="Shoulder")
        axes[1, 1].plot(t, read_col(rows, "elbow_angle_deg"), color="tab:purple", linewidth=1.5, label="Elbow")
        axes[1, 1].legend(loc="best")
        axes[1, 1].set(title="Joint angles over time", xlabel="Trial time (s)", ylabel="Angle (degrees)")

    else:

        axes[1, 1].plot(t, read_col(rows, "elbow_angle_deg"), color="tab:purple", linewidth=1.5)
        axes[1, 1].set(title="Elbow angle over time", xlabel="Trial time (s)", ylabel="Angle (degrees)")

    for ax in axes.flat:
        ax.grid(True, alpha=0.25)

    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.legend(loc="best")

    fig.suptitle("Markerless joint reconstruction (MediaPipe, %s arm), %s/%s valid frames, pixel coordinates" % (side, n_valid, len(rows)), fontsize=15)

    plt.tight_layout()
    fig.savefig(png, dpi=160)
    plt.close(fig)


#trim from metadata.json when there is one, otherwise the hand close trim from find_trim.py
def get_trim(trial, fps, total):

    mpath = os.path.join(trial, "metadata.json")

    if os.path.exists(mpath):

        meta = json.load(open(mpath))

        #make sure the video matches the one metadata.json was made from
        if total != int(meta["video"]["total_frames"]) or abs(fps - float(meta["video"]["fps_nominal"])) > 0.01:
            raise ValueError("video in %s does not match metadata.json" % trial)

        return int(meta["trim"]["start_frame"]), int(meta["trim"]["end_frame"]), "metadata.json trim"

    tpath = os.path.join(trial, "markerless_trim.json")
    if not os.path.exists(tpath):
        raise FileNotFoundError("no metadata.json or markerless_trim.json in %s, run find_trim.py first" % trial)

    tr = json.load(open(tpath))
    if total != int(tr["total_frames"]):
        raise ValueError("video in %s does not match markerless_trim.json" % trial)

    return int(tr["start_frame"]), int(tr["end_frame"]), "markerless_trim.json, %s" % tr["note"]


def run_trial(trial, force_side=None):

    trial = os.path.abspath(trial)
    video = os.path.join(trial, "input.mp4")
    movement = os.path.basename(os.path.dirname(trial))
    shoulder = movement.startswith("shoulder")

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    start, end, trim_src = get_trim(trial, fps, total)

    raw = detect(video, start, end, fps)
    side, means = pick_side(raw)

    rule = "higher mean visibility of shoulder, elbow, wrist over the trim window"
    if force_side:
        side = force_side
        rule = "set by hand with side argument"

    rows, cols, ref, base_end, n_ref = build_rows(raw, side, start, end, fps, shoulder)

    csv_path = os.path.join(trial, csv_name(trial))
    with open(csv_path, "w", newline="") as fh:

        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)

    n_valid = sum(r["tracking_valid"] for r in rows)
    n_pose = sum(v is not None for v in raw.values())

    marks = dict(zip(joints + ("hip",), sides[side])) if shoulder else dict(zip(joints, sides[side][:3]))

    out = {
        "method": "markerless",
        "movement": movement,
        "trial_id": os.path.basename(trial),
        "source_video": "input.mp4",
        "model": {
            "name": "mediapipe pose landmarker heavy",
            "file": os.path.basename(model_path),
            "mediapipe_version": mp.__version__,
            "running_mode": "VIDEO",
            "timestamps": "round(frame * 1000 / fps) ms",
            "num_poses": 1,
        },
        "side": side,
        "side_rule": rule,
        "mean_visibility": {s: round(v, 4) for s, v in means.items()},
        "landmark_indices": marks,
        "visibility_threshold": vis_thresh,
        "valid_rule": "tracking_valid needs shoulder, elbow, hip and the other shoulder and hip for the midline; wrist position is written only when the wrist is visible, elbow angle also needs the wrist" if shoulder else "tracking_valid needs shoulder, elbow, wrist",
        "video": {"fps_nominal": fps, "total_frames": total, "width_px": w, "height_px": h},
        "trim": {"start_frame": start, "end_frame": end, "end_inclusive": True, "source": trim_src},
        "reference": {
            "method": "mean markerless shoulder position over first 3 seconds of trim window",
            "shoulder_xy_image_px": np.round(ref, 5).tolist(),
            "xy_order": "image column rightward, image row downward",
            "baseline_start_frame": start,
            "baseline_end_frame": base_end,
            "baseline_valid_frames": n_ref,
        },
        "coordinates": {"csv_axes": "x down, y right", "units": "pixels", "origin": "reference shoulder"},
        "angle": "same as _anatomical_angle_deg in main.py, signed, 0 = straight, from elbow minus shoulder and wrist minus elbow",
        "filtering": "no filtering added by this script, but mediapipe VIDEO mode tracks across frames and smooths landmarks internally",
        "results": {"frame_count": len(rows), "pose_detected_frames": n_pose, "valid_frames": n_valid},
        "outputs": {
            "joints_csv": csv_name(trial),
            "joint_plots_png": "markerless_joint_plots.png",
            "reconstructed_video": "markerless_reconstruction.mp4",
        },
    }

    if shoulder:
        out["shoulder_angle"] = "same signed math from elbow minus shoulder and mid hip minus mid shoulder (body midline, to match the chest markers), 0 = arm down along the trunk, no wrist needed"
        out["landmark_indices"]["other_shoulder"] = sides["left" if side == "right" else "right"][0]
        out["landmark_indices"]["other_hip"] = sides["left" if side == "right" else "right"][3]
        out["results"]["shoulder_angle_frames"] = sum(r["shoulder_angle_deg"] != "" for r in rows)

    with open(os.path.join(trial, "markerless_metadata.json"), "w") as fh:
        json.dump(out, fh, indent=2)

    plot_joints(csv_path, os.path.join(trial, "markerless_joint_plots.png"), side, shoulder)
    write_video(video, os.path.join(trial, "markerless_reconstruction.mp4"), raw, side, rows, start, fps, shoulder)

    print("%s/%s side %s valid %s/%s" % (movement, out["trial_id"], side, n_valid, len(rows)))


if __name__ == "__main__":

    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", help="trial folder, e.g. data/elbow-flexion-extension/trial1")
    ap.add_argument("--all", action="store_true", help="run every folder under data that has input.mp4")
    ap.add_argument("--side", choices=("left", "right"), help="force the arm instead of picking by visibility")
    args = ap.parse_args()

    if args.all:
        trials = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(root, "data", "*", "*", "input.mp4")))
    elif args.trial:
        trials = [args.trial]
    else:
        ap.error("give --trial or --all")

    for trial in trials:
        run_trial(trial, args.side)
