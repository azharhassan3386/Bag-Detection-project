"""Sirf OpenCV se bag counting (koi dataset, training ya YOLO nahi).

Tareeqa:
  1. Background subtraction (MOG2): static background ko seekh kar sirf harkat karti cheezein nikalta hai
  2. Noise saaf karna (blur + morphology)
  3. Contours -> bounding boxes (chhoti/bahut badi cheezein filter)
  4. Centroid tracking: har bag ko ID milti hai
  5. Virtual line cross karne par bag EK baar count hota hai

Shartein (zaroori): camera STATIC ho (hilna nahi chahiye) aur bags harkat mein hon
(conveyor / loading / utarte hue). Khadi hui bags detect nahi hoti.

Examples:
    python opencv_bag_counter.py --source videos/warehouse.mp4
    python opencv_bag_counter.py --source videos/warehouse.mp4 --line 100,400,900,400 --no-show
    python opencv_bag_counter.py --source videos/warehouse.mp4 --show-mask --min-area 3000
"""
import argparse
import csv
import math
import time

import cv2
import numpy as np

GREEN = (0, 200, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video path (ya 0 = webcam)")
    ap.add_argument("--output", default="opencv_counted.mp4")
    ap.add_argument("--csv", default="opencv_count_log.csv")
    ap.add_argument("--line", default=None, help="x1,y1,x2,y2 (na dein to click se banayein)")
    ap.add_argument("--direction", choices=["any", "forward", "backward"], default="any",
                    help="forward = line ki + side se - side; left-to-right line par forward = neeche se upar")
    ap.add_argument("--min-area", type=int, default=2000, help="isse chhoti cheezein noise")
    ap.add_argument("--max-area-frac", type=float, default=0.5, help="frame ka itna hissa se bara = ignore")
    ap.add_argument("--var-threshold", type=float, default=40, help="kam = zyada sensitive")
    ap.add_argument("--history", type=int, default=300)
    ap.add_argument("--max-dist", type=float, default=90, help="tracking: ek frame mein max harkat (pixels)")
    ap.add_argument("--max-missed", type=int, default=12, help="itni frames gayab hone par ID khatam")
    ap.add_argument("--warmup", type=int, default=30, help="shuru ki frames jin mein background seekha jata hai")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--show-mask", action="store_true", help="mask ki window bhi dikhayein (tuning ke liye)")
    return ap.parse_args()


def pick_line(frame):
    pts = []
    win = "Draw counting line"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x, y))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        canvas = frame.copy()
        for p in pts:
            cv2.circle(canvas, p, 6, YELLOW, -1)
        if len(pts) == 2:
            cv2.line(canvas, pts[0], pts[1], YELLOW, 3)
        cv2.putText(canvas, "Click 2 points | Enter=confirm | r=reset | q=quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2)
        cv2.imshow(win, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10) and len(pts) == 2:
            break
        if key == ord("r"):
            pts.clear()
        if key == ord("q"):
            cv2.destroyAllWindows()
            raise SystemExit("Cancelled")
    cv2.destroyWindow(win)
    return pts[0], pts[1]


def side_of_line(p, a, b):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def within_segment(p, a, b):
    ab = np.array(b, float) - np.array(a, float)
    ap = np.array(p, float) - np.array(a, float)
    d = float(ab @ ab)
    if d == 0:
        return False
    return 0.0 <= float(ap @ ab) / d <= 1.0


def direction_ok(prev, cur, mode):
    if mode == "any":
        return True
    return (prev > 0 > cur) if mode == "forward" else (prev < 0 < cur)


class CentroidTracker:
    """Simple tracker: nazdeek-tareen centroid ko wohi ID milti hai."""

    def __init__(self, max_dist, max_missed):
        self.next_id = 1
        self.tracks = {}  # id -> dict(c, box, missed)
        self.max_dist = max_dist
        self.max_missed = max_missed

    def update(self, dets):
        """dets: list of (cx, cy, box). Return {id: (cx, cy, box)} is frame ke matched tracks."""
        pairs = []
        for tid, t in self.tracks.items():
            for j, (cx, cy, _) in enumerate(dets):
                d = math.hypot(cx - t["c"][0], cy - t["c"][1])
                if d <= self.max_dist:
                    pairs.append((d, tid, j))
        pairs.sort()
        used_t, used_d, out = set(), set(), {}
        for d, tid, j in pairs:
            if tid in used_t or j in used_d:
                continue
            used_t.add(tid)
            used_d.add(j)
            cx, cy, box = dets[j]
            self.tracks[tid].update(c=(cx, cy), box=box, missed=0)
            out[tid] = (cx, cy, box)
        for tid in list(self.tracks):
            if tid not in used_t:
                self.tracks[tid]["missed"] += 1
                if self.tracks[tid]["missed"] > self.max_missed:
                    del self.tracks[tid]
        for j, (cx, cy, box) in enumerate(dets):
            if j not in used_d:
                self.tracks[self.next_id] = {"c": (cx, cy), "box": box, "missed": 0}
                out[self.next_id] = (cx, cy, box)
                self.next_id += 1
        return out


def draw_dashboard(frame, total, live, fps):
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (290, 120), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame, f"Count: {total}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(frame, f"Objects: {live}", (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 255, 200), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 255), 2)


def main():
    args = parse_args()
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Video nahi khul rahi: {args.source}")
    ok, first = cap.read()
    if not ok:
        raise SystemExit("Video mein frames nahi hain")
    h, w = first.shape[:2]
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30

    if args.line:
        x1, y1, x2, y2 = map(int, args.line.split(","))
        a, b = (x1, y1), (x2, y2)
    elif args.no_show:
        a, b = (0, h // 2), (w, h // 2)
        print(f"--line nahi diya, beech ki line use ho rahi hai {a}->{b}")
    else:
        a, b = pick_line(first)

    if isinstance(src, str):
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
    log = open(args.csv, "w", newline="")
    log_w = csv.writer(log)
    log_w.writerow(["count_no", "track_id", "frame", "time_sec"])

    bg = cv2.createBackgroundSubtractorMOG2(history=args.history, varThreshold=args.var_threshold,
                                            detectShadows=True)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    tracker = CentroidTracker(args.max_dist, args.max_missed)
    max_area = args.max_area_frac * w * h

    counted, last_side = set(), {}
    prev_t, fps, frame_no = time.time(), 0.0, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        blur = cv2.GaussianBlur(frame, (5, 5), 0)
        mask = bg.apply(blur)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)  # shadows (127) hata do
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

        dets = []
        if frame_no >= args.warmup:
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                area = cv2.contourArea(c)
                if area < args.min_area or area > max_area:
                    continue
                x, y, bw, bh = cv2.boundingRect(c)
                dets.append((x + bw / 2.0, y + bh / 2.0, (x, y, x + bw, y + bh)))

        tracked = tracker.update(dets) if frame_no >= args.warmup else {}

        for tid, (cx, cy, (x1, y1, x2, y2)) in tracked.items():
            s = side_of_line((cx, cy), a, b)
            if s != 0:
                prev = last_side.get(tid)
                if (prev is not None and prev * s < 0 and tid not in counted
                        and within_segment((cx, cy), a, b) and direction_ok(prev, s, args.direction)):
                    counted.add(tid)
                    log_w.writerow([len(counted), tid, frame_no, round(frame_no / src_fps, 2)])
                last_side[tid] = s
            color = RED if tid in counted else GREEN
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"ID {tid}", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.circle(frame, (int(cx), int(cy)), 3, color, -1)

        now = time.time()
        inst = 1.0 / max(now - prev_t, 1e-6)
        fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
        prev_t = now
        frame_no += 1

        cv2.line(frame, a, b, YELLOW, 3)
        if frame_no <= args.warmup:
            cv2.putText(frame, "Learning background...", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, YELLOW, 2)
        draw_dashboard(frame, len(counted), len(tracked), fps)
        writer.write(frame)

        if not args.no_show:
            cv2.imshow("OpenCV Bag Counter (q to quit)", frame)
            if args.show_mask:
                cv2.imshow("Mask", mask)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    writer.release()
    log.close()
    cv2.destroyAllWindows()
    print(f"Total bags counted: {len(counted)}")
    print(f"Video: {args.output} | Log: {args.csv}")


if __name__ == "__main__":
    main()
