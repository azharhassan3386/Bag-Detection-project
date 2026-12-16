"""Real-time bag counting: YOLO11 + ByteTrack + virtual line.

- Pehli frame par 2 click se counting line banayein (ya --line do).
- Har bag sirf EK baar count hota hai jab uska center line cross kare; count ke baad box laal ho jata hai.
- Dashboard: count, live detections, FPS. Annotated video + CSV log khud save hota hai.

Examples:
    python count_bags.py --weights best.pt --source videos/warehouse.mp4
    python count_bags.py --weights best.pt --source videos/warehouse.mp4 --line 100,400,900,400 --no-show
    python count_bags.py --weights best.pt --source videos/warehouse.mp4 --classes 0 --direction forward
"""
import argparse
import csv
import time

import cv2
import numpy as np
from ultralytics import YOLO

GREEN = (0, 200, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", default="output_counted.mp4")
    ap.add_argument("--csv", default="count_log.csv", help="har count ka log")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--device", default=None, help="0 ya cpu")
    ap.add_argument("--classes", type=int, nargs="+", default=None,
                    help="sirf in class ids ko count karein, maslan --classes 0")
    ap.add_argument("--direction", choices=["any", "forward", "backward"], default="any",
                    help="forward = bag line ki + side se - side ki taraf jaye, backward = ulta. "
                         "Line point1->point2 banayein; left-to-right line ke liye forward = neeche se upar")
    ap.add_argument("--line", default=None, help="x1,y1,x2,y2")
    ap.add_argument("--no-show", action="store_true", help="live window na kholein")
    return ap.parse_args()


def pick_line(frame):
    """2 click se line. Enter = confirm, r = reset, q = quit."""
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
    ab = np.array(b, dtype=float) - np.array(a, dtype=float)
    ap = np.array(p, dtype=float) - np.array(a, dtype=float)
    denom = float(ab @ ab)
    if denom == 0:
        return False
    t = float(ap @ ab) / denom
    return 0.0 <= t <= 1.0


def direction_ok(prev, cur, mode):
    if mode == "any":
        return True
    if mode == "forward":
        return prev > 0 > cur
    return prev < 0 < cur


def draw_dashboard(frame, total, live, fps):
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (290, 120), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame, f"Count: {total}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(frame, f"Detections: {live}", (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 255, 200), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 255), 2)


def main():
    args = parse_args()
    model = YOLO(args.weights)

    cap = cv2.VideoCapture(args.source)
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

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
    log = open(args.csv, "w", newline="")
    log_w = csv.writer(log)
    log_w.writerow(["count_no", "track_id", "frame", "time_sec"])

    counted_ids = set()
    last_side = {}
    prev_t = time.time()
    fps = 0.0
    frame_no = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        result = model.track(
            frame, persist=True, tracker=args.tracker, conf=args.conf, iou=args.iou,
            imgsz=args.imgsz, device=args.device, classes=args.classes, verbose=False,
        )[0]

        live = 0
        if result.boxes is not None and result.boxes.id is not None:
            ids = result.boxes.id.int().cpu().tolist()
            boxes = result.boxes.xyxy.cpu().numpy()
            live = len(ids)

            for tid, (x1, y1, x2, y2) in zip(ids, boxes):
                center = (float((x1 + x2) / 2), float((y1 + y2) / 2))
                s = side_of_line(center, a, b)

                if s != 0:
                    prev = last_side.get(tid)
                    if (prev is not None and prev * s < 0 and tid not in counted_ids
                            and within_segment(center, a, b) and direction_ok(prev, s, args.direction)):
                        counted_ids.add(tid)
                        log_w.writerow([len(counted_ids), tid, frame_no, round(frame_no / src_fps, 2)])
                    last_side[tid] = s

                color = RED if tid in counted_ids else GREEN
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(frame, f"ID {tid}", (int(x1), max(15, int(y1) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                cv2.circle(frame, (int(center[0]), int(center[1])), 3, color, -1)

        now = time.time()
        inst = 1.0 / max(now - prev_t, 1e-6)
        fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
        prev_t = now
        frame_no += 1

        cv2.line(frame, a, b, YELLOW, 3)
        draw_dashboard(frame, len(counted_ids), live, fps)
        writer.write(frame)

        if not args.no_show:
            cv2.imshow("Bag Counter (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    writer.release()
    log.close()
    cv2.destroyAllWindows()
    print(f"Total bags counted: {len(counted_ids)}")
    print(f"Video: {args.output} | Log: {args.csv}")


if __name__ == "__main__":
    main()
