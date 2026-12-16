"""Video se frames nikalein taake Roboflow par apne bags label kar sakein.

    python extract_frames.py --source videos/warehouse.mp4 --every 15
"""
import argparse
import os

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--every", type=int, default=15, help="har N-wi frame save karein")
    ap.add_argument("--out", default="frames_to_label")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Video nahi khul rahi: {args.source}")
    i = saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % args.every == 0:
            cv2.imwrite(os.path.join(args.out, f"frame_{i:06d}.jpg"), frame)
            saved += 1
        i += 1
    cap.release()
    print(f"{saved} frames save hue: {args.out}/")


if __name__ == "__main__":
    main()
