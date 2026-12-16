"""videos/ folder ki SAB videos par ek ek karke counting chalata hai.

Har video ka alag output banta hai (results/ folder mein) aur aakhir mein summary table + summary.csv.

Examples:
    python run_all_videos.py                 # har video par line click se banayein
    python run_all_videos.py --auto          # koi window nahi, beech ki horizontal line (tez)
    python run_all_videos.py --auto --quiet  # sirf aakhri result table
    python run_all_videos.py --auto --min-area 4000 --direction forward
    python run_all_videos.py --engine yolo --weights best.pt --auto

Extra options (--min-area, --line, --direction ...) seedha counter script ko pass ho jati hain.
Note: --line sab videos par ek hi line lagayega; alag line chahiye to --auto ke baghair chalayein.
"""
import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="videos")
    ap.add_argument("--out", default="results")
    ap.add_argument("--engine", choices=["opencv", "yolo"], default="opencv",
                    help="opencv = opencv_bag_counter.py, yolo = count_bags.py (best.pt chahiye)")
    ap.add_argument("--auto", action="store_true", help="window ke baghair chalayein (--no-show)")
    ap.add_argument("--quiet", action="store_true", help="sirf aakhri result table dikhayein")
    args, extra = ap.parse_known_args()

    script = "opencv_bag_counter.py" if args.engine == "opencv" else "count_bags.py"
    videos = sorted(p for p in Path(args.folder).iterdir() if p.suffix.lower() in EXTS)
    if not videos:
        sys.exit(f"{args.folder}/ mein koi video nahi mili.")
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    say = (lambda *a, **k: None) if args.quiet else print
    say(f"{len(videos)} videos mili, engine: {args.engine}\n")
    rows = []
    for i, v in enumerate(videos, 1):
        say(f"[{i}/{len(videos)}] {v.name}")
        cmd = [sys.executable, script, "--source", str(v),
               "--output", str(out / f"{v.stem}_counted.mp4"),
               "--csv", str(out / f"{v.stem}_log.csv")]
        if args.auto:
            cmd.append("--no-show")
        cmd += extra
        r = subprocess.run(cmd, capture_output=True, text=True)
        m = re.search(r"Total bags counted:\s*(\d+)", r.stdout)
        if m:
            count = int(m.group(1))
            say(f"    -> {count} bags\n")
        else:
            count = "ERROR"
            msg = (r.stderr or r.stdout).strip().splitlines()
            say("    -> ERROR:", msg[-1] if msg else "unknown", "\n")
        rows.append((v.name, count))

    print("=" * 60)
    print(f"{'Video':<45}{'Count':>10}")
    print("-" * 60)
    for name, c in rows:
        print(f"{name:<45}{str(c):>10}")
    total = sum(c for _, c in rows if isinstance(c, int))
    print("-" * 60)
    print(f"{'TOTAL':<45}{total:>10}")

    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "count"])
        w.writerows(rows)
    print(f"\nSummary: {out / 'summary.csv'} | Videos: {out}/")


if __name__ == "__main__":
    main()