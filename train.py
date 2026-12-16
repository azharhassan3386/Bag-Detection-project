"""YOLO11 se bag detector train karein.

Sab se asaan (dataset datasets/ folder mein extract kar diya ho):
    python train.py

Ya dataset ka path dein:
    python train.py --data "C:/path/to/data.yaml"

Ya Roboflow se seedha:
    python train.py --api-key KEY --workspace WS --project PROJ --version 1

Training ke baad best.pt khud project folder mein copy ho jati hai.
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

PLACEHOLDERS = {"YOUR_KEY", "YOUR_WS", "YOUR_PROJECT", "YOUR_API_KEY", "YOUR_WORKSPACE"}


def find_data_yaml():
    for p in sorted(Path("datasets").rglob("data.yaml")):
        if "data_fixed" not in p.name:
            return str(p)
    return None


def download_roboflow(args):
    api_key = args.api_key or os.environ.get("ROBOFLOW_API_KEY")
    missing = [n for n, v in (("--api-key", api_key), ("--workspace", args.workspace),
                              ("--project", args.project)) if not v]
    if missing:
        sys.exit("Missing: " + ", ".join(missing))
    if any(v in PLACEHOLDERS for v in (api_key, args.workspace, args.project)):
        sys.exit("Placeholder text mat dein, asli Roboflow values likhein.")
    from roboflow import Roboflow
    rf = Roboflow(api_key=api_key)
    ds = rf.workspace(args.workspace).project(args.project).version(args.version).download(
        "yolov11", location=str(Path("datasets") / args.project))
    return os.path.join(ds.location, "data.yaml")


def fix_yaml(path):
    """Roboflow ke data.yaml mein relative paths aksar ghalat hote hain; asli paths ke saath nayi file banata hai."""
    path = Path(path).resolve()
    root = path.parent
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))

    def pick(*cands):
        for c in cands:
            if (root / c).exists():
                return c
        return None

    train = pick("train/images", "images/train", "train")
    val = pick("valid/images", "val/images", "images/val", "images/valid", "valid", "val")
    test = pick("test/images", "images/test", "test")
    if not train:
        sys.exit(f"Train images folder nahi mila: {root}\nDataset sahi extract hua hai?")
    if not val:
        print("WARNING: validation folder nahi mila, train hi use ho raha hai.")
        val = train

    cfg["path"] = str(root)
    cfg["train"], cfg["val"] = train, val
    if test:
        cfg["test"] = test
    else:
        cfg.pop("test", None)

    out = root / "data_fixed.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    names = cfg.get("names")
    n = len(names) if names else 0
    print(f"Classes ({n}): {names}")
    if n > 1:
        print("NOTE: 1 se zyada classes hain. Counting mein sirf bag wali class chahiye: "
              "count_bags.py mein --classes <id> use karein.")
    return str(out)


def default_device():
    try:
        import torch
        return 0 if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="data.yaml ka path (na dein to datasets/ mein dhoondega)")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--workspace", default=None)
    ap.add_argument("--project", default=None)
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--model", default="yolo11n.pt", help="yolo11n.pt (tez) / yolo11s.pt (zyada accurate)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None, help="0 = GPU, cpu = CPU (default: khud tay karta hai)")
    args = ap.parse_args()

    if args.data:
        data = args.data
    elif args.api_key or args.workspace or args.project:
        data = download_roboflow(args)
    else:
        data = find_data_yaml()
        if not data:
            sys.exit("data.yaml nahi mili. Dataset ko datasets/ folder mein extract karein "
                     "ya --data path dein.")
    if not os.path.isfile(data):
        sys.exit(f"data.yaml nahi mili: {data}")
    print(f"Dataset: {data}")
    data = fix_yaml(data)

    device = args.device if args.device is not None else default_device()
    if str(device) == "cpu":
        print("GPU nahi mili, CPU par training hogi (slow). Kaggle/Colab GPU behtar hai.")

    model = YOLO(args.model)
    model.train(data=data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=device, patience=20, project="runs", name="bag_detector")

    best = Path(model.trainer.best)
    if best.exists():
        shutil.copy(best, "best.pt")
        print(f"\nTayyar! best.pt copy ho gayi: {Path('best.pt').resolve()}")
    metrics = model.val()
    print("mAP50:", round(float(metrics.box.map50), 3), "| mAP50-95:", round(float(metrics.box.map), 3))


if __name__ == "__main__":
    main()
