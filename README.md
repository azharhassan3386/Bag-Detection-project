# Bag Detection + Counting (YOLO11 + ByteTrack)

Video mein bags detect karta hai, har bag ko unique ID deta hai aur line cross karne par sirf ek baar count karta hai.

## Folder
```
bag_detection_project/
  train.py            -> model train karta hai, best.pt banata hai
  count_bags.py       -> video mein counting
  extract_frames.py   -> video se frames (apne bags label karne ke liye)
  setup_windows.bat   -> venv + libraries install
  requirements.txt
  datasets/           -> yahan Roboflow dataset extract karein
  videos/             -> yahan apni video rakhein
```

## Step 0: Setup (sirf pehli baar)
Python 3.11 ya 3.12 behtar hai (3.14 par torch ka masla aa sakta hai).
```powershell
setup_windows.bat
venv\Scripts\activate
```

## Step 1: Dataset
Roboflow Universe par bags ka dataset chunein (cement bag / sack / bag counting), **Download Dataset**,
format **YOLOv11**, zip ko `datasets/bags/` mein extract karein.
Behtar hai ke dataset mein sirf 1 class (`bag`) ho.

Apne bags khud label karne hain to:
```powershell
python extract_frames.py --source videos/warehouse.mp4 --every 15
```
`frames_to_label/` ki images Roboflow par upload karke `bag` ke boxes banayein (200-300 images), phir YOLOv11 export.

## Step 2: Train
```powershell
python train.py
```
(GPU ho to khud use karta hai.) Khatam hone par `best.pt` isi folder mein copy ho jati hai.
Zyada accuracy chahiye: `python train.py --model yolo11s.pt --epochs 100`

## Step 3: Counting
```powershell
python count_bags.py --weights best.pt --source videos/warehouse.mp4
```
Pehli frame par 2 click (line), Enter dabayein. `q` se band.

Headless / Kaggle:
```powershell
python count_bags.py --weights best.pt --source videos/warehouse.mp4 --line 100,400,900,400 --no-show
```

Output: `output_counted.mp4` aur `count_log.csv` (har count ka frame aur waqt).

Useful options:
| Option | Kaam |
|---|---|
| `--classes 0` | sirf class 0 (bag) count ho (dataset mein extra classes hon to zaroori) |
| `--direction forward` | sirf ek taraf jane wale bags (line point1->point2; left-to-right line par forward = neeche se upar). `backward` = ulta |
| `--conf 0.25` | bags miss ho rahe hon to kam karein |
| `--imgsz 960` | chhote bags / door ka camera |
| `--device 0` | GPU |

## Step 4: Accuracy check (report ke liye)
Video ke bags haath se ginein. Phir:
```
error % = |model count - asal count| / asal count x 100
```
mAP ke saath ye number zaroor likhein.

## Tips
- Line wahan rakhein jahan bags saaf nazar aate hon aur ek doosre ke peeche kam chhupte hon.
- Camera ka angle aur light training images jaisi ho to accuracy behtar hoti hai.
- Agar ek bag do baar count ho to `--conf` thora barhayein; agar miss ho to kam karein.
