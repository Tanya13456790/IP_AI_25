import csv
import time
from pathlib import Path

import cv2
import yaml
from google.colab import drive
from google.colab.patches import cv2_imshow
from ultralytics import YOLO
from ultralytics.utils import ROOT

WEIGHTS = "/content/drive/MyDrive/lab3/best.pt"          
VIDEOS = {
    "video1_few": "/content/drive/MyDrive/lab4/video1.mp4",   
    "video2_dense": "/content/drive/MyDrive/lab4/video2.mp4", 
}
OUT = Path("/content/lab4")
CFG_DIR = OUT / "trackers"
SNAPSHOT_FRAME = 100   # номер кадра для скриншота

EXPERIMENTS = []
for base in ("bytetrack", "botsort"):
    EXPERIMENTS.append((base, "default", {}, 0.7))
    for v in (5, 60):
        EXPERIMENTS.append((base, f"track_buffer={v}", {"track_buffer": v}, 0.7))
    for v in (0.5, 0.95):
        EXPERIMENTS.append((base, f"match_thresh={v}", {"match_thresh": v}, 0.7))
    for v in (0.15, 0.5):
        EXPERIMENTS.append((base, f"track_high_thresh={v}", {"track_high_thresh": v}, 0.7))
    for v in (0.5, 0.9):
        EXPERIMENTS.append((base, f"iou={v}", {}, v))
EXPERIMENTS.append(("botsort", "gmc_method=none", {"gmc_method": "none"}, 0.7))


def make_cfg(base, tag, changes):
    cfg = yaml.safe_load((ROOT / "cfg/trackers" / f"{base}.yaml").read_text())
    cfg.update(changes)
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    path = CFG_DIR / f"{base}_{tag.replace('=', '_')}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def run(video_name, video_path, base, tag, changes, iou):
    model = YOLO(WEIGHTS)
    cfg = make_cfg(base, tag, changes)
    name = f"{video_name}_{base}_{tag.replace('=', '_')}"
    save_video = tag == "default"   

    ids, frames, snapshot = set(), 0, None
    start = time.perf_counter()
    for r in model.track(
        source=video_path,
        tracker=cfg,
        conf=0.25,
        iou=iou,
        stream=True,
        save=save_video,
        project=str(OUT / "runs"),
        name=name,
        exist_ok=True,
        verbose=False,
    ):
        frames += 1
        if r.boxes.id is not None:
            ids.update(r.boxes.id.int().tolist())
        if frames == SNAPSHOT_FRAME:
            snapshot = r.plot()
    seconds = time.perf_counter() - start

    if snapshot is not None:
        (OUT / "snapshots").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUT / "snapshots" / f"{name}.jpg"), snapshot)

    return {
        "video": video_name,
        "tracker": base,
        "setting": tag,
        "unique_ids": len(ids),
        "frames": frames,
        "fps": round(frames / seconds, 1),
    }


def main():
    drive.mount("/content/drive")
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for video_name, video_path in VIDEOS.items():
        for base, tag, changes, iou in EXPERIMENTS:
            row = run(video_name, video_path, base, tag, changes, iou)
            rows.append(row)
            print(row)

    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'video':14} {'tracker':10} {'setting':24} {'IDs':>5} {'FPS':>6}")
    for r in rows:
        print(f"{r['video']:14} {r['tracker']:10} {r['setting']:24} {r['unique_ids']:>5} {r['fps']:>6}")

    for snap in sorted((OUT / "snapshots").glob("*default.jpg")):
        print(snap.name)
        cv2_imshow(cv2.imread(str(snap)))


if __name__ == "__main__":
    main()