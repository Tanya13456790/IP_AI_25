import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs" / "train" / "weights" / "best.pt"
VIDEO = ROOT / "traffic.mp4"


def track(source, tracker_cfg, conf=0.25, tag="track"):
    model = YOLO(str(WEIGHTS if WEIGHTS.exists() else "yolo12s.pt"))
    tracks = defaultdict(list)
    counts = []
    writer = None
    mid = None
    for i, r in enumerate(
        model.track(
            str(source), persist=True, stream=True, tracker=tracker_cfg,
            device="cpu", conf=conf,
        )
    ):
        n = 0
        if r.boxes is not None and r.boxes.id is not None:
            for tid, box, c in zip(
                r.boxes.id.int().tolist(),
                r.boxes.xyxy.cpu().tolist(),
                r.boxes.cls.int().tolist(),
            ):
                tracks[int(tid)].append((i, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, int(c)))
                n += 1
        counts.append(n)
        frame = r.plot()
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(ROOT / f"tracked_{tag}.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
        writer.write(frame)
        if mid is None and n:
            mid = frame
    if writer:
        writer.release()
    if mid is not None:
        cv2.imwrite(str(ROOT / f"preview_{tag}.png"), mid)
    return tracks, counts


def plots(tracks, counts, tag="track"):
    plt.figure(figsize=(8, 5))
    for pts in tracks.values():
        plt.plot([p[1] for p in pts], [p[2] for p in pts], linewidth=1)
    plt.gca().invert_yaxis()
    plt.xlabel("x, px")
    plt.ylabel("y, px")
    plt.title(f"Траектории ТС ({tag})")
    plt.tight_layout()
    plt.savefig(ROOT / f"trajectories_{tag}.png")
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(counts)
    plt.xlabel("кадр")
    plt.ylabel("число объектов")
    plt.title(f"Количество отслеживаемых объектов ({tag})")
    plt.tight_layout()
    plt.savefig(ROOT / f"counts_{tag}.png")
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.hist([len(v) for v in tracks.values()] or [0], bins=12)
    plt.xlabel("длина трека, кадры")
    plt.ylabel("число треков")
    plt.title(f"Длительность треков ({tag})")
    plt.tight_layout()
    plt.savefig(ROOT / f"track_lengths_{tag}.png")
    plt.close()


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else VIDEO
    results = {}
    for tag, cfg in [("bytetrack", "bytetrack.yaml"), ("botsort", "botsort.yaml")]:
        print(f"\n=== {tag} ===", flush=True)
        tracks, counts = track(src, cfg, conf=0.25, tag=tag)
        plots(tracks, counts, tag)
        metrics = (
            f"tracks={len(tracks)}\n"
            f"frames={len(counts)}\n"
            f"max_objects={max(counts) if counts else 0}\n"
            f"mean_objects={sum(counts) / len(counts) if counts else 0:.2f}\n"
        )
        (ROOT / f"metrics_{tag}.txt").write_text(metrics)
        results[tag] = metrics
        print(metrics, flush=True)

    (ROOT / "metrics_all.txt").write_text(
        "\n".join(f"[{k}]\n{v}" for k, v in results.items())
    )