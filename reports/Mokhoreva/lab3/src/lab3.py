import glob
import zipfile

import cv2
import supervision as sv
from google.colab import drive
from ultralytics import YOLO

DATASET_ZIP = "/content/drive/MyDrive/vehicles.v2-release.yolov12.zip"
IMAGES_ZIP = "/content/drive/MyDrive/images.zip"
DATASET_DIR = "/content/dataset"
IMAGES_DIR = "/content/images"


def main():
    drive.mount("/content/drive")

    with zipfile.ZipFile(DATASET_ZIP) as z:
        z.extractall(DATASET_DIR)
    with zipfile.ZipFile(IMAGES_ZIP) as z:
        z.extractall(IMAGES_DIR)

    data_yaml = f"{DATASET_DIR}/data.yaml"

    model = YOLO("yolo12s.pt")
    model.train(
        data=data_yaml,
        epochs=30,
        imgsz=640,
        batch=8,
        name="vehicles_yolo12s",
        patience=10,
        workers=2,
        seed=42,
    )

    model = YOLO("runs/detect/vehicles_yolo12s/weights/best.pt")
    metrics = model.val(data=data_yaml, split="test")
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)

    paths = []
    for ext in ("jpg", "jpeg", "png"):
        paths += glob.glob(f"{IMAGES_DIR}/**/*.{ext}", recursive=True)

    if not paths:
        print("Ошибка: не найдены картинки в images.zip.")
        return

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    for path in sorted(paths):
        image = cv2.imread(path)
        if image is None:
            print(f"Ошибка: не удалось открыть '{path}'.")
            continue

        results = model(image)[0]
        detections = sv.Detections.from_ultralytics(results)

        annotated = image.copy()
        annotated = box_annotator.annotate(scene=annotated, detections=detections)
        annotated = label_annotator.annotate(scene=annotated, detections=detections)

        sv.plot_image(annotated)


if __name__ == "__main__":
    main()