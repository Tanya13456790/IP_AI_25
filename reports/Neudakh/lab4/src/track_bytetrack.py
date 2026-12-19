
import os
import torch
from ultralytics import YOLO


# ==========================================
# 1. ПУТИ К ФАЙЛАМ
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")
VIDEO_PATH = os.path.join(BASE_DIR, "videos", "cats.mp4")
TRACKER_PATH = os.path.join(BASE_DIR, "trackers", "bytetrack.yaml")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


# ==========================================
# 2. ПРОВЕРКА ФАЙЛОВ
# ==========================================

print("=" * 50)
print("ТРЕКИНГ МНОЖЕСТВЕННЫХ ОБЪЕКТОВ")
print("АЛГОРИТМ: ByteTrack")
print("=" * 50)

for path in [MODEL_PATH, VIDEO_PATH, TRACKER_PATH]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Файл не найден: {path}")

print("Модель найдена!")
print("Видео найдено!")
print("Конфигурация ByteTrack найдена!")


# ==========================================
# 3. ВЫБОР УСТРОЙСТВА
# ==========================================

if torch.cuda.is_available():
    device = 0
    print("\nИспользуется видеокарта:",
          torch.cuda.get_device_name(0))
else:
    device = "cpu"
    print("\nИспользуется процессор CPU")


# ==========================================
# 4. ЗАГРУЗКА МОДЕЛИ
# ==========================================

print("\nЗагрузка YOLO12s...")

model = YOLO(MODEL_PATH)

print("Модель успешно загружена!")


# ==========================================
# 5. ЗАПУСК ТРЕКИНГА
# ==========================================

print("\nЗапуск алгоритма ByteTrack...")
print("Обработка видео...\n")

results = model.track(
    source=VIDEO_PATH,
    tracker=TRACKER_PATH,

    persist=True,

    conf=0.1,
    iou=0.5,
    imgsz=640,

    classes=[0],
    device=device,

    save=True,
    stream=True,
    verbose=False,

    project=RESULTS_DIR,
    name="bytetrack",
    exist_ok=True
)


# ==========================================
# 6. ОБРАБОТКА РЕЗУЛЬТАТОВ
# ==========================================

frame_count = 0
detected_frames = 0
unique_ids = set()
total_detections = 0

for result in results:

    frame_count += 1

    boxes = result.boxes

    if boxes is not None and len(boxes) > 0:

        total_detections += len(boxes)
        detected_frames += 1

        if boxes.id is not None:
            ids = boxes.id.int().cpu().tolist()
            unique_ids.update(ids)

    if frame_count % 100 == 0:
        print("Обработано кадров:", frame_count)


# ==========================================
# 7. ИТОГОВАЯ СТАТИСТИКА
# ==========================================

print("\n" + "=" * 50)
print("РЕЗУЛЬТАТЫ ByteTrack")
print("=" * 50)

print("Всего обработано кадров:", frame_count)
print("Кадров с обнаруженными объектами:", detected_frames)
print("Всего обнаружений:", total_detections)
print("Уникальных ID треков:", len(unique_ids))

print("\nОбнаруженные ID:", sorted(unique_ids))

print("\nВидео сохранено в:")
print(os.path.join(RESULTS_DIR, "bytetrack"))

print("\nТрекинг ByteTrack завершён!")
