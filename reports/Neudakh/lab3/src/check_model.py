
from ultralytics import YOLO

print("Загрузка YOLO12s...")

model = YOLO("yolo12s.pt")

print("YOLO12s успешно загружена!")
print("Модель:", model.ckpt_path)
