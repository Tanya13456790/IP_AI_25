
import os
import torch
from ultralytics import YOLO


# ==========================================
# 1. ПУТИ К ФАЙЛАМ
# ==========================================

MODEL_PATH = (
    r"C:\Users\f7stu\source\repos\Lab3_STL10"
    r"\Lab3_STL10\runs\detect\results\yolo12s_cats"
    r"\weights\best.pt"
)

DATASET_PATH = (
    r"C:\Users\f7stu\source\repos\Lab3_STL10"
    r"\cats_dataset\data.yaml"
)


# ==========================================
# 2. ПРОВЕРКА НАЛИЧИЯ ФАЙЛОВ
# ==========================================

print("=" * 50)
print("ПРОВЕРКА ФАЙЛОВ")
print("=" * 50)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Не найдена обученная модель:\n{MODEL_PATH}"
    )

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Не найден файл датасета:\n{DATASET_PATH}"
    )

print("Обученная модель найдена!")
print("Файл датасета найден!")


# ==========================================
# 3. ВЫБОР УСТРОЙСТВА
# ==========================================

if torch.cuda.is_available():
    device = 0

    print("\nCUDA доступна!")
    print("Видеокарта:", torch.cuda.get_device_name(0))
else:
    device = "cpu"
    print("\nCUDA недоступна. Используется CPU.")


# ==========================================
# 4. ЗАГРУЗКА ОБУЧЕННОЙ YOLO12s
# ==========================================

print("\n" + "=" * 50)
print("ЗАГРУЗКА ОБУЧЕННОЙ YOLO12s")
print("=" * 50)

model = YOLO(MODEL_PATH)

print("Модель успешно загружена!")
print("Используемые веса:", MODEL_PATH)


# ==========================================
# 5. ТЕСТИРОВАНИЕ МОДЕЛИ
# ==========================================

print("\n" + "=" * 50)
print("ТЕСТИРОВАНИЕ НА TEST DATASET")
print("=" * 50)

metrics = model.val(
    data=DATASET_PATH,
    split="test",
    imgsz=640,
    batch=4,
    device=device,
    workers=0,
    plots=True,
    verbose=True,
    project="results",
    name="test_evaluation",
    exist_ok=True
)


# ==========================================
# 6. ПОЛУЧЕНИЕ МЕТРИК
# ==========================================

map50 = metrics.box.map50
map50_95 = metrics.box.map
precision = metrics.box.mp
recall = metrics.box.mr


# ==========================================
# 7. ВЫВОД РЕЗУЛЬТАТОВ
# ==========================================

print("\n")
print("=" * 50)
print("РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ YOLO12s")
print("=" * 50)

print(f"mAP50:       {map50:.4f} ({map50 * 100:.2f}%)")
print(f"mAP50-95:    {map50_95:.4f} ({map50_95 * 100:.2f}%)")
print(f"Precision:   {precision:.4f} ({precision * 100:.2f}%)")
print(f"Recall:      {recall:.4f} ({recall * 100:.2f}%)")

print("=" * 50)


# ==========================================
# 8. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ В ФАЙЛ
# ==========================================

with open("test_results.txt", "w", encoding="utf-8") as file:
    file.write("РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ YOLO12s\n")
    file.write("=" * 40 + "\n")
    file.write(f"mAP50: {map50:.4f} ({map50 * 100:.2f}%)\n")
    file.write(f"mAP50-95: {map50_95:.4f} ({map50_95 * 100:.2f}%)\n")
    file.write(f"Precision: {precision:.4f} ({precision * 100:.2f}%)\n")
    file.write(f"Recall: {recall:.4f} ({recall * 100:.2f}%)\n")

print("\nРезультаты сохранены в test_results.txt")
print("Тестирование успешно завершено!")
