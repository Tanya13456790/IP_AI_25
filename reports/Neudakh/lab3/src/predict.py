
import os
from ultralytics import YOLO


# Путь к обученной модели
MODEL_PATH = (
    r"C:\Users\f7stu\source\repos\Lab3_STL10"
    r"\Lab3_STL10\runs\detect\results\yolo12s_cats"
    r"\weights\best.pt"
)

# Папка с тестовыми изображениями
TEST_IMAGES = (
    r"C:\Users\f7stu\source\repos\Lab3_STL10"
    r"\cats_dataset\test\images"
)

# Папка для сохранения результатов
OUTPUT_DIR = "results/predictions"


def main():

    print("=" * 50)
    print("ВИЗУАЛИЗАЦИЯ РАБОТЫ YOLO12s")
    print("=" * 50)

    if not os.path.exists(MODEL_PATH):
        print("Ошибка: модель не найдена!")
        return

    if not os.path.exists(TEST_IMAGES):
        print("Ошибка: папка с изображениями не найдена!")
        return

    # Загружаем обученную модель
    print("\nЗагрузка YOLO12s...")
    model = YOLO(MODEL_PATH)

    print("Модель успешно загружена!")

    # Получаем список изображений
    images = [
        os.path.join(TEST_IMAGES, file)
        for file in os.listdir(TEST_IMAGES)
        if file.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        )
    ]

    print(f"\nНайдено изображений: {len(images)}")

    if not images:
        print("Изображения не найдены!")
        return

    # Выполняем обнаружение объектов
    print("\nНачинаем обнаружение кошек...")

    model.predict(
        source=TEST_IMAGES,
        conf=0.25,
        imgsz=640,
        device=0,
        save=True,
        project="results",
        name="predictions",
        exist_ok=True,
        verbose=True
    )

    print("\n" + "=" * 50)
    print("ВИЗУАЛИЗАЦИЯ ЗАВЕРШЕНА")
    print("=" * 50)

    print("Обработано изображений:", len(images))
    print("Результаты сохранены в:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
