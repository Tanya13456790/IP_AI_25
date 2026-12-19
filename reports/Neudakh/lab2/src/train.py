
import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

from pretrained_model import SqueezeNetModel


# ==========================================
# НАСТРОЙКИ
# ==========================================

BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Устройство:", DEVICE)

CLASSES = [
    "airplane",
    "bird",
    "car",
    "cat",
    "deer",
    "dog",
    "horse",
    "monkey",
    "ship",
    "truck"
]

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


# ==========================================
# ПРЕОБРАЗОВАНИЕ ИЗОБРАЖЕНИЙ
# ==========================================

train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# ЗАГРУЗКА STL-10
# ==========================================

full_train_dataset = datasets.STL10(
    root="./data",
    split="train",
    download=False,
    transform=train_transform
)

test_dataset = datasets.STL10(
    root="./data",
    split="test",
    download=False,
    transform=test_transform
)

# Разделение на обучение и валидацию

train_size = int(0.8 * len(full_train_dataset))
val_size = len(full_train_dataset) - train_size

train_dataset, val_dataset = random_split(
    full_train_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

# Для валидации используем отдельные преобразования

val_dataset.dataset = datasets.STL10(
    root="./data",
    split="train",
    download=False,
    transform=test_transform
)


# ==========================================
# ЗАГРУЗКА ДАННЫХ
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# СОЗДАНИЕ МОДЕЛИ
# ==========================================

model = SqueezeNetModel().to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# ФУНКЦИЯ ОЦЕНКИ
# ==========================================

def evaluate(model, loader):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = total_loss / total
    accuracy = 100 * correct / total

    return avg_loss, accuracy


# ==========================================
# ПОДГОТОВКА ПАПОК
# ==========================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


# ==========================================
# ОБУЧЕНИЕ МОДЕЛИ
# ==========================================

train_losses = []
val_losses = []
val_accuracies = []

best_accuracy = 0

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

    train_loss = running_loss / len(train_dataset)

    val_loss, val_accuracy = evaluate(model, val_loader)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    val_accuracies.append(val_accuracy)

    print(
        f"Эпоха [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )

    # Сохранение лучшей модели

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            "models/squeezenet11.pth"
        )


# ==========================================
# ИТОГОВАЯ ОЦЕНКА НА ТЕСТОВОЙ ВЫБОРКЕ
# ==========================================

model.load_state_dict(
    torch.load(
        "models/squeezenet11.pth",
        map_location=DEVICE
    )
)

test_loss, test_accuracy = evaluate(model, test_loader)

print("\nОбучение завершено!")

print(f"Лучшая точность на валидации: {best_accuracy:.2f}%")
print(f"Точность на тестовой выборке: {test_accuracy:.2f}%")
print(f"Ошибка на тестовой выборке: {test_loss:.4f}")


# ==========================================
# ФУНКЦИЯ ОБРАТНОЙ НОРМАЛИЗАЦИИ
# ==========================================

def show_image(image):

    image = image.numpy().transpose((1, 2, 0))

    image = STD * image + MEAN

    image = np.clip(image, 0, 1)

    return image


# ==========================================
# ВЫВОД ПРИМЕРОВ КЛАССИФИКАЦИИ
# ==========================================

model.eval()

images, labels = next(iter(test_loader))

images_device = images.to(DEVICE)
labels_device = labels.to(DEVICE)

with torch.no_grad():

    outputs = model(images_device)

    _, predictions = torch.max(outputs, 1)


plt.figure(figsize=(15, 10))

for i in range(12):

    plt.subplot(3, 4, i + 1)

    image = show_image(images[i])

    plt.imshow(image)

    true_label = CLASSES[labels[i].item()]

    predicted_label = CLASSES[predictions[i].item()]

    color = "green" if true_label == predicted_label else "red"

    plt.title(
        f"Истина: {true_label}\nПрогноз: {predicted_label}",
        color=color,
        fontsize=10
    )

    plt.axis("off")

plt.suptitle(
    "Результаты классификации SqueezeNet 1.1",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "results/classification_examples.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# ВЫВОД НЕПРАВИЛЬНО КЛАССИФИЦИРОВАННЫХ ФОТОГРАФИЙ
# ==========================================

wrong_indices = []

for i in range(len(labels)):

    if predictions[i].item() != labels[i].item():

        wrong_indices.append(i)


if len(wrong_indices) > 0:

    count = min(12, len(wrong_indices))

    plt.figure(figsize=(15, 10))

    for j in range(count):

        i = wrong_indices[j]

        plt.subplot(3, 4, j + 1)

        image = show_image(images[i])

        plt.imshow(image)

        plt.title(
            f"Истина: {CLASSES[labels[i].item()]}\n"
            f"Прогноз: {CLASSES[predictions[i].item()]}",
            color="red",
            fontsize=10
        )

        plt.axis("off")

    plt.suptitle(
        "Ошибки классификации SqueezeNet 1.1",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        "results/misclassified_examples.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

else:

    print("Ошибок классификации в выбранной партии нет.")


# ==========================================
# ГРАФИК ИЗМЕНЕНИЯ ФУНКЦИИ ПОТЕРЬ
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, EPOCHS + 1),
    train_losses,
    label="Обучающая выборка"
)

plt.plot(
    range(1, EPOCHS + 1),
    val_losses,
    label="Валидационная выборка"
)

plt.xlabel("Эпоха")
plt.ylabel("Ошибка")

plt.title("Изменение функции потерь")

plt.legend()
plt.grid()

plt.savefig(
    "results/loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# ГРАФИК ТОЧНОСТИ
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, EPOCHS + 1),
    val_accuracies,
    label="Точность на валидации"
)

plt.xlabel("Эпоха")
plt.ylabel("Точность (%)")

plt.title("Точность SqueezeNet 1.1")

plt.legend()
plt.grid()

plt.savefig(
    "results/accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


print("\nВсе результаты сохранены в папке results!")
print("Модель сохранена в папке models!")
