
import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from model import STL10CNN


# Настройки
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Устройство:", DEVICE)


# Названия классов
classes = [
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


# Преобразования обучающих изображений
train_transform = transforms.Compose([
    transforms.RandomCrop(96, padding=8),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4467, 0.4398, 0.4066),
        (0.2603, 0.2566, 0.2713)
    )
])


# Преобразования тестовых изображений
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4467, 0.4398, 0.4066),
        (0.2603, 0.2566, 0.2713)
    )
])


# Загрузка обучающей выборки
train_dataset = datasets.STL10(
    root="./data",
    split="train",
    download=True,
    transform=train_transform
)


# Загрузка тестовой выборки
test_dataset = datasets.STL10(
    root="./data",
    split="test",
    download=True,
    transform=test_transform
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


print("Обучающих изображений:", len(train_dataset))
print("Тестовых изображений:", len(test_dataset))


# Создание модели
model = STL10CNN().to(DEVICE)

# Функция потерь
criterion = nn.CrossEntropyLoss()

# Оптимизатор Adam
optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# Списки для графиков
train_losses = []
test_accuracies = []


# Создание папок
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


# Функция тестирования
def test_model():

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    return accuracy


# Обучение нейросети
for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # Обнуление градиентов
        optimizer.zero_grad()

        # Прямое распространение
        outputs = model(images)

        # Вычисление ошибки
        loss = criterion(outputs, labels)

        # Обратное распространение
        loss.backward()

        # Обновление весов Adam
        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)

    # Проверка точности
    accuracy = test_model()

    train_losses.append(epoch_loss)
    test_accuracies.append(accuracy)

    print(
        f"Эпоха [{epoch + 1}/{EPOCHS}] "
        f"Ошибка: {epoch_loss:.4f} "
        f"Точность: {accuracy:.2f}%"
    )


# Сохранение модели
torch.save(
    model.state_dict(),
    "models/best_model.pth"
)

print("\nОбучение завершено!")
print("Модель сохранена.")


# Построение графика ошибки
plt.figure(figsize=(8, 5))

plt.plot(
    range(1, EPOCHS + 1),
    train_losses,
    marker="o"
)

plt.title("Изменение ошибки обучения")
plt.xlabel("Эпоха")
plt.ylabel("Ошибка")
plt.grid()

plt.savefig("results/loss.png")
plt.show()


# Построение графика точности
plt.figure(figsize=(8, 5))

plt.plot(
    range(1, EPOCHS + 1),
    test_accuracies,
    marker="o"
)

plt.title("Точность классификации")
plt.xlabel("Эпоха")
plt.ylabel("Точность (%)")
plt.grid()

plt.savefig("results/accuracy.png")
plt.show()


print(
    f"\nИтоговая точность: "
    f"{test_accuracies[-1]:.2f}%"
)
    