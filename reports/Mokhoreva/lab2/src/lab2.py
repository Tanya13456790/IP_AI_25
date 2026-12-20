import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import datasets, transforms, models

BATCH_SIZE = 64
EPOCHS = 5
LR = 1e-4
IMG_SIZE = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Устройство: {device}")

MEAN = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)


def to_gpu(data, targets):
    x = torch.from_numpy(data).permute(0, 3, 1, 2).contiguous().to(device)  # uint8, N x 3 x 32 x 32
    y = torch.tensor(targets, device=device)
    return x, y


def prepare(x_uint8, train):
    """uint8 32x32 -> float 128x128, нормализация ImageNet (всё на GPU)."""
    x = x_uint8.float() / 255.0
    if train:  
        flip = torch.rand(x.size(0), device=device) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    x = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    x = (x - MEAN) / STD
    return x.contiguous(memory_format=torch.channels_last)


def batches(x, y, shuffle):
    n = x.size(0)
    idx = torch.randperm(n, device=device) if shuffle else torch.arange(n, device=device)
    for i in range(0, n, BATCH_SIZE):
        b = idx[i:i + BATCH_SIZE]
        yield x[b], y[b]


test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def show_test_examples(model, classes, x_test, y_test, n=6):
    model.eval()
    plt.figure(figsize=(10, 6))
    for i in range(n):
        idx = torch.randint(x_test.size(0), (1,)).item()
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            prediction = model(prepare(x_test[idx:idx + 1], train=False)).argmax(dim=1).item()
        label = y_test[idx].item()

        plt.subplot(2, 3, i + 1)
        plt.imshow(x_test[idx].permute(1, 2, 0).cpu().numpy())
        plt.title(f"Правильно: {classes[label]}\nСеть: {classes[prediction]}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig("test_examples_densenet121.png", dpi=150)
    plt.show()


def predict_images(model, classes, filenames, cols=3):
    rows = (len(filenames) + cols - 1) // cols
    model.eval()
    plt.figure(figsize=(4 * cols, 4 * rows))
    for i, filename in enumerate(filenames):
        if not os.path.exists(filename):
            print(f"Файл не найден: {filename}")
            continue
        image = Image.open(filename).convert("RGB")
        tensor = test_transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(tensor).float(), dim=1)
            conf, pred = torch.max(probs, 1)
        plt.subplot(rows, cols, i + 1)
        plt.imshow(image)
        plt.title(f"{classes[pred.item()]}\n({conf.item() * 100:.1f}%)", fontsize=10)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig("predictions_densenet121.png", dpi=150)
    plt.show()


def main():
    train_data = datasets.CIFAR100("./data", train=True, download=True)
    test_data = datasets.CIFAR100("./data", train=False, download=True)
    classes = train_data.classes
    x_train, y_train = to_gpu(train_data.data, train_data.targets)
    x_test, y_test = to_gpu(test_data.data, test_data.targets)

    model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    model.classifier = nn.Linear(model.classifier.in_features, 100)
    model = model.to(device).to(memory_format=torch.channels_last)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    train_losses, test_losses, accuracies = [], [], []
    best_acc = 0.0
    n_train_batches = (x_train.size(0) + BATCH_SIZE - 1) // BATCH_SIZE
    n_test_batches = (x_test.size(0) + BATCH_SIZE - 1) // BATCH_SIZE

    print("\nОбучение DenseNet121 на CIFAR-100:")
    for epoch in range(EPOCHS):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        for images, labels in batches(x_train, y_train, shuffle=True):
            images = prepare(images, train=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
        train_loss = total_loss / n_train_batches

        model.eval()
        correct, test_loss_sum = 0, 0.0
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            for images, labels in batches(x_test, y_test, shuffle=False):
                output = model(prepare(images, train=False))
                test_loss_sum += criterion(output.float(), labels).item()
                correct += (output.argmax(dim=1) == labels).sum().item()
        test_loss = test_loss_sum / n_test_batches
        accuracy = correct / x_test.size(0) * 100

        train_losses.append(train_loss)
        test_losses.append(test_loss)
        accuracies.append(accuracy)
        print(f"Эпоха {epoch + 1}/{EPOCHS} | Train loss: {train_loss:.4f} | "
              f"Test loss: {test_loss:.4f} | Точность: {accuracy:.2f}% | "
              f"{time.time() - t0:.0f} c")

        if accuracy > best_acc:
            best_acc = accuracy
            torch.save(model.state_dict(), "best_densenet121_cifar100.pth")

    print(f"Итоговая точность: {accuracies[-1]:.2f}%")
    print(f"Лучшая точность: {best_acc:.2f}%")
    print("Модель сохранена: best_densenet121_cifar100.pth")

    plt.plot(range(1, EPOCHS + 1), train_losses, label="Train loss")
    plt.plot(range(1, EPOCHS + 1), test_losses, label="Test loss")
    plt.xlabel("Эпоха"); plt.ylabel("Ошибка")
    plt.title("DenseNet121: изменение ошибки при обучении")
    plt.legend(); plt.grid()
    plt.savefig("loss_densenet121.png", dpi=150)
    plt.show()

    show_test_examples(model, classes, x_test, y_test)

    predict_images(model, classes, [
        r"D:\Универ_учёба_бла_бла\текущий_сем\ОИвИС\lab_2\image1.jpg",
        r"D:\Универ_учёба_бла_бла\текущий_сем\ОИвИС\lab_2\image2.jpg",
        r"D:\Универ_учёба_бла_бла\текущий_сем\ОИвИС\lab_2\image3.jpg",
    ])


if __name__ == "__main__":
    main()