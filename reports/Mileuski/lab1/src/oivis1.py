import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 30
BATCH_SIZE = 128
LR = 0.001
WEIGHTS = "cnn_cifar100.pt"

MEAN = (0.5071, 0.4865, 0.4409)
STD = (0.2673, 0.2564, 0.2762)


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=100):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(-1, 128 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def get_loaders():
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_set = datasets.CIFAR100("./data", train=True, download=True, transform=train_tf)
    test_set = datasets.CIFAR100("./data", train=False, download=True, transform=test_tf)

    train_loader = DataLoader(train_set, BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, 256, shuffle=False, num_workers=0)
    return train_loader, test_loader, train_set.classes


def evaluate(model, loader, criterion):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            loss_sum += criterion(out, y).item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
    return loss_sum / total, correct / total


def train():
    train_loader, test_loader, _ = get_loaders()
    model = SimpleCNN().to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    hist = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)

        tr_loss, tr_acc = loss_sum / total, correct / total
        te_loss, te_acc = evaluate(model, test_loader, criterion)
        for k, v in zip(hist, (tr_loss, te_loss, tr_acc, te_acc)):
            hist[k].append(v)
        print(f"Эпоха {epoch:02d}/{EPOCHS} | "
              f"train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"test loss {te_loss:.3f} acc {te_acc:.3f}", flush=True)

        if epoch % 5 == 0:
            torch.save(model.state_dict(), WEIGHTS)

    torch.save(model.state_dict(), WEIGHTS)
    print(f"\nИтоговая точность на тестовой выборке: {hist['test_acc'][-1] * 100:.2f}%")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(range(1, EPOCHS + 1), hist["train_loss"], label="train")
    ax[0].plot(range(1, EPOCHS + 1), hist["test_loss"], label="test")
    ax[0].set_title("Ошибка (CrossEntropyLoss)")
    ax[0].set_xlabel("Эпоха")
    ax[0].legend()
    ax[0].grid(True)
    ax[1].plot(range(1, EPOCHS + 1), hist["train_acc"], label="train")
    ax[1].plot(range(1, EPOCHS + 1), hist["test_acc"], label="test")
    ax[1].set_title("Точность (accuracy)")
    ax[1].set_xlabel("Эпоха")
    ax[1].legend()
    ax[1].grid(True)
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    plt.show()


def predict():
    test_set = datasets.CIFAR100("./data", train=False, download=True)
    classes = test_set.classes
    model = SimpleCNN().to(DEVICE)
    model.load_state_dict(torch.load(WEIGHTS, map_location=DEVICE))
    model.eval()

    idx = np.random.randint(len(test_set))
    img, truth = test_set[idx]

    tf = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    x = tf(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    top_p, top_i = probs.topk(5)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].imshow(img, interpolation="bicubic")
    ax[0].axis("off")
    ax[0].set_title(
        f"Результат: {classes[top_i[0]]} ({top_p[0] * 100:.1f}%)\n"
        f"Истина: {classes[truth]}"
    )
    ax[1].barh([classes[i] for i in top_i.flip(0)],
               top_p.flip(0).cpu().numpy() * 100)
    ax[1].set_xlabel("Вероятность, %")
    ax[1].set_title("Топ-5 классов")
    plt.tight_layout()
    plt.savefig("prediction_lr1.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    train()
    predict()