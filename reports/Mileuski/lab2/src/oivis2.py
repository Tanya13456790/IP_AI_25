import random
import ssl
import sys
import certifi
import torch
import torch.nn.functional as F
from torch import nn, optim
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from PIL import Image
import matplotlib.pyplot as plt

ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA = Path(__file__).resolve().parent / "data"

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

aug_train = transforms.Compose([
    transforms.Resize(160),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

aug_test = transforms.Compose([
    transforms.Resize(160),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

small_train = transforms.Compose([
    transforms.Resize(32),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

small_test = transforms.Compose([
    transforms.Resize(32),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])


def get_loaders(tf_train, tf_test, batch, subset_train=None):
    tr = datasets.CIFAR100(DATA, train=True, download=True, transform=tf_train)
    te = datasets.CIFAR100(DATA, train=False, download=True, transform=tf_test)
    if subset_train is not None:
        tr = Subset(tr, list(range(subset_train)))
    return (DataLoader(tr, batch, shuffle=True, num_workers=0),
            DataLoader(te, batch, shuffle=False, num_workers=0))


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Linear(256, 100)
        )

    def forward(self, x):
        return self.body(x)


def train(model, loader, opt, epochs, tag):
    crit = nn.CrossEntropyLoss()
    hist = []
    for ep in range(epochs):
        model.train()
        total = 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(dev), labels.to(dev)
            loss = crit(model(imgs), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        avg = total / len(loader)
        hist.append(avg)
        print(f"[{tag}] эпоха {ep + 1}: loss = {avg:.4f}", flush=True)
    return hist


def accuracy(model, loader):
    model.eval()
    correct = seen = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(dev)
            correct += (model(imgs).argmax(1).cpu() == labels).sum().item()
            seen += labels.numel()
    return 100 * correct / seen


if __name__ == "__main__":
    CLASSES = [
        "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle", "bicycle", "bottle",
        "bowl", "boy", "bridge", "bus", "butterfly", "camel", "can", "castle", "caterpillar", "cattle",
        "chair", "chimpanzee", "clock", "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
        "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster", "house", "kangaroo", "keyboard",
        "lamp", "lawn_mower", "leopard", "lion", "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain",
        "mouse", "mushroom", "orange", "orchid", "otter", "palm_tree", "pear", "pickup_truck", "pine_tree", "plain",
        "plate", "poppy", "porcupine", "possum", "rabbit", "raccoon", "ray", "road", "rocket", "rose",
        "sea", "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider", "squirrel",
        "streetcar", "sunflower", "sweet_pepper", "table", "tank", "telephone", "television", "tiger", "tractor", "train",
        "trout", "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm"
    ]

    cnn = SmallCNN().to(dev)
    tr_c, te_c = get_loaders(small_train, small_test, 64)
    hist_cnn = train(cnn, tr_c, optim.Adam(cnn.parameters(), lr=0.001), 3, "CNN")
    acc_cnn = accuracy(cnn, te_c)
    torch.save(cnn.state_dict(), "cnn_lr2.pt")

    densenet = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    for p in densenet.features.parameters():
        p.requires_grad = False
    densenet.classifier = nn.Linear(densenet.classifier.in_features, 100)
    densenet = densenet.to(dev)

    tr_d, te_d = get_loaders(aug_train, aug_test, 64, subset_train=10000)
    hist_densenet = train(densenet, tr_d,
                          optim.Adam(densenet.classifier.parameters(), lr=0.001),
                          3, "DenseNet121")
    acc_densenet = accuracy(densenet, te_d)
    torch.save(densenet.state_dict(), "densenet_lr2.pt")

    print(f"\nCNN (ЛР2): {acc_cnn:.2f}%    DenseNet121 (ЛР2): {acc_densenet:.2f}%")

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(hist_cnn) + 1), hist_cnn, marker="o", label="CNN")
    plt.plot(range(1, len(hist_densenet) + 1), hist_densenet, marker="s", label="DenseNet121")
    plt.xlabel("Эпоха")
    plt.ylabel("CrossEntropyLoss")
    plt.title("Ошибка на обучении (CIFAR-100, Вариант 9)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("training_curves_lr2.png", dpi=150)
    plt.show()

    raw = datasets.CIFAR100(DATA, train=False, download=True)
    idx = random.randrange(len(raw))
    img, truth = raw[idx]

    cnn.eval()
    densenet.eval()
    with torch.no_grad():
        out_cnn = cnn(small_test(img).unsqueeze(0).to(dev))
        out_dn = densenet(aug_test(img).unsqueeze(0).to(dev))
        prob_cnn = F.softmax(out_cnn, dim=1)[0]
        prob_dn = F.softmax(out_dn, dim=1)[0]
        top_p_cnn, top_i_cnn = prob_cnn.topk(3)
        top_p_dn, top_i_dn = prob_dn.topk(3)

    plt.figure(figsize=(6, 6))
    plt.imshow(img, interpolation="bicubic")
    plt.axis("off")
    plt.title(
        f"Истина: {CLASSES[truth]}\n"
        f"CNN: {CLASSES[top_i_cnn[0].item()]} ({top_p_cnn[0].item() * 100:.1f}%)\n"
        f"DenseNet: {CLASSES[top_i_dn[0].item()]} ({top_p_dn[0].item() * 100:.1f}%)"
    )
    plt.tight_layout()
    plt.savefig("prediction_lr2.png", dpi=200)
    plt.show()

    print("\nТоп-3 CNN:", [(CLASSES[i.item()], round(p.item() * 100, 1)) for p, i in zip(top_p_cnn, top_i_cnn)])
    print("Топ-3 DenseNet:", [(CLASSES[i.item()], round(p.item() * 100, 1)) for p, i in zip(top_p_dn, top_i_dn)])