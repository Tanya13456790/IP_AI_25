
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms
from tkinter import Tk, filedialog

from model import STL10CNN


classes = [
    "Самолет",
    "Птица",
    "Автомобиль",
    "Кошка",
    "Олень",
    "Собака",
    "Лошадь",
    "Обезьяна",
    "Корабль",
    "Грузовик"
]


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Загрузка модели
model = STL10CNN().to(DEVICE)

model.load_state_dict(
    torch.load(
        "models/best_model.pth",
        map_location=DEVICE
    )
)

model.eval()


# Преобразование изображения
transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4467, 0.4398, 0.4066),
        (0.2603, 0.2566, 0.2713)
    )
])


# Выбор изображения
root = Tk()
root.withdraw()

file_path = filedialog.askopenfilename(
    title="Выберите изображение",
    filetypes=[
        ("Изображения", "*.jpg *.jpeg *.png *.bmp")
    ]
)

if not file_path:
    print("Изображение не выбрано.")
    exit()


# Открытие изображения
image = Image.open(file_path).convert("RGB")

input_image = transform(image).unsqueeze(0)
input_image = input_image.to(DEVICE)


# Распознавание
with torch.no_grad():

    output = model(input_image)

    probabilities = F.softmax(output, dim=1)

    confidence, predicted = torch.max(
        probabilities, 1
    )


print("\nРезультат распознавания:")
print("Класс:", classes[predicted.item()])
print(
    "Вероятность:",
    f"{confidence.item() * 100:.2f}%"
)


# Вывод вероятностей всех классов
print("\nВероятности по классам:")

for i, probability in enumerate(probabilities[0]):

    print(
        f"{classes[i]}: "
        f"{probability.item() * 100:.2f}%"
    )
