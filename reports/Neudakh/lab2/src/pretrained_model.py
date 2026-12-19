
import torch
import torch.nn as nn
from torchvision import models


class SqueezeNetModel(nn.Module):

    def __init__(self):
        super(SqueezeNetModel, self).__init__()

        # Загружаем предобученную SqueezeNet 1.1
        self.model = models.squeezenet1_1(
            weights=models.SqueezeNet1_1_Weights.DEFAULT
        )

        # Заменяем последний слой под 10 классов STL-10
        self.model.classifier[1] = nn.Conv2d(
            in_channels=512,
            out_channels=10,
            kernel_size=1
        )

        self.model.num_classes = 10

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = SqueezeNetModel().to(DEVICE)

    # Проверяем работу нейросети
    test_input = torch.randn(1, 3, 224, 224).to(DEVICE)

    output = model(test_input)

    print("SqueezeNet 1.1 успешно загружена!")
    print("Устройство:", DEVICE)
    print("Вход:", test_input.shape)
    print("Выход:", output.shape)
    print("Количество классов:", output.shape[1])
