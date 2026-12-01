from __future__ import annotations

import copy
import random
from pathlib import Path

import torch
from PIL import Image
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


# -------------------------
# 1. 可复现设置与运行配置
# -------------------------
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = Path("data")
CHECKPOINT_PATH = Path("mnist_cnn_best.pt")
BATCH_SIZE = 64
MAX_EPOCHS = 10
PATIENCE = 3


# -------------------------
# 2. 数据预处理与数据集
# -------------------------
transform = transforms.Compose(
    [
        transforms.ToTensor(),                 # [0, 255] → [0, 1]
        transforms.Normalize((0.5,), (0.5,)),  # [0, 1] → [-1, 1]
    ]
)

full_train_dataset = datasets.MNIST(
    root=DATA_DIR,
    train=True,
    download=True,
    transform=transform,
)
test_dataset = datasets.MNIST(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=transform,
)

train_size = int(0.9 * len(full_train_dataset))
val_size = len(full_train_dataset) - train_size
split_generator = torch.Generator().manual_seed(SEED)
train_dataset, val_dataset = random_split(
    full_train_dataset,
    [train_size, val_size],
    generator=split_generator,
)

# Windows 下将 num_workers 设为 0，便于直接运行和调试。
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)
test_loader = DataLoader(
    test_dataset,
    batch_size=256,
    shuffle=False,
    num_workers=0,
)


# -------------------------
# 3. 定义卷积神经网络
# -------------------------
class SimpleCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


model = SimpleCNN().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: optim.Optimizer | None = None,
) -> tuple[float, float]:
    """运行一个训练或评估 epoch，返回平均损失和准确率。"""
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_training:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            predictions = logits.argmax(dim=1)
            total_correct += (predictions == labels).sum().item()
            total_samples += labels.size(0)

    return total_loss / total_samples, total_correct / total_samples


def train_model() -> dict[str, float | int]:
    """按验证损失早停，并保存验证集上最好的模型权重。"""
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, DEVICE, optimizer
        )
        val_loss, val_accuracy = run_epoch(model, val_loader, criterion, DEVICE)

        print(
            f"Epoch {epoch:02d} | "
            f"train loss {train_loss:.4f}, accuracy {train_accuracy:.4f} | "
            f"val loss {val_loss:.4f}, accuracy {val_accuracy:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "model_state": best_state,
                    "epoch": best_epoch,
                    "val_loss": best_val_loss,
                },
                CHECKPOINT_PATH,
            )
            print(f"  已保存最佳权重：{CHECKPOINT_PATH}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print("  验证损失连续未改善，提前停止训练。")
                break

    # 即使训练循环被外部修改，内存中的最佳权重也会恢复到模型。
    model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "best_val_loss": best_val_loss}


def evaluate_test_set() -> tuple[float, float]:
    """加载同一 checkpoint，并在测试集上进行最终评估。"""
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    return run_epoch(model, test_loader, criterion, DEVICE)


def predict_image(image_path: str | Path) -> tuple[int, torch.Tensor]:
    """使用训练好的 checkpoint 预测一张 28×28 灰度图片。"""
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    image = Image.open(image_path).convert("L")
    image = image.resize((28, 28))
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0].cpu()
    return int(probabilities.argmax()), probabilities


if __name__ == "__main__":
    # print(f"Using device: {DEVICE}")
    # summary = train_model()
    # test_loss, test_accuracy = evaluate_test_set()
    # print(
    #     f"Best epoch: {summary['best_epoch']}, "
    #     f"best validation loss: {summary['best_val_loss']:.4f}"
    # )
    # print(f"Test loss: {test_loss:.4f}, test accuracy: {test_accuracy:.4f}")

    # 准备好 28×28 的灰度图片后，取消下面两行的注释即可推理。
    predicted, probabilities = predict_image("images/hand03.png")
    print(f"预测类别: {predicted}, 概率: {probabilities}")