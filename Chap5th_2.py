#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import random
import numpy as np

from IPython.display import display
from sklearn.metrics import confusion_matrix, classification_report

# ============================================================
# 1. データ変換 (Data Augmentation)
# ============================================================
data_transforms = {
    'train': transforms.Compose([
        transforms.RandomHorizontalFlip(),   # 50%の確率で左右反転
        transforms.RandomRotation(10),       # -10〜+10度ランダム回転
        transforms.ToTensor(),               # Tensor に変換（0〜1 正規化）
    ]),
    'val': transforms.Compose([
        transforms.ToTensor(),               # 検証は素直に Tensor 化だけ
    ]),
}

# ============================================================
# 2. データセット読み込み（FashionMNIST）
# ============================================================
# 再現性確保のためのシード
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

train_val_dataset = datasets.FashionMNIST(
    root='./data',
    train=True,         # 訓練用データ
    download=True,
    transform=None      # 変換はあとで CustomDataset 側で行う
)

# 7:3 に分割（訓練 70%, 検証 30%）
train_size = int(0.7 * len(train_val_dataset))
val_size   = len(train_val_dataset) - train_size

train_subset, val_subset = random_split(
    train_val_dataset,
    [train_size, val_size]
)

# ============================================================
# 3. CustomDataset（サブセット + 個別 transform）
# ============================================================
class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        image, label = self.subset[index]      # PIL Image, int
        if self.transform:
            image = self.transform(image)      # Tensor へ変換
        return image, label

    def __len__(self):
        return len(self.subset)

train_dataset = CustomDataset(train_subset, transform=data_transforms['train'])
val_dataset   = CustomDataset(val_subset,   transform=data_transforms['val'])

print(f"Total samples: {len(train_val_dataset)}")
print(f"Train samples: {len(train_dataset)}")
print(f"Val samples:   {len(val_dataset)}")
print(f"Classes:       {train_val_dataset.classes}")

# ============================================================
# 4. DataLoader
# ============================================================
BATCH_SIZE = 64

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)

# ============================================================
# 5. デバイス設定
# ============================================================
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print('使用デバイス:', device)

# 1バッチ取り出して形状確認 & 可視化
imgs, _ = next(iter(train_loader))
c, h, w = imgs[0].shape
print("ミニバッチサイズ:", len(imgs))
print("チャンネル数:", c)
print("画像の高さ:", h)
print("画像の幅:", w)
print(imgs.shape)

img = torchvision.utils.make_grid(imgs)
img = transforms.functional.to_pil_image(img)
display(img)

# ============================================================
# 6. MLP モデル定義
# ============================================================
INPUT_SIZE   = c * h * w                       # 28*28 = 784
HIDDEN_SIZE1 = 128
HIDDEN_SIZE2 = 64
OUTPUT_SIZE  = len(train_val_dataset.classes)  # 10 クラス

model = nn.Sequential(
    nn.Flatten(),                             # (N,1,28,28) -> (N,784)
    nn.Linear(INPUT_SIZE, HIDDEN_SIZE1),
    nn.BatchNorm1d(HIDDEN_SIZE1),
    nn.ReLU(),
    nn.Dropout(0.4),

    nn.Linear(HIDDEN_SIZE1, HIDDEN_SIZE2),
    nn.BatchNorm1d(HIDDEN_SIZE2),
    nn.ReLU(),

    nn.Linear(HIDDEN_SIZE2, OUTPUT_SIZE),     # (N,10)
)

model = model.to(device)
print(model)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

# ============================================================
# 7. 学習ループ
# ============================================================
EPOCHS = 10
train_loss_list = []
val_loss_list   = []
train_acc_list  = []
val_acc_list    = []

for epoch in range(EPOCHS):
    # ---------- Train ----------
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in tqdm(train_loader,
                               desc=f'Epoch {epoch+1}/{EPOCHS} [Train]',
                               leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss   += loss.item() * images.size(0)
        train_total  += labels.size(0)
        train_correct += (outputs.argmax(dim=1) == labels).sum().item()

    train_loss /= train_total
    train_acc   = 100.0 * train_correct / train_total
    train_loss_list.append(train_loss)
    train_acc_list.append(train_acc)

    # ---------- Validation ----------
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in tqdm(val_loader,
                                   desc=f'Epoch {epoch+1}/{EPOCHS} [Val]',
                                   leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss   += loss.item() * images.size(0)
            preds       = outputs.argmax(dim=1)
            val_total  += labels.size(0)
            val_correct += (preds == labels).sum().item()

    val_loss /= val_total
    val_acc   = 100.0 * val_correct / val_total
    val_loss_list.append(val_loss)
    val_acc_list.append(val_acc)

    print(f'Epoch {epoch+1}/{EPOCHS}, '
          f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
          f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')

# ============================================================
# 8. 学習曲線のプロット
# ============================================================
epochs = range(1, len(train_loss_list) + 1)

plt.figure(figsize=(10, 5))
sns.lineplot(x=epochs, y=train_loss_list, label='Training Loss')
sns.lineplot(x=epochs, y=val_loss_list,   label='Validation Loss')
plt.title('Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 5))
sns.lineplot(x=epochs, y=train_acc_list, label='Training Accuracy')
sns.lineplot(x=epochs, y=val_acc_list,   label='Validation Accuracy')
plt.title('Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.grid(True)
plt.show()

# ============================================================
# 9. 混同行列 & Classification Report
# ============================================================
model.eval()
all_preds  = []
all_labels = []

with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

class_names = train_val_dataset.classes  # ["T-shirt/top", "Trouser", ...] など

print("\n=== Classification Report ===")
print(classification_report(all_labels, all_preds, target_names=class_names))

cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()
