#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

import numpy as np
from sklearn.model_selection import StratifiedKFold   # K-Foldクロスバリデーション
from copy import deepcopy                             # K-Fold用モデルのコピー
from tqdm import tqdm

# ============================================================
# 画像前処理
# ============================================================
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
}

# ============================================================
# データセット読み込み
# ============================================================
IMAGE_DIR = "/home/tbaba/ドキュメント/Pytorch_examples/Chap5th/Cable1_Dataset"
full_dataset = ImageFolder(root=IMAGE_DIR)
print("Dataset loaded from:", IMAGE_DIR)
print("Total samples:", len(full_dataset))
print("Classes:", full_dataset.classes)

# ============================================================
# K-Fold 用 Dataset クラス
# ============================================================
class CustomDataset(Dataset):
    """ImageFolder + 指定された index だけを使う K-Fold 用 Dataset"""
    def __init__(self, dataset, indices, transform=None):
        self.dataset = dataset
        self.indices = indices      # 使用するサンプルの index 配列
        self.transform = transform

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        image, label = self.dataset[real_idx]
        if self.transform:
            image = self.transform(image)
        return image, label

    def __len__(self):
        return len(self.indices)

# ============================================================
# デバイス設定
# ============================================================
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print('使用デバイス:', device)

# ============================================================
# ViT モデル定義（転移学習）
# ============================================================
NUM_CLASSES = 2

from torchvision import models
vit_weights = models.ViT_B_16_Weights.IMAGENET1K_V1
model_base = models.vit_b_16(weights=vit_weights)

# 全パラメータを固定
for param in model_base.parameters():
    param.requires_grad = False

# 最終分類層を 2 クラス用に付け替え
num_features = model_base.heads[0].in_features
model_base.heads[0] = nn.Linear(num_features, NUM_CLASSES)

# 最後の層だけ学習する
for param in model_base.heads[0].parameters():
    param.requires_grad = True

criterion = nn.CrossEntropyLoss()

# ============================================================
# K-Fold 設定
# ============================================================
K = 5                 # K-Fold の分割数
EPOCHS = 10           # 各 Fold のエポック数
BATCH_SIZE = 8        # バッチサイズ
LEARNING_RATE = 1e-3  # 学習率

skfold = StratifiedKFold(n_splits=K, shuffle=True, random_state=42)

# Fold ごとの最終成績を保存するリスト
fold_train_losses = []
fold_val_losses   = []
fold_train_accs   = []
fold_val_accs     = []

# 全データの index と label を用意
indices = np.arange(len(full_dataset))
labels  = np.array([full_dataset[i][1] for i in range(len(full_dataset))])

# ============================================================
# K-Fold ループ
# ============================================================
for fold_idx, (train_idx, val_idx) in enumerate(skfold.split(indices, labels)):
    print("\n==============================")
    print(f"====== FOLD {fold_idx+1} / {K} ======")
    print("==============================")

    # --- Dataset / DataLoader 作成 ---
    train_set = CustomDataset(full_dataset, train_idx,
                              transform=data_transforms['train'])
    val_set   = CustomDataset(full_dataset, val_idx,
                              transform=data_transforms['val'])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE,
                              shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE,
                              shuffle=False)

    # --- Fold ごとにモデルをコピー ---
    model = deepcopy(model_base).to(device)

    # Optimizer（Fold ごとにリセット）
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 履歴
    train_loss_history = []
    val_loss_history   = []
    train_acc_history  = []
    val_acc_history    = []

    # ------------------------------
    # エポックループ
    # ------------------------------
    for epoch in range(EPOCHS):

        # ===== 訓練フェーズ =====
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels_batch in tqdm(
                train_loader,
                desc=f'Epoch {epoch+1}/{EPOCHS} [Train Fold {fold_idx + 1}]'):
            images, labels_batch = images.to(device), labels_batch.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            predicted = outputs.argmax(dim=1)
            total += labels_batch.size(0)
            correct += (predicted == labels_batch).sum().item()

        train_epoch_loss = running_loss / total
        train_epoch_acc  = 100.0 * correct / total
        train_loss_history.append(train_epoch_loss)
        train_acc_history.append(train_epoch_acc)

        # ===== 検証フェーズ =====
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels_batch in tqdm(
                    val_loader,
                    desc=f'Epoch {epoch+1}/{EPOCHS} [Val   Fold {fold_idx + 1}]',
                    leave=False):

                images, labels_batch = images.to(device), labels_batch.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels_batch)

                val_running_loss += loss.item() * images.size(0)
                predicted = outputs.argmax(dim=1)
                val_total += labels_batch.size(0)
                val_correct += (predicted == labels_batch).sum().item()

        val_epoch_loss = val_running_loss / val_total
        val_epoch_acc  = 100.0 * val_correct / val_total
        val_loss_history.append(val_epoch_loss)
        val_acc_history.append(val_epoch_acc)

        print(f"Epoch {epoch+1}/{EPOCHS} | "
              f"Train Loss: {train_epoch_loss:.4f}, Train Acc: {train_epoch_acc:.2f}% | "
              f"Val Loss: {val_epoch_loss:.4f}, Val Acc: {val_epoch_acc:.2f}%")

    # Fold の最後の成績（または best を使いたければ min などに変更）
    fold_train_losses.append(train_loss_history[-1])
    fold_val_losses.append(val_loss_history[-1])
    fold_train_accs.append(train_acc_history[-1])
    fold_val_accs.append(val_acc_history[-1])

# ============================================================
# 全 Fold の平均
# ============================================================
print("\n========== K-Fold 結果 ==========")
print(f"平均 Train Loss: {np.mean(fold_train_losses):.4f}")
print(f"平均 Val   Loss: {np.mean(fold_val_losses):.4f}")
print(f"平均 Train Acc : {np.mean(fold_train_accs):.2f}%")
print(f"平均 Val   Acc : {np.mean(fold_val_accs):.2f}%")
