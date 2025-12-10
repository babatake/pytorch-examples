#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 16 17:05:20 2025

@author: tbaba
"""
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


data_transforms=transforms.Compose([transforms.ToTensor()])

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

train_val_dataset = datasets.FashionMNIST(
    root='./data',
    train=True,
    download=True,
    transform=data_transforms
    )

test_dataset = datasets.FashionMNIST(
    root='./data',
    train=False,
    download=True,
    transform=data_transforms
)

train_size = int(0.8 * len(train_val_dataset))
val_size = len(train_val_dataset) - train_size 

train_dataset, val_dataset = random_split(
    train_val_dataset,
    [train_size,val_size]
    )
print(f"訓練データ: {len(train_dataset)}枚")
print(f"検証データ: {len(val_dataset)}枚")
print(f"テストデータ: {len(test_dataset)}枚")

BATCH_SIZE = 64

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)


# 学習デバイスの設定（GPU があれば GPU、なければ CPU）
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print('使用デバイス',device)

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

# 多層パーセプトロン（MLP） モデル定義
INPUT_SIZE  = c * h * w       # 入力サイズを計算（チャンネル数 × 高さ × 幅）
HIDDEN_SIZE1 = 512            # 第1層の隠れ層のニューロン（ユニット）数
HIDDEN_SIZE2 = 256            # 第2層の隠れ層のユニット数
OUTPUT_SIZE  = 10             # 出力サイズ（クラス数）

model = nn.Sequential(         # 層を順番に並べて定義
    nn.Flatten(),              # 入力元の画像データを1次元に平坦化
    # 全結合層（入力サイズ → 隠れ層1のユニット数）
    nn.Linear(INPUT_SIZE, HIDDEN_SIZE1),
    nn.ReLU(),                 # 活性化関数ReLU
    
    # 全結合層（隠れ層1のユニット数 → 隠れ層2のユニット数）
    nn.Linear(HIDDEN_SIZE1, HIDDEN_SIZE2),
    nn.ReLU(),                 # 再び活性化関数ReLU
    
    # 全結合層（隠れ層2のユニット数 → 出力サイズ）
    nn.Linear(HIDDEN_SIZE2, OUTPUT_SIZE)
)

# モデルをデバイスに転送
model = model.to(device)

# ネットワーク構成を表示
model

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)



EPOCHS = 10  # エポック数を設定
train_loss_list = []  # 訓練損失を格納するリスト
val_loss_list = []    # 検証損失を格納するリスト
train_acc_list = []   # 訓練精度を格納するリスト
val_acc_list = []     # 検証精度を格納するリスト

for epoch in range(EPOCHS):  # 各エポックのループ
    # ============================================================
    #                    訓練フェーズ開始
    # ============================================================
    model.train()  # モデルを訓練モードに
    train_loss = 0.0   # エポックの損失初期化
    train_correct = 0  # 正解数の初期化
    train_total = 0    # データ数の初期化

    for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Train]', leave=False):
        # バッチのデータ（画像とラベル）を取得
        images, labels = images.to(device), labels.to(device)  # デバイスに転送
        optimizer.zero_grad()  # 勾配情報初期化

        outputs = model(images)  # 推論結果を計算
        loss = criterion(outputs, labels)  # 損失計算（クロスエントロピー損失）

        loss.backward()  # 逆伝播で勾配を計算
        optimizer.step()  # オプティマイザでパラメータ更新

        train_loss += loss.item() * images.size(0)  # バッチ損失を積算
        train_total += labels.size(0)               # バッチサイズを加算
        train_correct += (outputs.argmax(dim=1) == labels).sum().item()  # 正解数を更新

    train_loss /= train_total   # 平均損失を計算
    train_accuracy = 100.0 * train_correct / train_total  # 訓練精度を計算


    train_loss_list.append(train_loss)      # 訓練損失をリストに追加
    train_acc_list.append(train_accuracy)   # 訓練精度をリストに追加
    
    # ============================================================
    #                           検証フェーズ
    # ============================================================
    model.eval()  # モデルを評価モードに
    val_loss = 0.0    # 損失を保持する変数
    val_correct = 0   # 正解数の変数
    val_total = 0     # データ数の変数

    with torch.no_grad():  # 勾配計算を停止
        for images, labels in tqdm(val_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Val]', leave=False):
            images, labels = images.to(device), labels.to(device)  # デバイスに転送
            outputs = model(images)                                # 推論を実行
            loss = criterion(outputs, labels)                      # 損失を計算

            val_loss += loss.item() * images.size(0)               # バッチの損失を積算
            predicted = outputs.argmax(dim=1)                      # 最も確率の高いラベルを予測
            val_total += labels.size(0)                            # データ数を更新
            val_correct += (predicted == labels).sum().item()      # 正解数を積算

    val_loss /= val_total                  # 平均損失を計算
    val_accuracy = 100.0 * val_correct / val_total  # 検証精度を計算
    val_loss_list.append(val_loss)         # 検証損失をリストに追加
    val_acc_list.append(val_accuracy)      # 検証精度をリストに追加

    print(f'Epoch {epoch+1}/{EPOCHS}, '
          f'Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.2f}%, '
          f'Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.2f}%')


epochs = range(1, len(train_loss_list) + 1)  # エポック数のリストを作成

# 損失のグラフを描画
plt.figure(figsize=(10, 5))  # グラフのサイズを指定
sns.lineplot(x=epochs, y=train_loss_list, label='Training Loss')     # 訓練損失の線グラフを描画
sns.lineplot(x=epochs, y=val_loss_list,   label='Validation Loss')   # 検証損失の線グラフを描画

plt.title('Loss Over Epochs')  # グラフのタイトルを設定
plt.xlabel('Epoch')            # 横軸のラベルを設定
plt.ylabel('Loss')             # 縦軸のラベルを設定
plt.legend()                   # 凡例を表示
plt.grid(True)                 # グリッドを表示
plt.show()                     # グラフを表示


# 精度のグラフを描画
plt.figure(figsize=(10, 5))  # グラフのサイズを指定
sns.lineplot(x=epochs, y=train_acc_list, label='Training Accuracy')     # 訓練精度の線グラフを描画
sns.lineplot(x=epochs, y=val_acc_list,   label='Validation Accuracy')   # 検証精度の線グラフを描画

plt.title('Accuracy Over Epochs')  # グラフのタイトルを設定
plt.xlabel('Epoch')                # 横軸のラベルを設定
plt.ylabel('Accuracy (%)')         # 縦軸のラベルを設定
plt.legend()                       # 凡例を表示
plt.grid(True)                     # グリッドを表示
plt.show()                         # グラフを表示


model.eval()  # モデルを評価モードに設定
correct = 0   # 正解数
total = 0     # テストデータの総数

with torch.no_grad():  # 勾配計算を無効化
    for images, labels in test_loader:   # テストデータを取得
        images, labels = images.to(device), labels.to(device)  # データをデバイスに転送
        outputs = model(images)          # 推論を実行してスコア（出力）を計算
        predicted = outputs.argmax(dim=1)  # 確率が最大のラベルを取得（モデルによる予測）


        total += labels.size(0)  # labels.size(0) はミニバッチサイズ。毎回加算することでテストデータの総数を計算
        correct += (predicted == labels).sum().item()  # 予測と正解ラベルが一致した場合に正解数をカウント

print(f'Accuracy: {correct / total * 100:.2f}%')  # 正解率を%で表示



