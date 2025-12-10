import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import random
import numpy as np
from torchvision.datasets import ImageFolder

from torchvision import models  # 学習済みモデルを利用するためのモジュール

from IPython.display import display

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

IMAGE_DIR = "/home/tbaba/ドキュメント/Pytorch_examples/Chap5th/Cable1_Dataset"  # 先ほど説明、複数の画像データフォルダのディレクトリを指定
full_dataset = ImageFolder(root=IMAGE_DIR)

# 再現性のためのシード設定
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

# データの70%を訓練、残り30%を検証用に分割
train_size = int(0.7 * len(full_dataset))  # 訓練データのサイズを計算
val_size = len(full_dataset) - train_size  # 検証データのサイズ計算

train_subset, val_subset = random_split(
    full_dataset, [train_size, val_size]
)

# データセットに初期化と変換を適用するためのシンプルクラスを定義
class CustomDataset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset      # サブセットオブジェクト
        self.transform = transform  # 画像変換を適用

    def __getitem__(self, index):
        image, label = self.subset[index]   # 画像とラベルを取得
        if self.transform:
            image = self.transform(image)   # 変換を適用
        return image, label

    def __len__(self):
        return len(self.subset)     # データセットのサイズを返す


train_dataset = CustomDataset(train_subset, transform=data_transforms['train'])
# 検証データセットを作成
val_dataset = CustomDataset(val_subset, transform=data_transforms['val'])

print(f"===> Dataset loaded: {IMAGE_DIR}")                 # データセットの読み込み完了を表示
print(f"    Total samples: {len(full_dataset)}")          # データセットの全サンプル数を表示
print(f"    Train samples: {len(train_dataset)}")         # 訓練データのサンプル数を表示
print(f"    Val samples: {len(val_dataset)}")             # 検証データのサンプル数を表示


BATCH_SIZE = 8  # ミニバッチサイズ

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)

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


# ViT のロード
vit_weights = models.ViT_B_16_Weights.IMAGENET1K_V1
model = models.vit_b_16(weights=vit_weights)

# 全パラメータを固定（特徴抽出のみ）
for param in model.parameters():
    param.requires_grad = False

# ViT の分類層だけ、出力を変更
num_features = model.heads[0].in_features
OUTPUT_SIZE = 2  # クラス数
model.heads[0] = nn.Linear(num_features, OUTPUT_SIZE)

# 分類層のみのパラメータを更新対象に
for param in model.heads[0].parameters():
    param.requires_grad = True

# モデルをデバイスへ
model = model.to(device)

criterion = nn.CrossEntropyLoss()

# weight_decay：L2正則化の係数
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)

# step_size：何エポックごとに学習率を下げるか
# gamma：学習率を何倍にするか（ここでは 0.1 倍）
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

EPOCHS = 20  # エポック数を設定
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
