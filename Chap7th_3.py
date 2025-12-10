
import torch        # PyTorchのメインパッケージ
import torch.nn as nn      # ニューラルネットワークモジュール
import torch.optim as optim # 最適化関数モジュール
import torchvision          # 画像処理用のモジュール
from torchvision import datasets, transforms  # データセットと変換用モジュール
from torch.utils.data import DataLoader, random_split  # データのロードとデータ分割用モジュール
from torch.utils.data import Dataset  # カスタムデータセット用モジュール
import matplotlib.pyplot as plt  # グラフ描画用モジュール
import seaborn as sns            # 2D統計可視化ライブラリ
from tqdm import tqdm            # プログレスバー表示ライブラリ
import random                    # 乱数生成用ライブラリ（標準ライブラリ）
import numpy as np               # 数値計算用ライブラリ

from IPython.display import display

# 追加 載せている
from torchvision.datasets import ImageFolder  # 画像ディレクトリ用データセット

# ============================================================
# データ変換（Resize + Data Augmentation）
# ============================================================
data_transforms = {
    'train': transforms.Compose([
        # 画像のサイズを 224 × 224 ピクセルにリサイズ
        # ここでは汎用性を考えて 224 × 224 にしているが実際のデータセットに合わせて変更する
        transforms.Resize([224, 224]),
        # 左右反転のデータ拡張（ランダムに反転）
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ]),
    'val': transforms.Compose([
        transforms.Resize([224, 224]),
        transforms.ToTensor(),
    ]),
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


# コードテンプレートに入っている c, h, w の意味を再確認
INPUT_CHANNELS = c   # 入力画像のチャンネル数
IMAGE_HEIGHT   = h   # 入力画像の高さサイズ
IMAGE_WIDTH    = w   # 入力画像の横サイズ

# 畳み込み層の出力チャンネル数
CONV1_OUT_CHANNELS = 16
CONV2_OUT_CHANNELS = 32
CONV3_OUT_CHANNELS = 32

# カーネルサイズ、パディング、プーリングサイズ
KERNEL_SIZE = 3
PADDING     = 1
POOL_SIZE   = 2

POOL_NUM = 3  # プーリング回数

FC1_OUT_FEATURES = 128   # 全結合層1（隠れ層）の出力ユニット数
OUTPUT_SIZE      = 2     # 最終出力クラス数（クラス数の想定）

OUT_HEIGHT = IMAGE_HEIGHT // (POOL_SIZE ** POOL_NUM)  # プーリング後の出力画像の高さ
OUT_WIDTH  = IMAGE_WIDTH  // (POOL_SIZE ** POOL_NUM)  # プーリング後の出力画像の横幅

# Flatten後の入力ベクトル次元（出力特徴マップのチャンネル数 × OUT_HEIGHT × OUT_WIDTH）
FLATTEN_SIZE = CONV3_OUT_CHANNELS * OUT_HEIGHT * OUT_WIDTH

DROPOUT_RATE = 0.5  # ドロップアウト率（例）

# モデル定義
model = nn.Sequential(
    # 畳み込み層1
    nn.Conv2d(INPUT_CHANNELS, CONV1_OUT_CHANNELS,
              kernel_size=KERNEL_SIZE, padding=PADDING),
    nn.BatchNorm2d(CONV1_OUT_CHANNELS),  # バッチ正規化
    nn.ReLU(),
    nn.MaxPool2d(POOL_SIZE),

    # 畳み込み層2
    nn.Conv2d(CONV1_OUT_CHANNELS, CONV2_OUT_CHANNELS,
              kernel_size=KERNEL_SIZE, padding=PADDING),
    nn.BatchNorm2d(CONV2_OUT_CHANNELS),  # バッチ正規化
    nn.ReLU(),
    nn.MaxPool2d(POOL_SIZE),

    # 畳み込み層3
    nn.Conv2d(CONV2_OUT_CHANNELS, CONV3_OUT_CHANNELS,
              kernel_size=KERNEL_SIZE, padding=PADDING),
    nn.BatchNorm2d(CONV3_OUT_CHANNELS),  # バッチ正規化
    nn.ReLU(),
    nn.MaxPool2d(POOL_SIZE),

    nn.Flatten(),

    # 全結合層
    nn.Linear(FLATTEN_SIZE, FC1_OUT_FEATURES),
    nn.ReLU(),
    nn.Dropout(DROPOUT_RATE),  # ドロップアウト追加

    # 出力層
    nn.Linear(FC1_OUT_FEATURES, OUTPUT_SIZE),
)

# 学習デバイスへ転送
model = model.to(device)

# ダミー入力で出力形状を確認
dummy_input = torch.randn(1, INPUT_CHANNELS, IMAGE_HEIGHT, IMAGE_WIDTH).to(device)
output = model(dummy_input)
print("出力の形状:", output.size())
print("")
print("torch.Size([1, 2]) になることを確認してください。")

model

criterion = nn.CrossEntropyLoss()

# weight_decay：L2正則化の係数
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)

# step_size：何エポックごとに学習率を下げるか
# gamma：学習率を何倍にするか（ここでは 0.1 倍）
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

EPOCHS = 20
train_loss_list = []
val_loss_list   = []
train_acc_list  = []
val_acc_list    = []

for epoch in range(EPOCHS):
    # ============================================================
    #                        訓練フェーズ
    # ============================================================
    model.train()
    train_loss   = 0.0
    train_correct = 0
    train_total   = 0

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
    train_accuracy = 100.0 * train_correct / train_total
    train_loss_list.append(train_loss)
    train_acc_list.append(train_accuracy)

    # ============================================================
    #                        検証フェーズ
    # ============================================================
    model.eval()
    val_loss   = 0.0
    val_correct = 0
    val_total   = 0

    with torch.no_grad():
        for images, labels in tqdm(val_loader,
                                   desc=f'Epoch {epoch+1}/{EPOCHS} [Val]',
                                   leave=False):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss   += loss.item() * images.size(0)
            
            predicted = outputs.argmax(dim=1)
    val_total += labels.size(0)
    val_correct += (predicted == labels).sum().item()

val_loss /= val_total
val_accuracy = 100.0 * val_correct / val_total
val_loss_list.append(val_loss)
val_acc_list.append(val_accuracy)

# 学習率を更新
scheduler.step()

print(f'Epoch {epoch+1}/{EPOCHS}', 
      f'Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.2f}%, '
      f'Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.2f}%')



