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

# 本講では「学習パイプラインを理解する」ことを優先し、
# データ拡張や正規化は行わず、64へのリサイズとテンソル化だけを行う
# train/val 共通の transform として適用する
data_transforms = {
    'train': transforms.Compose([
    transforms.Resize([64, 64]),  # 画像のサイズを64 × 64ピクセルにリサイズ
    transforms.ToTensor(),        # 画像をテンソルに変換
]),
'val': transforms.Compose([
    transforms.Resize([64, 64]),  # 画像のサイズを64 × 64ピクセルにリサイズ
    transforms.ToTensor(),        # 画像をテンソルに変換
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


# パラメータをプレースホルダとしておく。c, h, w の実値を代入想定
INPUT_CHANNELS = c  # 入力画像のチャンネル数
IMAGE_HEIGHT   = h  # 入力画像の高さ
IMAGE_WIDTH    = w  # 入力画像の幅

# 畳み込み層の出力チャネル（特徴マップの枚数）
CONV1_OUT_CHANNELS = 16

KERNEL_SIZE = 3     # 畳み込みカーネル（フィルタ）の大きさ
PADDING     = 1     # ゼロパディングのサイズ（周囲に幅1ピクセルのゼロを足す）
POOL_SIZE   = 2     # プーリング層の領域サイズ（2 × 2 で縮小する）
POOL_NUM    = 1     # プーリングを行う回数（ここでは1回）

FC1_OUT_FEATURES = 128  # 全結合層（隠れ層1）の出力ユニット数
OUTPUT_SIZE      = 2    # 最終出力の次元（例：2クラス分類など）

OUT_HEIGHT = IMAGE_HEIGHT // (POOL_SIZE ** POOL_NUM)  # プーリング後の出力画像の高さ
OUT_WIDTH  = IMAGE_WIDTH  // (POOL_SIZE ** POOL_NUM)  # プーリング後の出力画像の幅

# Flatten後のベクトル次元（出力特徴マップのチャンネル数 × OUT_HEIGHT × OUT_WIDTH）
FLATTEN_SIZE = CONV1_OUT_CHANNELS * OUT_HEIGHT * OUT_WIDTH

# モデル定義
model = nn.Sequential(
    # 畳み込み層1（入力チャネル → CONV1_OUT_CHANNELS）
    nn.Conv2d(INPUT_CHANNELS, CONV1_OUT_CHANNELS,
              kernel_size=KERNEL_SIZE, padding=PADDING),
    nn.ReLU(),
    nn.MaxPool2d(POOL_SIZE),   # 最大値プーリング層（画像サイズを縮小）

    nn.Flatten(),              # 平坦化（2次元の特徴マップを1次元ベクトルに変換）

    # 全結合層（入力次元FLATTEN_SIZE、出力次元128）
    nn.Linear(FLATTEN_SIZE, FC1_OUT_FEATURES),
    nn.ReLU(),

    # 出力層（クラス数に合わせる）
    nn.Linear(FC1_OUT_FEATURES, OUTPUT_SIZE),
)

# モデルをデバイスに転送
model = model.to(device)

# 1 枚のテスト画像を使って出力形状を確認
dummy_input = torch.randn(1, INPUT_CHANNELS, IMAGE_HEIGHT, IMAGE_WIDTH).to(device)
output = model(dummy_input)
print("出力の形状:", output.size())
print("")
print("torch.Size([1, 2]) になることを確認してください。")

model

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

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
