import os
import datetime  # 実験名に日時を挿入するためのライブラリ
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision.datasets import ImageFolder
import random
import numpy as np
from copy import deepcopy

# ★★ Mlflow関連 ここから ★★
import mlflow          # Mlflowによる実験管理
import mlflow.pytorch  # MlflowでPyTorchモデルを保存・読込
from mlflow.models.signature import infer_signature  # モデルの入力・出力形式を推定
from mlflow.tracking import MlflowClient
tracking_dir = "mlruns"  # Mlflowが実験内容を保存するディレクトリ名を指定

# ★ ディレクトリの作成
os.makedirs(tracking_dir, exist_ok=True)

# ★ 実験結果の保存先（トラッキングURI）を指定
mlflow.set_tracking_uri(tracking_dir)

# ★ 実験名とモデルの登録名を指定
exp_name = "実験1_最適化関数の比較"
exp_name += f"_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
mlflow.set_experiment(exp_name)
REGISTERED_MODEL_NAME = "ImageClassifier"

# ★ すでにアクティブなRunがあれば強制終了
if mlflow.active_run() is not None:
    mlflow.end_run()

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

IMAGE_DIR = "/home/tbaba/ドキュメント/Pytorch_examples/Chap5th/Cable1_Dataset" # 先ほど説明、複数の画像データフォルダのディレクトリを指定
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

# 多層パーセプトロン（MLP） モデル定義
INPUT_SIZE  = c * h * w       # 入力サイズを計算（チャンネル数 × 高さ × 幅）
HIDDEN_SIZE1 = 128            # 第1層の隠れ層のニューロン（ユニット）数
HIDDEN_SIZE2 = 64            # 第2層の隠れ層のユニット数
OUTPUT_SIZE  = 2             # 出力サイズ（クラス数）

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

# 比較したい最適化関数の名前をリスト化
OPTIMIZER_LIST = ['Adam', 'RMSProp', 'Momentum_SGD', 'Adagrad', 'AdamW']


LEARNING_RATE = 0.001  # 学習率を指定
NUM_EPOCHS   = 10      # エポック数を指定

# モデルの初期重みを保存
init_state = deepcopy(model.state_dict())

for optimizer_name in OPTIMIZER_LIST:
    # モデルを初期状態に戻す
    model.load_state_dict(init_state)

    # ===== Optimizer の選択 =====
    if optimizer_name == "Adam":
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    elif optimizer_name == "RMSProp":
        optimizer = optim.RMSprop(model.parameters(), lr=LEARNING_RATE)
    elif optimizer_name == "Momentum_SGD":
        optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9)
    elif optimizer_name == "Adagrad":
        optimizer = optim.Adagrad(model.parameters(), lr=LEARNING_RATE)
    elif optimizer_name == "AdamW":
        optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    else:
        raise ValueError("Unsupported optimizer")

    # ===== Mlflow の run 開始 =====
    with mlflow.start_run(run_name=f"Optimizer_{optimizer_name}"):
        mlflow.log_param("optimizer", optimizer_name)
        mlflow.log_param("batch_size", BATCH_SIZE)
        mlflow.log_param("learning_rate", LEARNING_RATE)
        mlflow.log_param("num_epochs", NUM_EPOCHS)

        best_val_acc = -1.0

        for epoch in range(NUM_EPOCHS):
            start_time = time.time()
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            # ======= Train =======
            for images, labels in train_loader:
                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * images.size(0)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

            train_loss = running_loss / total
            train_acc = correct / total

            # ======= Validation =======
            model.eval()
            val_running_loss = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device)
                    labels = labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                    val_running_loss += loss.item() * images.size(0)
                    preds = outputs.argmax(dim=1)
                    val_correct += (preds == labels).sum().item()
                    val_total += labels.size(0)

            val_loss = val_running_loss / val_total
            val_acc = val_correct / val_total
            best_val_acc = max(best_val_acc, val_acc)
            epoch_time = time.time() - start_time

            print(
                f"Optimizer: {optimizer_name}  Epoch [{epoch+1} / {NUM_EPOCHS}],"
                f"\n Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f},"
                f"\n Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f},"
                f"\n Epoch Time: {epoch_time:.2f}s"
            )

            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("train_acc",  train_acc,  step=epoch)
            mlflow.log_metric("val_loss",   val_loss,   step=epoch)
            mlflow.log_metric("val_acc",    val_acc,    step=epoch)
            mlflow.log_metric("epoch_time", epoch_time, step=epoch)

        # ===== モデル保存 & 登録 =====
        model.eval()
        example_input = torch.randn(1, c, h, w, device=device, dtype=torch.float32)
        with torch.no_grad():
            example_output = model(example_input)

        example_input_np  = example_input.cpu().numpy()
        example_output_np = example_output.cpu().numpy()
        signature = infer_signature(example_input_np, example_output_np)

        logged_info = mlflow.pytorch.log_model(
            model,
            name=f"model_{optimizer_name}",
            signature=signature,
            input_example=example_input_np,
        )

        model_uri = getattr(logged_info, "model_uri", None)
        mv = mlflow.register_model(model_uri, REGISTERED_MODEL_NAME)

        # 実験結果をあとから検索・比較しやすくするためにタグを追加
        client = MlflowClient()
        client.set_model_version_tag(mv.name, mv.version, "experiment",   exp_name)
        client.set_model_version_tag(mv.name, mv.version, "optimizer",    optimizer_name)
        client.set_model_version_tag(mv.name, mv.version, "batch_size",   str(BATCH_SIZE))
        client.set_model_version_tag(mv.name, mv.version, "learning_rate", str(LEARNING_RATE))
        client.set_model_version_tag(mv.name, mv.version, "best_val_acc", f"{best_val_acc:.4f}")

        print(f"Registered: name={mv.name}, version={mv.version}")
