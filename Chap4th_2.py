import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder
import numpy as np
from sklearn.model_selection import StratifiedKFold   # K-Foldクロスバリデーション
from copy import deepcopy                              # K-Fold用モデルのコピー
from tqdm import tqdm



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

IMAGE_DIR = "/home/tbaba/ドキュメント/Pytorch_examples/Chap3rd/Cable1_Dataset"   # 本記述例。実際のディレクトリ名に合わせること
full_dataset = ImageFolder(root=IMAGE_DIR)


class CustomDataset(Dataset):
    def __init__(self, base_dataset, indices, transform=None):
        self.base_dataset = base_dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_index = self.indices[idx]
        image, label = self.base_dataset[real_index]
        if self.transform:
            image = self.transform(image)
        return image, label


# 学習デバイスの設定（GPU があれば GPU、なければ CPU）
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print('使用デバイス',device)


INPUT_SIZE   = 3 * 64 * 64   # 入力画像のサイズ（例：64×64ピクセル 3チャンネル）
HIDDEN_SIZE1 = 512           # 第1層の隠れ層のユニット数
HIDDEN_SIZE2 = 256           # 第2層の隠れ層のユニット数
OUTPUT_SIZE  = 2             # 出力サイズ（例：2クラス分類など）

# ベースモデルを定義
# model_base と model と変数名を区別している点に注意
model_base = nn.Sequential(
    nn.Flatten(),                          # 入力画像を1次元ベクトルに平坦化
    nn.Linear(INPUT_SIZE, HIDDEN_SIZE1),   # 全結合層1
    nn.ReLU(),                             # 活性化関数ReLU
    nn.Linear(HIDDEN_SIZE1, HIDDEN_SIZE2), # 全結合層2
    nn.ReLU(),                             # 活性化関数ReLU
    nn.Linear(HIDDEN_SIZE2, OUTPUT_SIZE)   # 出力層
)

# ネットワーク構成を表示
model_base


criterion = nn.CrossEntropyLoss()

K = 5                # K-Fold の分割数
EPOCHS = 10          # エポック数の設定
BATCH_SIZE = 8       # バッチサイズの設定
LEARNING_RATE = 0.001  # 学習率の設定

# Kfold のインスタンスを作成
skfold = StratifiedKFold(n_splits=K, shuffle=True, random_state=42)

fold_train_losses = [] 
fold_val_losses   = []
fold_train_accs   = []
fold_val_accs     = []

# データセットのインデックスとラベルを準備
indices = np.arange(len(full_dataset))
labels  = np.array([full_dataset[i][1] for i in range(len(full_dataset))])

# ストラティファイド KFold で学習/検証データを作成してループ
for fold_idx, (train_idx, val_idx) in enumerate(skfold.split(indices, labels)):
    print(f"====== FOLD {fold_idx+1} / {K} ======")

    # データセット作成（分割された index を利用）
    train_set = CustomDataset(full_dataset, train_idx, transform=data_transforms['train'])
    val_set   = CustomDataset(full_dataset, val_idx,   transform=data_transforms['val'])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False)

    # モデルを fold ごとに初期化（deepcopy で別インスタンスを作成）
    model = deepcopy(model_base)

    model.to(device)

    # 最適化関数（フォールドごとに初期化）
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 記録用のリスト
    train_loss_history = []
    val_loss_history   = []
    train_acc_history  = []
    val_acc_history    = []

    # ======== エポックループ ==========
    for epoch in range(EPOCHS):

        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in tqdm(
                train_loader,
                desc=f'Epoch {epoch+1}/{EPOCHS}[Train Fold {fold_idx + 1}]'):
            
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        predicted = outputs.argmax(dim=1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_epoch_loss = running_loss / total
    train_epoch_acc  = 100.0 * correct / total
    train_loss_history.append(train_epoch_loss)
    train_acc_history.append(train_epoch_acc)

    # ========= 検証フェーズ =========
    model.eval()
    val_running_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in tqdm(
                val_loader,
                desc=f'Epoch {epoch+1}/{EPOCHS}[Val Fold {fold_idx + 1}]',
                leave=False):

            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_running_loss += loss.item() * images.size(0)
            predicted = outputs.argmax(dim=1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_epoch_loss = val_running_loss / val_total
    val_epoch_acc  = 100.0 * val_correct / val_total
    val_loss_history.append(val_epoch_loss)
    val_acc_history.append(val_epoch_acc)

    print(f"Epoch {epoch+1}/{EPOCHS}")
    print(f"  Train Loss: {train_epoch_loss:.4f}, "
          f"Train Acc: {train_epoch_acc:.2f}%")
    print(f"  Val   Loss: {val_epoch_loss:.4f}, "
          f"Val   Acc: {val_epoch_acc:.2f}%")

# フォールドごとの最終値を保存
fold_train_losses.append(train_loss_history[-1])
fold_val_losses.append(val_loss_history[-1])
fold_train_accs.append(train_acc_history[-1])
fold_val_accs.append(val_acc_history[-1])
print("\n===== K-Fold Result（最後のepoch） =====")

mean_train_loss = np.mean(fold_train_losses)
std_train_loss  = np.std(fold_train_losses)
mean_val_loss   = np.mean(fold_val_losses)
std_val_loss    = np.std(fold_val_losses)

mean_train_acc = np.mean(fold_train_accs)
std_train_acc  = np.std(fold_train_accs)
mean_val_acc   = np.mean(fold_val_accs)
std_val_acc    = np.std(fold_val_accs)

print(f"Train Loss: {mean_train_loss:.4f} ± {std_train_loss:.4f}")
print(f"Val   Loss: {mean_val_loss:.4f} ± {std_val_loss:.4f}")
print(f"Train Acc: {mean_train_acc:.2f}% ± {std_train_acc:.2f}%")
print(f"Val   Acc: {mean_val_acc:.2f}% ± {std_val_acc:.2f}%")



