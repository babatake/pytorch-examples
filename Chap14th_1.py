import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder
import numpy as np
from sklearn.model_selection import StratifiedKFold   # K-Foldクロスバリデーション
from copy import deepcopy                              # K-Fold用モデルのコピー
from tqdm import tqdm
from torchvision import models

# =========================
#  前処理 & データセット
# =========================

data_transforms = {
    'train': transforms.Compose([
        transforms.ToTensor(),
    ]),
    'val': transforms.Compose([
        transforms.ToTensor(),
    ])
}

IMAGE_DIR = "/home/tbaba/ドキュメント/Pytorch_examples/Chap4th/Cable1_Dataset"
full_dataset = ImageFolder(root=IMAGE_DIR)  # transform は CustomDataset 側で適用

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

# =========================
#  デバイス設定
# =========================

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print('使用デバイス:', device)

# =========================
#  ResNet18 転移学習モデル
# =========================

NUM_CLASSES = 2   # クラス数

# 学習済み ResNet18 をロード
resnet_weights = models.ResNet18_Weights.IMAGENET1K_V1
model_base = models.resnet18(weights=resnet_weights)

# いったん全パラメータを凍結
for param in model_base.parameters():
    param.requires_grad = False

# 最終 FC 層を自分のクラス数に付け替え
num_features = model_base.fc.in_features
model_base.fc = nn.Sequential(
    nn.Dropout(p=0.5),
    nn.Linear(num_features, NUM_CLASSES)
)

# 最後のブロック layer4 と fc だけ学習させる
for param in model_base.layer4.parameters():
    param.requires_grad = True
for param in model_base.fc.parameters():
    param.requires_grad = True

model_base = model_base.to(device)

criterion = nn.CrossEntropyLoss()

# =========================
#  K-Fold 交差検証の設定
# =========================

K = 5                # K-Fold の分割数
EPOCHS = 10          # エポック数
BATCH_SIZE = 8       # バッチサイズ
LEARNING_RATE = 0.001  # 学習率

skfold = StratifiedKFold(n_splits=K, shuffle=True, random_state=42)

# fold ごとの平均値を保存するリスト
fold_train_losses = []
fold_val_losses   = []
fold_train_accs   = []
fold_val_accs     = []

# 全データのインデックスとラベルを取得
indices = np.arange(len(full_dataset))
labels  = np.array([full_dataset[i][1] for i in range(len(full_dataset))])

# =========================
#  Fold ループ
# =========================

for fold_idx, (train_idx, val_idx) in enumerate(skfold.split(indices, labels)):
    print(f"\n====== FOLD {fold_idx+1} / {K} ======")

    # 分割された index を使ってサブセット作成
    train_set = CustomDataset(full_dataset, train_idx,
                              transform=data_transforms['train'])
    val_set   = CustomDataset(full_dataset, val_idx,
                              transform=data_transforms['val'])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False)

    # この fold 用のモデルを deepcopy で作成（重みを独立させる）
    model = deepcopy(model_base).to(device)

    # Optimizer も fold ごとに新しく
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # この fold 内での epoch ごとの履歴
    train_loss_history = []
    val_loss_history   = []
    train_acc_history  = []
    val_acc_history    = []

    # ========= エポックループ =========
    for epoch in range(EPOCHS):
        # ---- 学習フェーズ ----
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in tqdm(
            train_loader,
            desc=f'Epoch {epoch+1}/{EPOCHS} [Train Fold {fold_idx + 1}]',
            leave=False
        ):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            # 損失・正解数を集計
            running_loss += loss.item() * images.size(0)
            predicted = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_epoch_loss = running_loss / total
        train_epoch_acc  = 100.0 * correct / total
        train_loss_history.append(train_epoch_loss)
        train_acc_history.append(train_epoch_acc)

        # ---- 検証フェーズ ----
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in tqdm(
                val_loader,
                desc=f'Epoch {epoch+1}/{EPOCHS} [Val   Fold {fold_idx + 1}]',
                leave=False
            ):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * images.size(0)
                predicted = outputs.argmax(dim=1)
                val_total  += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_epoch_loss = val_running_loss / val_total
        val_epoch_acc  = 100.0 * val_correct / val_total
        val_loss_history.append(val_epoch_loss)
        val_acc_history.append(val_epoch_acc)

        print(f"Epoch {epoch+1}/{EPOCHS} "
              f"- Train Loss: {train_epoch_loss:.4f}, Train Acc: {train_epoch_acc:.2f}% "
              f"- Val Loss: {val_epoch_loss:.4f}, Val Acc: {val_epoch_acc:.2f}%")

    # この fold の平均値を保存（最後の epoch だけ使うなら [-1] でも可）
    fold_train_losses.append(np.mean(train_loss_history))
    fold_val_losses.append(np.mean(val_loss_history))
    fold_train_accs.append(np.mean(train_acc_history))
    fold_val_accs.append(np.mean(val_acc_history))

# =========================
#  K-Fold 全体の結果表示
# =========================

print("\n===== K-Fold 結果 (平均値) =====")
print(f"Train Loss: {np.mean(fold_train_losses):.4f} ± {np.std(fold_train_losses):.4f}")
print(f"Val   Loss: {np.mean(fold_val_losses):.4f} ± {np.std(fold_val_losses):.4f}")
print(f"Train Acc : {np.mean(fold_train_accs):.2f}% ± {np.std(fold_train_accs):.2f}%")
print(f"Val   Acc : {np.mean(fold_val_accs):.2f}% ± {np.std(fold_val_accs):.2f}%")
