import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Dataset
from torchvision import transforms, datasets
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import pandas as pd
import os
from torch.optim.lr_scheduler import StepLR
from PIL import Image
import argparse
import sys
from sklearn.metrics import confusion_matrix, accuracy_score


# =======================
# CONFIG / SWITCHES
# =======================
USE_SYNTHETIC = False             # Prefer real data in Dataset/, fallback to synthetic
SYNTH_IMG_SAMPLES = 1200          # total synthetic images
SYNTH_SIG_SAMPLES = 1200          # total synthetic signals
IMG_SIZE = (128, 128)             # H, W
NUM_CLASSES = 2
BATCH_SIZE = 32
CNN_EPOCHS = 10
RNN_EPOCHS = 12

# Dataset paths
ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "Dataset"
IMAGE_DIR = DATASET_DIR / "images"
IMAGE_TRAIN_DIR = IMAGE_DIR / "train"
IMAGE_VALID_DIR = IMAGE_DIR / "valid"
IMAGE_TEST_DIR  = IMAGE_DIR / "test"
SIGNAL_CSV = DATASET_DIR / "detect_dataset.csv"


# =======================
# DEVICE
# =======================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)



# =======================
# Synthetic Data Generators
# =======================
class SyntheticImageDataset(Dataset):
    """
    Generate synthetic 2D images that mimic frequency-like patterns.
    label 0: lower-frequency horizontal bands
    label 1: higher-frequency checker/stripes
    """

    def __init__(self, n_samples: int, img_size=(128, 128), transform=None):
        self.n = n_samples
        self.img_h, self.img_w = img_size
        self.transform = transform

    def __len__(self):
        return self.n

    def _gen_image(self, label: int):
        h, w = self.img_h, self.img_w
        y = torch.linspace(0, 1, steps=h).unsqueeze(1).repeat(1, w)
        x = torch.linspace(0, 1, steps=w).unsqueeze(0).repeat(h, 1)
        base = torch.randn(h, w) * 0.1
        if label == 0:
            pattern = torch.sin(2 * torch.pi * 4 * y)
        else:
            pattern = torch.sign(torch.sin(2 * torch.pi * 12 * x) * torch.sin(2 * torch.pi * 12 * y))
        img = pattern + base
        img = (img - img.min()) / (img.max() - img.min() + 1e-6)
        img3 = torch.stack([img, img, img], dim=0)  # (3, H, W)
        return img3

    def __getitem__(self, idx):
        label = torch.randint(low=0, high=NUM_CLASSES, size=(1,)).item()
        img = self._gen_image(label)
        if self.transform:
            img = self.transform(img)
        return img, label


def make_synthetic_signal_dataset(n_samples: int, feature_dim: int = 32):
    """
    Generate synthetic 1-step sequences with frequency-domain-like features.
    label 0: energy concentrated in lower indices
    label 1: energy concentrated in higher indices
    Returns X: (n, 1, feature_dim), y: (n,)
    """
    X = torch.zeros((n_samples, 1, feature_dim), dtype=torch.float32)
    y = torch.zeros((n_samples,), dtype=torch.long)
    for i in range(n_samples):
        label = torch.randint(0, NUM_CLASSES, (1,)).item()
        y[i] = label
        vec = torch.randn(feature_dim) * 0.2
        if label == 0:
            vec[: feature_dim // 3] += torch.randn(feature_dim // 3) * 1.0 + 1.0
        else:
            vec[2 * feature_dim // 3 :] += torch.randn(feature_dim - 2 * feature_dim // 3) * 1.0 + 1.0
        X[i, 0, :] = vec
    return X.numpy(), y.numpy()


# =======================
# Lightweight CNN
# =======================
class SimpleCNN(nn.Module):
    def __init__(self, in_ch=3, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64x64

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * (IMG_SIZE[0] // 8) * (IMG_SIZE[1] // 8), 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# =======================
# Placeholder for future blockchain integration
# =======================
def store_on_blockchain(ic_id: str, is_real: bool, meta: dict):
    record = {
        "ic_id": ic_id,
        "is_real": bool(is_real),
        "meta": meta,
    }
    print("[BLOCKCHAIN-STUB] Would store:", record)


# =======================
# 1. IMAGE MODEL (CNN)
# =======================
# Separate transforms for synthetic (already Tensor) vs real (PIL -> Tensor)
transform_img_synth = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

transform_img_real_train = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

transform_img_real_val = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

use_real_images = (
    IMAGE_TRAIN_DIR.exists() and IMAGE_VALID_DIR.exists() and IMAGE_TEST_DIR.exists()
)

if use_real_images and not USE_SYNTHETIC:
    print(f"[DATA] Using real images from: {IMAGE_DIR}")
    train_data = datasets.ImageFolder(str(IMAGE_TRAIN_DIR), transform=transform_img_real_train)
    valid_data = datasets.ImageFolder(str(IMAGE_VALID_DIR), transform=transform_img_real_val)
    test_data  = datasets.ImageFolder(str(IMAGE_TEST_DIR),  transform=transform_img_real_val)
    class_names = train_data.classes
else:
    print("[DATA] Using synthetic images (fallback)")
    n_train = int(SYNTH_IMG_SAMPLES * 0.7)
    n_val = int(SYNTH_IMG_SAMPLES * 0.15)
    n_test = SYNTH_IMG_SAMPLES - n_train - n_val
    train_data = SyntheticImageDataset(n_train, img_size=IMG_SIZE, transform=transform_img_synth)
    valid_data = SyntheticImageDataset(n_val, img_size=IMG_SIZE, transform=transform_img_synth)
    test_data  = SyntheticImageDataset(n_test, img_size=IMG_SIZE, transform=transform_img_synth)
    # Default semantic names for binary classification
    class_names = ["fault", "not_fault"]

train_loader_img = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
valid_loader_img = DataLoader(valid_data, batch_size=BATCH_SIZE, shuffle=False)
test_loader_img  = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

model_cnn = SimpleCNN(in_ch=3, num_classes=NUM_CLASSES).to(device)
criterion_img = nn.CrossEntropyLoss()
optimizer_img = optim.Adam(model_cnn.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler_img = StepLR(optimizer_img, step_size=3, gamma=0.5)

# Train CNN with early stopping
best_cnn_acc = 0.0
patience_cnn = 3
stale_cnn = 0
for epoch in range(CNN_EPOCHS):
    model_cnn.train()
    running_loss = 0.0
    for images, labels in train_loader_img:
        images = images.to(device)
        labels = labels.to(device)
        optimizer_img.zero_grad()
        outputs = model_cnn(images)
        loss = criterion_img(outputs, labels)
        loss.backward()
        optimizer_img.step()
        running_loss += loss.item()
    scheduler_img.step()
    # quick validation accuracy
    model_cnn.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in valid_loader_img:
            images, labels = images.to(device), labels.to(device)
            logits = model_cnn(images)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    val_acc = correct / max(1, total)
    print(f"[CNN] Epoch {epoch + 1}/{CNN_EPOCHS} - Loss: {running_loss / max(1, len(train_loader_img)):.4f} - ValAcc: {val_acc:.3f}")
    if val_acc > best_cnn_acc:
        best_cnn_acc = val_acc
        stale_cnn = 0
    else:
        stale_cnn += 1
        if stale_cnn >= patience_cnn:
            print(f"[CNN] Early stopping at epoch {epoch + 1}. Best ValAcc: {best_cnn_acc:.3f}")
            break


# =======================
# 2. SIGNAL MODEL (RNN)
# =======================
use_real_signals = SIGNAL_CSV.exists()
if use_real_signals and not USE_SYNTHETIC:
    print(f"[DATA] Using real signals from: {SIGNAL_CSV}")
    df = pd.read_csv(SIGNAL_CSV)
    # Try common label column names
    target_col = None
    for candidate in ["Output (S)", "label", "target", "y"]:
        if candidate in df.columns:
            target_col = candidate
            break
    if target_col is None:
        raise ValueError("Could not find a label column in detect_dataset.csv. Expected one of: 'Output (S)', 'label', 'target', 'y'.")
    # Encode labels to 0/1 if needed
    y_series = df[target_col]
    if y_series.dtype.kind not in {"i", "u"}:  # non-integer
        classes = sorted(y_series.unique().tolist())
        if len(classes) != 2:
            raise ValueError(f"Expected binary labels, found {len(classes)} unique values: {classes}")
        mapping = {classes[0]: 0, classes[1]: 1}
        y = y_series.map(mapping).astype(int).values
    else:
        # If labels are not 0/1, map min->0, max->1
        uniq = sorted(pd.unique(y_series))
        if len(uniq) != 2:
            raise ValueError(f"Expected binary labels, found {len(uniq)} unique values: {uniq}")
        if set(uniq) != {0, 1}:
            mapping = {uniq[0]: 0, uniq[1]: 1}
            y = y_series.map(mapping).astype(int).values
        else:
            y = y_series.astype(int).values

    X_df = df.drop(columns=[target_col])
    # Keep only numeric columns
    X_df = X_df.select_dtypes(include=[np.number])
    if X_df.shape[1] == 0:
        raise ValueError("No numeric feature columns found in detect_dataset.csv after dropping label column.")
    # Replace inf with NaN, then impute with median
    X_df = X_df.replace([np.inf, -np.inf], np.nan)
    X_df = X_df.fillna(X_df.median(numeric_only=True))
    # Drop zero-variance columns to avoid scaler issues
    std = X_df.std(numeric_only=True)
    keep_cols = std[std > 0].index
    X_df = X_df[keep_cols]
    scaler = StandardScaler()
    X = scaler.fit_transform(X_df.values)
    # Final safety: replace any lingering NaNs
    X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
    # reshape to (N, 1, F)
    X = X.reshape(X.shape[0], 1, X.shape[1])
else:
    print("[DATA] Using synthetic signals (fallback)")
    X, y = make_synthetic_signal_dataset(SYNTH_SIG_SAMPLES, feature_dim=32)

# Create train/val/test split: 20% test, 20% of remaining for val (i.e., 16% of total)
X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.2, random_state=42, stratify=y_train_val)

X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.long)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)

train_loader_rnn = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)
val_loader_rnn = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=BATCH_SIZE)
test_loader_rnn = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=BATCH_SIZE)


class RNNModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=2, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.2 if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # last time step
        return self.fc(out)


model_rnn = RNNModel(input_dim=X_train.shape[2], hidden_dim=64, output_dim=NUM_CLASSES, num_layers=2).to(device)
# Class weights to handle imbalance
class_counts = np.bincount(y_train.astype(int)) if hasattr(y_train, "astype") else np.bincount(y_train)
if len(class_counts) == 2 and min(class_counts) > 0:
    weights = torch.tensor((class_counts.max() / class_counts).astype(np.float32), device=device)
    criterion_rnn = nn.CrossEntropyLoss(weight=weights)
else:
    criterion_rnn = nn.CrossEntropyLoss()
optimizer_rnn = optim.Adam(model_rnn.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler_rnn = StepLR(optimizer_rnn, step_size=4, gamma=0.5)

# Train RNN with early stopping
best_rnn_acc = 0.0
patience_rnn = 3
stale_rnn = 0
for epoch in range(RNN_EPOCHS):
    model_rnn.train()
    running_loss = 0.0
    for signals, labels in train_loader_rnn:
        signals = signals.to(device)
        labels = labels.to(device)
        optimizer_rnn.zero_grad()
        outputs = model_rnn(signals)
        loss = criterion_rnn(outputs, labels)
        loss.backward()
        optimizer_rnn.step()
        running_loss += loss.item()
    scheduler_rnn.step()
    # validation accuracy
    model_rnn.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for signals, labels in val_loader_rnn:
            signals, labels = signals.to(device), labels.to(device)
            logits = model_rnn(signals)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    val_acc = correct / max(1, total)
    print(f"[RNN] Epoch {epoch + 1}/{RNN_EPOCHS} - Loss: {running_loss / max(1, len(train_loader_rnn)):.4f} - ValAcc: {val_acc:.3f}")
    if val_acc > best_rnn_acc:
        best_rnn_acc = val_acc
        stale_rnn = 0
    else:
        stale_rnn += 1
        if stale_rnn >= patience_rnn:
            print(f"[RNN] Early stopping at epoch {epoch + 1}. Best ValAcc: {best_rnn_acc:.3f}")
            break


# =======================
# 3. LATE FUSION
# =======================
def late_fusion(image_batch, signal_batch):
    model_cnn.eval()
    model_rnn.eval()
    with torch.no_grad():
        img_probs = F.softmax(model_cnn(image_batch.to(device)), dim=1)
        sig_probs = F.softmax(model_rnn(signal_batch.to(device)), dim=1)
        final_probs = (img_probs + sig_probs) / 2
        prediction = torch.argmax(final_probs, dim=1)
    return prediction, final_probs


# =======================
# 4. SINGLE IMAGE INFERENCE (CNN)
# =======================
def predict_ic_image(image_path: str, model: nn.Module, device: torch.device, class_names):
    """
    Load a single IC image and predict fault/not_fault with confidence using the CNN.
    Uses the validation transform for real images.
    """
    model.eval()
    img = Image.open(image_path).convert("RGB")
    # If we used real images, use the real val transform; otherwise synthetic transform works too
    transform = transform_img_real_val if 'transform_img_real_val' in globals() else transform_img_synth
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        idx = int(np.argmax(probs))
        conf = float(np.nan_to_num(probs[idx], nan=0.0))
        label = class_names[idx] if class_names and idx < len(class_names) else str(idx)
    return label, conf


############################
# 3a. CNN TEST EVALUATION #
############################
model_cnn.eval()
cnn_y_true, cnn_y_pred = [], []
with torch.no_grad():
    for images, labels in test_loader_img:
        images, labels = images.to(device), labels.to(device)
        logits = model_cnn(images)
        preds = torch.argmax(logits, dim=1)
        cnn_y_true.extend(labels.cpu().numpy().tolist())
        cnn_y_pred.extend(preds.cpu().numpy().tolist())
cnn_acc = accuracy_score(cnn_y_true, cnn_y_pred)
cnn_cm = confusion_matrix(cnn_y_true, cnn_y_pred)
print("[CNN][TEST] Accuracy:", f"{cnn_acc:.3f}")
print("[CNN][TEST] Confusion Matrix:\n", cnn_cm)

############################
# 3b. RNN TEST EVALUATION #
############################
model_rnn.eval()
rnn_y_true, rnn_y_pred = [], []
with torch.no_grad():
    for signals, labels in test_loader_rnn:
        signals, labels = signals.to(device), labels.to(device)
        logits = model_rnn(signals)
        preds = torch.argmax(logits, dim=1)
        rnn_y_true.extend(labels.cpu().numpy().tolist())
        rnn_y_pred.extend(preds.cpu().numpy().tolist())
rnn_acc = accuracy_score(rnn_y_true, rnn_y_pred)
rnn_cm = confusion_matrix(rnn_y_true, rnn_y_pred)
print("[RNN][TEST] Accuracy:", f"{rnn_acc:.3f}")
print("[RNN][TEST] Confusion Matrix:\n", rnn_cm)

#############################################
# 3c. LATE FUSION TEST EVALUATION (if aligned)
#############################################
# Fusion evaluation requires aligned image+signal pairs for the same samples.
# If your Dataset is aligned (same number of samples and matching order),
# we can compute accuracy using image labels as ground truth.
fusion_possible = len(test_loader_img.dataset) == len(test_loader_rnn.dataset)
if fusion_possible:
    print("[FUSION] Attempting fused evaluation assuming aligned datasets of equal length.")
    # Iterate in lockstep
    img_iter = iter(DataLoader(test_loader_img.dataset, batch_size=BATCH_SIZE, shuffle=False))
    sig_iter = iter(DataLoader(test_loader_rnn.dataset, batch_size=BATCH_SIZE, shuffle=False))
    fusion_true, fusion_pred = [], []
    with torch.no_grad():
        while True:
            try:
                img_batch, img_labels = next(img_iter)
                sig_batch, _ = next(sig_iter)
            except StopIteration:
                break
            img_batch = img_batch.to(device)
            sig_batch = sig_batch.to(device)
            preds, probs = late_fusion(img_batch, sig_batch)
            fusion_true.extend(img_labels.numpy().tolist())
            fusion_pred.extend(preds.cpu().numpy().tolist())
    fusion_acc = accuracy_score(fusion_true, fusion_pred)
    fusion_cm = confusion_matrix(fusion_true, fusion_pred)
    print("[FUSION][TEST] Accuracy:", f"{fusion_acc:.3f}")
    print("[FUSION][TEST] Confusion Matrix:\n", fusion_cm)
else:
    print("[FUSION] Skipping fused test accuracy: image and signal test sets are not aligned/equal in size.")

# Minimal demo and blockchain stub on a small batch (from test sets)
sample_images, sample_labels = next(iter(test_loader_img))
sample_signals, _ = next(iter(test_loader_rnn))
preds, probs = late_fusion(sample_images, sample_signals)
print("Predictions:", preds.cpu().numpy())
print("Probabilities:", np.nan_to_num(probs.cpu().numpy()[:5], nan=0.0, posinf=1e6, neginf=-1e6))
for i in range(min(3, len(sample_labels))):
    ic_id = f"IC_{i:04d}"
    is_real = bool(preds[i].item())
    conf = probs[i, preds[i]].detach().cpu().item()
    if not np.isfinite(conf):
        conf = 0.0
    meta = {"confidence": float(conf)}
    store_on_blockchain(ic_id, is_real, meta)

# Parse CLI for single image inference
try:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--image", type=str, default=None, help="Path to an IC image for single-image inference")
    args, _ = parser.parse_known_args()
    if args.image:
        pred_label, pred_conf = predict_ic_image(args.image, model_cnn, device, class_names)
        print(f"[INFER] Image: {args.image} -> {pred_label} (confidence: {pred_conf:.3f})")
    elif sys.stdin and sys.stdin.isatty():
        # Interactive prompt (optional)
        user_path = input("Enter IC image path to classify (or press Enter to skip): ").strip().strip('"')
        if user_path:
            try:
                pred_label, pred_conf = predict_ic_image(user_path, model_cnn, device, class_names)
                print(f"[INFER] Image: {user_path} -> {pred_label} (confidence: {pred_conf:.3f})")
            except Exception as ie:
                print("[INFER] Could not process image:", ie)
except Exception as e:
    print("[INFER] Error:", e)
