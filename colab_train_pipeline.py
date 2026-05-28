import subprocess, sys

def pip_install(*pkgs):
    result = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[ERROR] pip install failed for {pkgs}. Stderr: {result.stderr.strip()}")
        raise subprocess.CalledProcessError(result.returncode, result.args, output=result.stdout, stderr=result.stderr)

def pip_uninstall(*pkgs):
    process = subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", *pkgs], capture_output=True, check=False)
    if process.returncode != 0 and "WARNING: Skipping" not in process.stderr.decode():
        print(f"[WARNING] Uninstall failed for {pkgs}: {process.stderr.decode().strip()}")

pip_install("pip", "--upgrade")

pip_uninstall("mediapipe")

pip_install("mediapipe")

pip_install("kaggle", "onnx", "onnxruntime", "torch", "torchvision", "scikit-learn", "tqdm", "kagglehub", "onnxscript")

import os, io, zipfile, json, random, math, warnings
import numpy as np
import cv2
import mediapipe as mp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from collections import Counter
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub

import mediapipe.tasks as tasks
from mediapipe.tasks import python
import requests
warnings.filterwarnings("ignore")

pip_install("onnxscript")

CFG = dict(
    kaggle_dataset   = "gti-upm/leapgestrecog",
    data_dir          = "/tmp/leapgestrecog",
    output_dir       = "/content/gesture_model",

    gesture_map = {
        "01_palm":       "palm",
        "02_l":          "l",
        "03_fist":       "fist",
        "04_fist_moved": "fist",   
        "05_thumb":      "thumb",
        "06_index":      "index",
        "07_ok":         "ok",
        "08_palm_moved": "palm_moved",
        "09_c":          "c",
        "10_down":       "down",
    },

    n_landmarks      = 21,
    coord_dim        = 3,           

    aug_noise_std      = 0.008,
    aug_perspective  = True,
    aug_flip_prob    = 0.5,
    aug_copies       = 4,             
    test_size        = 0.15,
    val_size         = 0.10,
    batch_size       = 512,
    epochs           = 150,
    lr               = 3e-3,
    weight_decay     = 1e-4,
    patience         = 15,
    lr_factor        = 0.5,
    lr_patience      = 7,
    label_smoothing  = 0.05,

    export_onnx      = True,
    export_tflite    = False,        
    onnx_opset       = 13,

    seed             = 42,
)

os.makedirs(CFG["output_dir"], exist_ok=True)
torch.manual_seed(CFG["seed"]); np.random.seed(CFG["seed"]); random.seed(CFG["seed"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Device: {DEVICE}")

def collect_image_paths(root: str, gesture_map: dict):

    records = []
    for subj_dir in sorted(os.listdir(root)):
        subj_path = os.path.join(root, subj_dir)
        if not os.path.isdir(subj_path):
            continue
        for gest_dir in sorted(os.listdir(subj_path)):
            label = None
            for key, val in gesture_map.items():
                if gest_dir.startswith(key.split("_")[0] + "_") or gest_dir == key:
                    label = val
                    break
            if label is None:
                for key in gesture_map:
                    if gest_dir.lower().replace(" ", "_").startswith(key[:2]):
                        label = gesture_map[key]
                        break
            if label is None:
                continue
            gest_path = os.path.join(subj_path, gest_dir)
            if not os.path.isdir(gest_path):
                continue
            for fname in os.listdir(gest_path):
                if fname.lower().endswith((".png", ".jpg", ".jpeg", ".pgm")):
                    records.append((os.path.join(gest_path, fname), label))
    return records

"""### MediaPipe Feature Extraction and Engineering
These functions are responsible for interacting with the MediaPipe Hand Landmarker, extracting the 3D coordinates of hand landmarks from images, normalizing these landmarks, and augmenting the data to create more training samples.
"""

def extract_landmarks_from_image(img_bgr: np.ndarray,
                                  detector) -> np.ndarray | None:
    """
    Extract 21×3 landmark array from a BGR image using the new MediaPipe Tasks API.
    Returns None if no hand is detected.
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_rgb))
    detection_result = detector.detect(mp_image)

    if not detection_result.hand_landmarks:
        return None

    lm = detection_result.hand_landmarks[0]
    coords = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
    return coords

def normalize_landmarks(coords: np.ndarray) -> np.ndarray:

    origin = coords[0].copy()
    coords = coords - origin

    scale = np.linalg.norm(coords, axis=1).max() + 1e-8
    coords = coords / scale

    ref_vec = coords[9, :2]                      
    angle   = math.atan2(ref_vec[0], ref_vec[1])
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rot = np.array([[cos_a, -sin_a],
                    [sin_a,  cos_a]], dtype=np.float32)
    coords[:, :2] = coords[:, :2] @ rot.T

    return coords.flatten()                    


def augment_landmarks(coords_flat: np.ndarray,
                       noise_std: float = 0.008,
                       perspective: bool = True,
                       flip: bool = False) -> np.ndarray:
   
    coords = coords_flat.reshape(21, 3).copy()

    coords += np.random.randn(*coords.shape).astype(np.float32) * noise_std

    if perspective:
        for axis in range(3):
            angle = np.random.uniform(-math.radians(10), math.radians(10))
            ca, sa = math.cos(angle), math.sin(angle)
            if axis == 0:
                R = np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]], np.float32)
            elif axis == 1:
                R = np.array([[ca,0,sa],[0,1,0],[-sa,0,ca]], np.float32)
            else:
                R = np.array([[ca,-sa,0],[sa,ca,0],[0,0,1]], np.float32)
            coords = coords @ R.T

    if flip:
        coords[:, 0] = -coords[:, 0]

    return coords.flatten()


def build_feature_matrix(records, gesture_map):
    label_to_idx = {v: i for i, v in enumerate(sorted(set(gesture_map.values())))}
    X_list, y_list = [], []
    skipped = 0

    # Download the hand landmarker model if not already present
    model_path = 'hand_landmarker.task'
    if not os.path.exists(model_path):
        # Use a publicly available model from MediaPipe Models GitHub
        model_url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        print(f"[INFO] Downloading MediaPipe Hand Landmarker model from {model_url}...")
        import requests
        response = requests.get(model_url)
        response.raise_for_status() # Raise an HTTPError for bad responses (4xx or 5xx)
        with open(model_path, 'wb') as f:
            f.write(response.content)
        print("[INFO] Hand Landmarker model downloaded.")

    base_options = python.BaseOptions(model_asset_path=model_path)
    options = python.vision.HandLandmarkerOptions(base_options=base_options,
                                                   num_hands=1,
                                                   min_hand_detection_confidence=0.3,
                                                   min_tracking_confidence=0.3,
                                                   min_hand_presence_confidence=0.3)
    detector = python.vision.HandLandmarker.create_from_options(options)

    for img_path, label in tqdm(records, desc="Extracting landmarks"):
        img = cv2.imread(img_path)
        if img is None:
            skipped += 1
            continue

        if len(img.shape) == 2 or img.shape[2] == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        img_eq = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        img_eq = cv2.cvtColor(img_eq, cv2.COLOR_GRAY2BGR)

        coords = extract_landmarks_from_image(img, detector)
        if coords is None:
            coords = extract_landmarks_from_image(img_eq, detector)
        if coords is None:
            skipped += 1
            continue

        feat = normalize_landmarks(coords)    
        X_list.append(feat)
        y_list.append(label_to_idx[label])

    print(f"[INFO] Extracted {len(X_list)} samples | Skipped (no hand): {skipped}")
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int64), label_to_idx


def augment_dataset(X: np.ndarray, y: np.ndarray, copies: int,
                    noise_std: float, perspective: bool) -> tuple:
    X_aug, y_aug = [X], [y]
    for _ in tqdm(range(copies), desc="Augmenting"):
        X_new = np.array([
            augment_landmarks(x, noise_std, perspective,
                              flip=random.random() < CFG["aug_flip_prob"])
            for x in X
        ], dtype=np.float32)
        X_aug.append(X_new)
        y_aug.append(y)
    return np.concatenate(X_aug), np.concatenate(y_aug)

class GestureDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def make_weighted_sampler(y_train: np.ndarray) -> WeightedRandomSampler:
    counts = Counter(y_train)
    weights = [1.0 / counts[c] for c in y_train]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


class ResidualBlock(nn.Module):

    def __init__(self, dim, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class GestureMLP(nn.Module):

    def __init__(self, in_dim: int = 63, num_classes: int = 9,
                 hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            ResidualBlock(hidden, dropout),
            ResidualBlock(hidden, dropout),
            ResidualBlock(hidden, dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        return self.head(x)

class EarlyStopping:
    def __init__(self, patience=15, delta=1e-4):
        self.patience  = patience
        self.delta     = delta
        self.counter   = 0
        self.best_loss = None
        self.stop      = False
        self.best_weights = None

    def __call__(self, val_loss, model):
        if self.best_loss is None or val_loss < self.best_loss - self.delta:
            self.best_loss    = val_loss
            self.counter      = 0
            self.best_weights = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True

    def restore(self, model):
        if self.best_weights:
            model.load_state_dict(self.best_weights)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, n = 0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(X)
        loss   = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct    += (logits.argmax(1) == y).sum().item()
        n          += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, n = 0, 0, 0
    all_preds, all_labels  = [], []
    for X, y in loader:
        X, y   = X.to(device), y.to(device)
        logits = model(X)
        loss   = criterion(logits, y)
        total_loss += loss.item() * len(y)
        preds       = logits.argmax(1)
        correct    += (preds == y).sum().item()
        n          += len(y)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
    return total_loss / n, correct / n, np.array(all_preds), np.array(all_labels)


def export_onnx(model, in_dim, output_dir, opset=13):
    model.eval()
    dummy  = torch.zeros(1, in_dim).to(model.parameters().__next__().device)
    path   = os.path.join(output_dir, "gesture_model.onnx")
    torch.onnx.export(
        model,
        dummy,
        path,
        input_names  = ["landmarks"],
        output_names = ["logits"],
        dynamic_axes = {"landmarks": {0: "batch"}, "logits": {0: "batch"}},
        opset_version = opset,
    )
    print(f"[INFO] ONNX model saved \u2192 {path}")
    return path

def save_metadata(label_to_idx, output_dir, cfg):
    meta = {
        "label_to_idx": label_to_idx,
        "idx_to_label": {v: k for k, v in label_to_idx.items()},
        "in_dim":        cfg["n_landmarks"] * cfg["coord_dim"],
        "num_classes":   len(label_to_idx),
        "aug_noise_std": cfg["aug_noise_std"],
    }
    path = os.path.join(output_dir, "metadata.json")
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[INFO] Metadata saved \u2192 {path}")
    return meta


def plot_history(history, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, title in zip(axes,
                               [("train_loss","val_loss"), ("train_acc","val_acc")],
                               ["Loss", "Accuracy"]):
        ax.plot(history[key[0]], label="Train")
        ax.plot(history[key[1]], label="Val")
        ax.set_title(title); ax.legend(); ax.set_xlabel("Epoch")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_curves.png"), dpi=150)
    plt.show()
    print(f"[INFO] Training curves saved.")


def plot_confusion_matrix(y_true, y_pred, idx_to_label, output_dir):
    labels = [idx_to_label[i] for i in sorted(idx_to_label)]
    cm = confusion_matrix(y_true, y_pred) - np.diag(np.diag(confusion_matrix(y_true, y_pred)))
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix — Test Set")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.show()


def main():
  
    download_base_path = kagglehub.dataset_download(CFG["kaggle_dataset"])

    data_root = download_base_path
    for entry in os.listdir(download_base_path):
        candidate = os.path.join(download_base_path, entry)
        if os.path.isdir(candidate) and "leapgestrecog" in entry.lower():
            data_root = candidate
            break
    print(f"[INFO] Dataset root: {data_root}")

    records = collect_image_paths(data_root, CFG["gesture_map"])
    print(f"[INFO] Total images found: {len(records)}")
    random.shuffle(records)

    X, y, label_to_idx = build_feature_matrix(records, CFG["gesture_map"])
    idx_to_label = {v: k for k, v in label_to_idx.items()}
    num_classes  = len(label_to_idx)
    in_dim       = X.shape[1]
    print(f"[INFO] Feature shape: {X.shape} | Classes: {num_classes}")
    print(f"[INFO] Class distribution: {Counter(y)}")

    sss = StratifiedShuffleSplit(n_splits=1, test_size=CFG["test_size"], random_state=CFG["seed"])
    train_val_idx, test_idx = next(sss.split(X, y))
    X_tv, y_tv = X[train_val_idx], y[train_val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=CFG["val_size"] / (1 - CFG["test_size"]),
                                   random_state=CFG["seed"])
    train_idx, val_idx = next(sss2.split(X_tv, y_tv))
    X_train, y_train = X_tv[train_idx], y_tv[train_idx]
    X_val,   y_val   = X_tv[val_idx],   y_tv[val_idx]
    print(f"[INFO] Split — Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    X_train, y_train = augment_dataset(
        X_train, y_train,
        copies      = CFG["aug_copies"],
        noise_std   = CFG["aug_noise_std"],
        perspective = CFG["aug_perspective"],
    )
    print(f"[INFO] After augmentation — Train: {len(X_train)}")

    sampler = make_weighted_sampler(y_train)
    train_ds  = GestureDataset(X_train, y_train)
    val_ds    = GestureDataset(X_val,   y_val)
    test_ds   = GestureDataset(X_test,  y_test)

    train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"],
                               sampler=sampler, num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=512, shuffle=False, num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=512, shuffle=False, num_workers=2)

    model     = GestureMLP(in_dim=in_dim, num_classes=num_classes).to(DEVICE)
    print(f"[INFO] Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(),
                                   lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=CFG["lr_factor"], patience=CFG["lr_patience"]
    )
    stopper   = EarlyStopping(patience=CFG["patience"])

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    for epoch in range(1, CFG["epochs"] + 1):
        t_loss, t_acc = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        v_loss, v_acc, _, _ = evaluate(model, val_loader, criterion, DEVICE)

        history["train_loss"].append(t_loss); history["val_loss"].append(v_loss)
        history["train_acc"].append(t_acc);   history["val_acc"].append(v_acc)

        scheduler.step(v_loss)
        stopper(v_loss, model)

        if epoch % 10 == 0 or stopper.stop:
            print(f"Epoch {epoch:3d} | "
                  f"Train Loss {t_loss:.4f} Acc {t_acc:.4f} | "
                  f"Val Loss {v_loss:.4f} Acc {v_acc:.4f} | "
                  f"LR {optimizer.param_groups[0]['lr']:.6f}")

        if stopper.stop:
            print(f"[INFO] Early stopping at epoch {epoch}.")
            break

    stopper.restore(model)

    _, test_acc, y_pred, y_true = evaluate(model, test_loader, criterion, DEVICE)
    print(f"\n[RESULT] Test Accuracy: {test_acc:.4f}")
    print(classification_report(y_true, y_pred,
                                  target_names=[idx_to_label[i] for i in range(num_classes)]))

    plot_history(history, CFG["output_dir"])
    plot_confusion_matrix(y_true, y_pred, idx_to_label, CFG["output_dir"])

    meta = save_metadata(label_to_idx, CFG["output_dir"], CFG)

    pt_path = os.path.join(CFG["output_dir"], "gesture_model.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "in_dim":           in_dim,
        "num_classes":      num_classes,
        "label_to_idx":     label_to_idx,
    }, pt_path)
    print(f"[INFO] PyTorch checkpoint → {pt_path}")

    if CFG["export_onnx"]:
        export_onnx(model, in_dim, CFG["output_dir"], CFG["onnx_opset"])

    print("\n[DONE] Training pipeline complete. "
          f"Artifacts in: {CFG['output_dir']}")
    return model, meta


if __name__ == "__main__":
    model, meta = main()

import os

output_dir = CFG["output_dir"]
onnx_file_path = os.path.join(output_dir, "gesture_model.onnx")

print(f"Contents of {output_dir}:")
for item in os.listdir(output_dir):
    print(f"- {item}")

if os.path.exists(onnx_file_path):
    print(f"\n[SUCCESS] The ONNX model '{os.path.basename(onnx_file_path)}' exists in {output_dir}.")
else:
    print(f"\n[WARNING] The ONNX model '{os.path.basename(onnx_file_path)}' was not found in {output_dir}.")