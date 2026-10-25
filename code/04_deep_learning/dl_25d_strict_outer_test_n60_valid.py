#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2.5D ResNet-18 / SimpleCNN  OF vs FD 分类（严格外层测试版）
====================================================
原始模型坍塌根因：25切片+注意力池化对n=60严重过拟合。
本脚本改为：从mask质心提取轴/冠/矢3正交切片→拼3通道→
  方案A: 冻结ResNet-18，只训练最后全连接层（防过拟合）
  方案B: 从头训练的4层SimpleCNN（对照基线）

严格验证设计：
  外层10折仅用于最终OOF评估；每个外层训练集内部再划分inner train/val。
  inner val只用于early stopping和best epoch选择，outer test只评估一次。

路径结构沿用原始代码：
  Excel:  private_workspace/clinical/ct.xlsx
  CT:     private_workspace/images/{OF|FD}/{ctname}/{ctname}original.nii.gz
  Mask:   private_workspace/images/{OF|FD}/{ctname}/{ctname}mask.nii.gz
  Extra fallback for po16 or other restored cases:
          private_workspace/images/valid/{ctname}/{ctname}original.nii.gz
          private_workspace/images/valid/{ctname}/{ctname}mask.nii.gz

输出保存在 OUT_DIR（默认同目录下的 dl_25d_output/）
"""

# ─────────────────────────────────────────────────────────────
# ★ 路径配置（与原代码一致，按需修改）
# ─────────────────────────────────────────────────────────────
FUSION_FILE  = r"private_workspace/clinical/ct.xlsx"
CT_BASE_DIR  = r"private_workspace/images"
OUT_DIR      = r"private_workspace/corrected_radiomics_v2/strict_dl_n60_valid_20260729"

CT_NAME_COL  = "ct_name"     # Excel里患者ID列
LABEL_COL    = "label"       # Excel里标签列（FD=1, OF=0）
# ─────────────────────────────────────────────────────────────

import os, sys, random, warnings, json, copy
import numpy as np
import pandas as pd
import cv2
import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights
from torchvision import transforms
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import (roc_auc_score, accuracy_score,
                             confusion_matrix, brier_score_loss)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# 超参数
# ─────────────────────────────────────────────────────────────
N_SPLITS     = 10
SEED         = 42
IMAGE_SIZE   = 224         # ResNet-18 标准输入尺寸
EPOCHS       = 50
PATIENCE     = 15
BATCH_SIZE   = 8
EXPECTED_N   = 60

# 两个学习率：frozen ResNet只训练FC，学习率可以大一些
LR_FROZEN    = 5e-3        # 方案A (frozen backbone)
LR_SIMPLE    = 1e-3        # 方案B (SimpleCNN)
WEIGHT_DECAY = 1e-4

# 骨窗窗位 (与原代码一致)
WL, WW = 300.0, 1000.0

# ImageNet归一化（注：原代码用了CBCT自定义均值，换成ImageNet与预训练权重一致）
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

set_seed(SEED)
print(f"Device: {device}")


# ─────────────────────────────────────────────────────────────
# 工具函数（与原代码相同）
# ─────────────────────────────────────────────────────────────

def windowing(img, wl=WL, ww=WW):
    lo, hi = wl - ww / 2.0, wl + ww / 2.0
    img = np.clip(img, lo, hi)
    return ((img - lo) / max(hi - lo, 1e-6)).astype(np.float32)


def find_mask_path(case_dir, ctname):
    """与原代码 find_mask_path_for_case 逻辑一致。"""
    if not os.path.isdir(case_dir):
        return None
    nii_files = [f for f in os.listdir(case_dir)
                 if f.lower().endswith(('.nii', '.nii.gz'))]
    if not nii_files:
        return None
    # 优先包含 'mask' 的文件
    mask_cands = [f for f in nii_files if 'mask' in f.lower()]
    if mask_cands:
        stricter = [f for f in mask_cands if ctname.lower() in f.lower()]
        chosen = stricter[0] if stricter else mask_cands[0]
        return os.path.join(case_dir, chosen)
    # 次选：不含 'original' 的文件
    non_orig = [f for f in nii_files if 'original' not in f.lower()]
    if non_orig:
        stricter = [f for f in non_orig if ctname.lower() in f.lower()]
        chosen = stricter[0] if stricter else non_orig[0]
        return os.path.join(case_dir, chosen)
    return None


def load_sitk_aligned(image_path, mask_path):
    """读取CT和mask，自动对齐spacing/size，返回 (ct_arr, mask_arr) 均为 (Z,Y,X)。"""
    ct_img   = sitk.ReadImage(image_path)
    mask_img = sitk.ReadImage(mask_path)
    # 若size/spacing/direction不一致，重采样mask到CT空间
    if (ct_img.GetSize() != mask_img.GetSize()
            or ct_img.GetSpacing() != mask_img.GetSpacing()
            or ct_img.GetDirection() != mask_img.GetDirection()):
        rs = sitk.ResampleImageFilter()
        rs.SetReferenceImage(ct_img)
        rs.SetInterpolator(sitk.sitkNearestNeighbor)
        mask_img = rs.Execute(mask_img)
    ct_arr   = sitk.GetArrayFromImage(ct_img).astype(np.float32)   # (Z,Y,X)
    mask_arr = sitk.GetArrayFromImage(mask_img).astype(np.uint8)
    # 兜底：维度仍不一致时截短
    if mask_arr.shape != ct_arr.shape:
        z = min(ct_arr.shape[0], mask_arr.shape[0])
        ct_arr   = ct_arr[:z]
        mask_arr = mask_arr[:z]
        if mask_arr.shape[1:] != ct_arr.shape[1:]:
            H, W = ct_arr.shape[1], ct_arr.shape[2]
            mask_arr = np.stack([
                cv2.resize(mask_arr[i].astype(np.uint8), (W, H),
                           interpolation=cv2.INTER_NEAREST)
                for i in range(mask_arr.shape[0])
            ])
    return ct_arr, mask_arr


def extract_25d(ct_arr, mask_arr, size=IMAGE_SIZE):
    """
    从mask质心提取轴/冠/矢3个正交切片，每张均做：
      骨窗窗化 → CLAHE → resize(size×size)
    返回 (3, size, size) float32，值域 [0,1]。
    """
    voxels = np.argwhere(mask_arr > 0)
    if len(voxels) == 0:
        cz, cy, cx = [s // 2 for s in ct_arr.shape]
    else:
        cz, cy, cx = voxels.mean(axis=0).astype(int)
    Z, Y, X = ct_arr.shape
    cz = int(np.clip(cz, 0, Z - 1))
    cy = int(np.clip(cy, 0, Y - 1))
    cx = int(np.clip(cx, 0, X - 1))

    def prep(raw_slice):
        s = windowing(raw_slice)                                        # [0,1]
        u8 = np.clip(s * 255, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        u8 = clahe.apply(u8)
        out = cv2.resize(u8, (size, size), interpolation=cv2.INTER_LINEAR)
        return out.astype(np.float32) / 255.0

    axial    = prep(ct_arr[cz, :, :])          # (Y, X)
    coronal  = prep(ct_arr[:, cy, :])          # (Z, X)
    sagittal = prep(ct_arr[:, :, cx])          # (Z, Y)

    return np.stack([axial, coronal, sagittal], axis=0)   # (3, size, size)


# ─────────────────────────────────────────────────────────────
# 数据加载：读Excel + 构建 ct_data dict
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("加载标签和CT数据")
print("="*60)

fusion_df = pd.read_excel(FUSION_FILE)
print(f"Excel行数: {len(fusion_df)}")

ct_data = {}   # {ctname: (image_path, mask_path, label)}
missing = []

for _, row in fusion_df.iterrows():
    ctname = str(row[CT_NAME_COL]).strip()
    label  = int(row[LABEL_COL])
    subdir = "OF" if label == 0 else "FD"

    # 先按原始路径规则
    image_path = os.path.join(CT_BASE_DIR, subdir, ctname, f"{ctname}original.nii.gz")
    mask_path  = os.path.join(CT_BASE_DIR, subdir, ctname, f"{ctname}mask.nii.gz")

    if not os.path.exists(image_path):
        # 兜底：不分OF/FD子目录
        image_path = os.path.join(CT_BASE_DIR, ctname, f"{ctname}original.nii.gz")

    if not os.path.exists(mask_path):
        case_dir   = os.path.dirname(image_path)
        mask_path  = find_mask_path(case_dir, ctname) or mask_path

    if not (os.path.exists(image_path) and os.path.exists(mask_path)):
        # Restored cases such as po16 may be stored under private_workspace/images/valid/<case_id>/.
        valid_image_path = os.path.join(CT_BASE_DIR, "valid", ctname, f"{ctname}original.nii.gz")
        valid_mask_path  = os.path.join(CT_BASE_DIR, "valid", ctname, f"{ctname}mask.nii.gz")
        if not os.path.exists(valid_mask_path):
            valid_mask_path = find_mask_path(os.path.dirname(valid_image_path), ctname) or valid_mask_path
        if os.path.exists(valid_image_path) and os.path.exists(valid_mask_path):
            image_path = valid_image_path
            mask_path = valid_mask_path

    if os.path.exists(image_path) and os.path.exists(mask_path):
        ct_data[ctname] = (image_path, mask_path, label)
    else:
        missing.append(ctname)

all_ctnames = np.array(list(ct_data.keys()))
all_labels  = np.array([ct_data[n][2] for n in all_ctnames], dtype=int)

print(f"成功找到: {len(ct_data)} 例  (FD={all_labels.sum()}, OF={(1-all_labels).sum()})")
if missing:
    print(f"⚠ 找不到文件（跳过）: {missing}")

case_manifest = pd.DataFrame({
    "patient_id": all_ctnames,
    "label": all_labels,
    "image_path": [ct_data[n][0] for n in all_ctnames],
    "mask_path": [ct_data[n][1] for n in all_ctnames],
})
case_manifest.to_csv(os.path.join(OUT_DIR, "case_manifest_strict_n60_valid.csv"), index=False)
print(f"病例manifest已保存: {os.path.join(OUT_DIR, 'case_manifest_strict_n60_valid.csv')}")

if len(ct_data) != EXPECTED_N:
    raise RuntimeError(f"本脚本要求严格n={EXPECTED_N}，但实际找到{len(ct_data)}例。missing={missing}")
if "po16" not in set(all_ctnames.astype(str)):
    raise RuntimeError("po16仍未进入DL数据集，请检查private_workspace/images/valid/po16路径。")

assert len(ct_data) >= 10, "有效病例不足10例，请检查路径配置"


# ─────────────────────────────────────────────────────────────
# 预加载所有2.5D切片（内存约 60×3×224×224×4B ≈ 36 MB，可接受）
# ─────────────────────────────────────────────────────────────
print("\n提取所有患者的2.5D正交切片...")
X_cache = {}   # {ctname: (3, 224, 224)}

for i, ctname in enumerate(all_ctnames):
    image_path, mask_path, _ = ct_data[ctname]
    try:
        ct_arr, mask_arr = load_sitk_aligned(image_path, mask_path)
        X_cache[ctname] = extract_25d(ct_arr, mask_arr, size=IMAGE_SIZE)
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  {i+1}/{len(all_ctnames)} done")
    except Exception as e:
        print(f"  ✗ {ctname}: {e}")
        X_cache[ctname] = np.zeros((3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

X_all = np.stack([X_cache[n] for n in all_ctnames], axis=0)  # (N,3,H,W)
y_all = all_labels.copy()
print(f"切片矩阵: {X_all.shape}, dtype={X_all.dtype}")


# ─────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────
NORMALIZE = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

class SliceDataset(Dataset):
    def __init__(self, X, y, augment=False):
        self.X       = torch.tensor(X, dtype=torch.float32)
        self.y       = torch.tensor(y, dtype=torch.long)
        self.augment = augment

    def __len__(self): return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx].clone()   # (3, H, W)
        if self.augment:
            # 水平/垂直翻转
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
            if random.random() < 0.3:
                x = torch.flip(x, dims=[1])
            # 小角度旋转（借助cv2，在numpy域操作）
            if random.random() < 0.5:
                angle = random.uniform(-15, 15)
                x_np  = x.numpy()
                h, w  = x_np.shape[1], x_np.shape[2]
                M     = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
                x_np  = np.stack([
                    cv2.warpAffine(x_np[c], M, (w, h),
                                   flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT_101)
                    for c in range(3)
                ])
                x = torch.tensor(x_np)
            # 轻微亮度/对比度抖动
            if random.random() < 0.4:
                x = torch.clamp(x * random.uniform(0.85, 1.15)
                                  + random.uniform(-0.05, 0.05), 0, 1)
        x = NORMALIZE(x)
        return x, self.y[idx]


# ─────────────────────────────────────────────────────────────
# 模型定义
# ─────────────────────────────────────────────────────────────

def make_frozen_resnet18():
    """
    ResNet-18（ImageNet预训练）：冻结所有卷积层，只训练FC层。
    可学习参数量: 512×2+2 = 1026（极小，防止过拟合）
    """
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for p in m.parameters():
        p.requires_grad_(False)          # 冻结全部
    m.fc = nn.Linear(m.fc.in_features, 2)  # 替换FC，默认requires_grad=True
    return m


def make_simple_cnn():
    """
    4层CNN，从头训练，作为对照基线。
    如果连这个也坍塌，说明2.5D切片本身信息不足。
    """
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.MaxPool2d(2),                                        # 112
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.MaxPool2d(2),                                        # 56
        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        nn.MaxPool2d(2),                                        # 28
        nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),                                # 1
        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(256, 2)
    )


# ─────────────────────────────────────────────────────────────
# 指标计算
# ─────────────────────────────────────────────────────────────

def compute_metrics(y_true, probs):
    auc   = roc_auc_score(y_true, probs)
    brier = brier_score_loss(y_true, probs)
    best_thr, best_youden = 0.5, -np.inf
    for t in np.linspace(0.05, 0.95, 91):
        yh = (probs >= t).astype(int)
        tp = ((yh==1)&(y_true==1)).sum()
        fp = ((yh==1)&(y_true==0)).sum()
        fn = ((yh==0)&(y_true==1)).sum()
        tn = ((yh==0)&(y_true==0)).sum()
        sens = tp/(tp+fn+1e-9)
        spec = tn/(tn+fp+1e-9)
        youden = sens + spec - 1
        if youden > best_youden:
            best_youden, best_thr = youden, t
    ypred = (probs >= best_thr).astype(int)
    cm    = confusion_matrix(y_true, ypred)
    sens  = cm[1,1]/(cm[1,0]+cm[1,1])
    spec  = cm[0,0]/(cm[0,0]+cm[0,1])
    acc   = accuracy_score(y_true, ypred)
    return dict(AUC=round(auc,3), Acc=round(acc,3),
                Sens=round(sens,3), Spec=round(spec,3),
                Brier=round(brier,3), Thr=round(best_thr,2))


def label_distribution(y):
    return f"OF={(y==0).sum()} FD={(y==1).sum()}"


def predict_probs(model, X, y):
    loader = DataLoader(SliceDataset(X, y, augment=False),
                        batch_size=BATCH_SIZE, shuffle=False)
    model.eval()
    probs_buf = []
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)
            out = model(xb)
            probs_buf.append(torch.softmax(out, 1)[:, 1].cpu().numpy())
    return np.concatenate(probs_buf)


# ─────────────────────────────────────────────────────────────
# 单折训练
# ─────────────────────────────────────────────────────────────

def train_fold(model, X_tr, y_tr, X_va, y_va, lr):
    model = model.to(device)

    # 类别权重（对抗类别不平衡）
    n1 = y_tr.sum(); n0 = len(y_tr) - n1
    w  = torch.tensor([n1/len(y_tr), n0/len(y_tr)], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=lr*0.01)

    tr_loader = DataLoader(SliceDataset(X_tr, y_tr, augment=True),
                           batch_size=BATCH_SIZE, shuffle=True,  drop_last=False)
    va_loader = DataLoader(SliceDataset(X_va, y_va, augment=False),
                           batch_size=BATCH_SIZE, shuffle=False)

    best_auc, best_state = -np.inf, None
    patience_cnt = 0
    tr_losses, va_losses, epoch_aucs = [], [], []

    for epoch in range(1, EPOCHS + 1):
        # ── train ──
        model.train()
        tr_loss = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward(); optimizer.step()
            tr_loss += loss.item()
        tr_losses.append(tr_loss / max(len(tr_loader), 1))

        # ── validate ──
        model.eval()
        va_loss, probs_buf = 0.0, []
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                va_loss += criterion(out, yb).item()
                probs_buf.append(torch.softmax(out, 1)[:, 1].cpu().numpy())
        va_losses.append(va_loss / max(len(va_loader), 1))
        probs = np.concatenate(probs_buf)

        try:
            ep_auc = roc_auc_score(y_va, probs)
        except Exception:
            ep_auc = 0.5
        epoch_aucs.append(ep_auc)

        scheduler.step()

        if ep_auc > best_auc:
            best_auc = ep_auc
            best_state = copy.deepcopy(model.state_dict())
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                break

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())
    return best_state, best_auc, tr_losses, va_losses, epoch_aucs


# ─────────────────────────────────────────────────────────────
# 主循环：严格外层10折CV + 内层验证集early stopping
# ─────────────────────────────────────────────────────────────

outer_skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
results_all = {}

for model_name, make_model, lr in [
    ('ResNet18_frozen', make_frozen_resnet18, LR_FROZEN),
    ('SimpleCNN',       make_simple_cnn,      LR_SIMPLE),
]:
    print(f"\n{'='*60}")
    print(f"模型: {model_name}  (lr={lr})")
    print("严格设计: outer test fold只用于最终评估，不参与early stopping/model selection")
    print('='*60)

    oof_probs   = np.zeros(len(y_all))
    oof_filled  = np.zeros(len(y_all), dtype=bool)
    fold_aucs   = []
    inner_aucs  = []
    all_tr_loss = []   # 只存outer fold 1的inner训练曲线用于绘图
    all_va_loss = []
    all_ep_auc  = []

    for fold, (outer_train_idx, outer_test_idx) in enumerate(
            outer_skf.split(X_all, y_all), 1):
        inner_splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=0.2, random_state=SEED + fold
        )
        rel_inner_train_idx, rel_inner_val_idx = next(
            inner_splitter.split(
                np.zeros(len(outer_train_idx)),
                y_all[outer_train_idx]
            )
        )
        inner_train_idx = outer_train_idx[rel_inner_train_idx]
        inner_val_idx   = outer_train_idx[rel_inner_val_idx]

        print(f"\n  Outer fold {fold}/{N_SPLITS}")
        print(f"    inner train: {len(inner_train_idx)} ({label_distribution(y_all[inner_train_idx])})")
        print(f"    inner val:   {len(inner_val_idx)} ({label_distribution(y_all[inner_val_idx])})")
        print(f"    outer test:  {len(outer_test_idx)} ({label_distribution(y_all[outer_test_idx])})")

        set_seed(SEED + fold)
        model = make_model()

        best_state, best_inner_auc, tr_l, va_l, ep_auc = train_fold(
            model,
            X_all[inner_train_idx], y_all[inner_train_idx],
            X_all[inner_val_idx],   y_all[inner_val_idx],
            lr=lr
        )

        model.load_state_dict(best_state)
        model = model.to(device)
        outer_probs = predict_probs(
            model,
            X_all[outer_test_idx],
            y_all[outer_test_idx]
        )

        outer_auc = roc_auc_score(y_all[outer_test_idx], outer_probs)
        fold_aucs.append(outer_auc)
        inner_aucs.append(best_inner_auc)
        oof_probs[outer_test_idx] = outer_probs
        oof_filled[outer_test_idx] = True

        if fold == 1:
            all_tr_loss = tr_l
            all_va_loss = va_l
            all_ep_auc  = ep_auc

        print(f"    best inner-val AUC: {best_inner_auc:.3f}")
        print(f"    outer-test AUC:     {outer_auc:.3f}")
        print(f"    outer-test prob range: [{outer_probs.min():.3f}, {outer_probs.max():.3f}]")

        n_unique = len(np.unique(outer_probs.round(3)))
        if n_unique <= 2:
            print(f"    ⚠ 警告: outer-test概率只有{n_unique}个不同值——模型可能仍在坍塌！")

    if not np.all(oof_filled):
        missing_idx = np.where(~oof_filled)[0]
        raise RuntimeError(f"OOF predictions missing for indices: {missing_idx.tolist()}")

    # ── 整体OOF指标：仅由outer-test预测组成 ──
    m = compute_metrics(y_all, oof_probs)
    results_all[model_name] = m

    print(f"\n  {'─'*40}")
    print(f"  {model_name} strict OOF: AUC={m['AUC']}  Acc={m['Acc']}  "
          f"Sens={m['Sens']}  Spec={m['Spec']}  Brier={m['Brier']}  Thr={m['Thr']}")
    print(f"  Outer-test fold AUCs: {[round(a,3) for a in fold_aucs]}")
    print(f"  Best inner-val AUCs:  {[round(a,3) for a in inner_aucs]}")
    print(f"  Prob分布: min={oof_probs.min():.4f} max={oof_probs.max():.4f} "
          f"std={oof_probs.std():.4f}")
    n_unique_oof = len(np.unique(oof_probs.round(3)))
    print(f"  unique概率值数(3位小数): {n_unique_oof}  "
          f"{'⚠ 仍在坍塌！' if n_unique_oof <= 5 else '✓ 概率分布正常'}")

    # 保存严格OOF CSV
    pd.DataFrame({
        'patient_id': all_ctnames,
        'y_true':     y_all,
        f'p_{model_name}': oof_probs
    }).to_csv(os.path.join(OUT_DIR, f'oof_strict_{model_name}.csv'), index=False)

    # ── 绘图 ──
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # (1) Outer fold 1: inner train/val loss & inner-val AUC曲线
    ax = axes[0]
    epochs_range = range(1, len(all_tr_loss) + 1)
    ax.plot(epochs_range, all_tr_loss, color='tomato',    label='Inner Train Loss')
    ax.plot(epochs_range, all_va_loss, color='steelblue', label='Inner Val Loss')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.set_title(f'{model_name}: Inner Loss Curve (Outer Fold 1)')
    ax.legend()
    ax2 = ax.twinx()
    ax2.plot(epochs_range, all_ep_auc, color='green', linestyle='--',
             alpha=0.7, label='Inner Val AUC')
    ax2.set_ylabel('AUC', color='green')
    ax2.tick_params(axis='y', labelcolor='green')
    ax2.legend(loc='upper right')

    # (2) Strict OOF概率分布
    ax = axes[1]
    ax.hist(oof_probs[y_all==0], bins=15, alpha=0.7, color='steelblue',
            label=f'OF(0) n={(y_all==0).sum()}')
    ax.hist(oof_probs[y_all==1], bins=15, alpha=0.7, color='tomato',
            label=f'FD(1) n={(y_all==1).sum()}')
    ax.axvline(m['Thr'], color='k', linestyle='--', label=f"Youden thr={m['Thr']}")
    ax.set_xlabel('Predicted P(FD)'); ax.set_ylabel('Count')
    ax.set_title(f'{model_name}: Strict OOF Prob Distribution\nAUC={m["AUC"]:.3f}  '
                 f'Sens={m["Sens"]:.3f}  Spec={m["Spec"]:.3f}')
    ax.legend(fontsize=8)

    # (3) 混淆矩阵（Youden阈值）
    ax = axes[2]
    ypred = (oof_probs >= m['Thr']).astype(int)
    cm    = confusion_matrix(y_all, ypred)
    im    = ax.imshow(cm, cmap='Blues')
    plt.colorbar(im, ax=ax)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha='center', va='center', fontsize=16, fontweight='bold')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['Pred OF', 'Pred FD'])
    ax.set_yticks([0, 1]); ax.set_yticklabels(['True OF', 'True FD'])
    ax.set_title(f'Confusion Matrix (Youden thr={m["Thr"]})\n'
                 f'Acc={m["Acc"]}  Brier={m["Brier"]}')

    plt.suptitle(f'{model_name} — strict nested 10-fold OOF (n={len(y_all)})',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, f'{model_name}_strict_results.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  图已保存: {fig_path}")


# ─────────────────────────────────────────────────────────────
# 汇总
# ─────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("Comparison-ready strict OOF summary:")
print(f"{'Model':<20} {'OOF AUC':>8} {'Accuracy':>9} {'Sensitivity':>12} "
      f"{'Specificity':>12} {'Brier':>8} {'Threshold':>10}")
print('-'*86)
for name, m in results_all.items():
    print(f"{name:<20} {m['AUC']:>8.3f} {m['Acc']:>9.3f} {m['Sens']:>12.3f} "
          f"{m['Spec']:>12.3f} {m['Brier']:>8.3f} {m['Thr']:>10.2f}")

# 保存JSON
with open(os.path.join(OUT_DIR, 'results_summary_strict.json'), 'w') as f:
    json.dump(results_all, f, indent=2)

print(f"\n全部严格外层测试输出已保存至: {OUT_DIR}")
print()
print("严格验证说明:")
print("  Outer test fold只用于最终OOF预测。")
print("  Inner validation set只用于early stopping和best epoch选择。")
print("  Accuracy/Sensitivity/Specificity使用最终OOF预测上的Youden阈值计算。")
