# -*- coding: utf-8 -*-
"""
Скрипт 02: Обучение Baseline (10%) и Fully Supervised (100%) моделей.
"""

import os
import glob
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch.amp as amp
from tqdm import tqdm
from torch.utils.data import DataLoader

import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import BASE_DIR, TRAIN_DIR, VAL_DIR, DEVICE, WEIGHTS_DIR, MODEL_BASELINE_10, MODEL_BASELINE_100
from src.models import UNet2D
from src.dataset import create_fair_dataloaders, LiTS2DDataset
from src.losses import combined_loss


def train_runner(train_loader, val_loader, model_save_name, num_epochs=20, desc_prefix="Baseline"):
    """Универсальная функция обучения с поддержкой Mixed Precision (AMP)."""
    model = UNet2D(n_channels=1, n_classes=3).to(DEVICE)
    optimizer = Adam(model.parameters(), lr=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    scaler = amp.GradScaler(DEVICE.type)

    best_score = 0.0
    save_path = os.path.join(WEIGHTS_DIR, model_save_name)
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    for epoch in range(num_epochs):
        # --- ТРЕНИРОВКА ---
        model.train()
        total_loss = 0.0
        for imgs, masks in tqdm(train_loader, desc=f'Epoch {epoch + 1} [Train {desc_prefix}]'):
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()

            with amp.autocast(DEVICE.type):
                outputs = model(imgs)
                loss = combined_loss(outputs, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * imgs.size(0)

        # --- ВАЛИДАЦИЯ ---
        model.eval()
        dice_l_sum, dice_t_sum = 0.0, 0.0
        c_l, c_t = 0, 0

        with torch.no_grad():
            for imgs, masks in tqdm(val_loader, desc=f'Epoch {epoch + 1} [Val {desc_prefix}]', leave=False):
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                with amp.autocast(DEVICE.type):
                    pred = torch.argmax(model(imgs), dim=1)

                for cl in [1, 2]:
                    true_c, pred_c = (masks == cl).float(), (pred == cl).float()
                    exists = (true_c.sum(dim=(1, 2)) > 0)
                    if exists.any():
                        inter = (pred_c[exists] * true_c[exists]).sum(dim=(1, 2))
                        union = pred_c[exists].sum(dim=(1, 2)) + true_c[exists].sum(dim=(1, 2))
                        d = (2 * inter) / (union + 1e-7)
                        if cl == 1:
                            dice_l_sum += d.sum().item()
                            c_l += exists.sum().item()
                        else:
                            dice_t_sum += d.sum().item()
                            c_t += exists.sum().item()

        d_liver = dice_l_sum / c_l if c_l > 0 else 0
        d_tumor = dice_t_sum / c_t if c_t > 0 else 0
        score = (d_liver * 0.3) + (d_tumor * 0.7)  # Взвешенная метрика с фокусом на опухоль
        scheduler.step(d_tumor)

        avg_loss = total_loss / len(train_loader.dataset)
        print(
            f"[{desc_prefix} - Epoch {epoch + 1}] Loss={avg_loss:.4f}, Dice Liver={d_liver:.4f}, Dice Tumor={d_tumor:.4f}")

        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), save_path)
            print(f" -> Сохранено: {model_save_name} (Weighted Score: {score:.4f})")


if __name__ == '__main__':
    train_img_path = os.path.join(TRAIN_DIR, 'images')
    train_msk_path = os.path.join(TRAIN_DIR, 'masks')

    # 1. Эксперимент: Baseline (10% данных)
    print("\n" + "=" * 50)
    print("ЗАПУСК ЭКСПЕРИМЕНТА: BASELINE (10% ДАННЫХ)")
    print("=" * 50)
    train_loader_10, val_loader, _ = create_fair_dataloaders(train_img_path, train_msk_path, train_fraction=0.1)
    train_runner(train_loader_10, val_loader, MODEL_BASELINE_10, num_epochs=20, desc_prefix="10%")

    # 2. Эксперимент: Fully Supervised Oracle (100% данных)
    print("\n" + "=" * 50)
    print("ЗАПУСК ЭКСПЕРИМЕНТА: FULLY SUPERVISED (100% ДАННЫХ)")
    print("=" * 50)
    all_train_images = sorted(glob.glob(os.path.join(train_img_path, '*.npy')))
    all_train_masks = sorted(glob.glob(os.path.join(train_msk_path, '*.npy')))

    full_train_dataset = LiTS2DDataset(all_train_images, all_train_masks, augment=True)
    train_loader_100 = DataLoader(full_train_dataset, batch_size=16, shuffle=True, num_workers=0, pin_memory=True)

    train_runner(train_loader_100, val_loader, MODEL_BASELINE_100, num_epochs=20, desc_prefix="100%")