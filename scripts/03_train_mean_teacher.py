# -*- coding: utf-8 -*-
"""
Скрипт 03: Полуавтоматическое обучение (Semi-Supervised Learning)
с использованием архитектуры Mean Teacher.
"""

import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from torch.utils.data import DataLoader

import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import BASE_DIR, TRAIN_DIR, VAL_DIR, DEVICE, WEIGHTS_DIR, MODEL_MEAN_TEACHER
from src.models import UNet2D
from src.dataset import create_fair_dataloaders, LiTS2DDataset, UnlabelledRawDataset
from src.losses import combined_loss


def update_teacher(teacher, student, decay=0.99):
    """Обновляет веса Teacher через экспоненциальное скользящее среднее (EMA)."""
    with torch.no_grad():
        for t_param, s_param in zip(teacher.parameters(), student.parameters()):
            t_param.data = decay * t_param.data + (1 - decay) * s_param.data


def rampup(epoch, max_epochs=10):
    """Плавное увеличение веса consistency loss (Gaussian ramp-up)."""
    if epoch < max_epochs:
        return np.exp(-5 * (1 - epoch / max_epochs) ** 2)
    return 1.0


def strong_augment(img):
    """Сильная аугментация (гауссов шум) для Student-модели."""
    return img + torch.randn_like(img) * 0.05


if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("ЗАПУСК ЭКСПЕРИМЕНТА: MEAN TEACHER (SSL)")
    print("=" * 50)

    train_img_dir = os.path.join(TRAIN_DIR, 'images')
    train_mask_dir = os.path.join(TRAIN_DIR, 'masks')

    # Изолируем 10% размеченных данных (те же самые, что в Baseline)
    labelled_loader, val_loader, labelled_files = create_fair_dataloaders(
        train_img_dir, train_mask_dir, train_fraction=0.1
    )

    labelled_images = {img for img, _ in labelled_files}
    all_train_images = set(glob.glob(os.path.join(train_img_dir, '*.npy')))

    # Остальные 90% отправляем в неразмеченный пул
    unlabelled_images = list(all_train_images - labelled_images)

    unlabelled_dataset = UnlabelledRawDataset(unlabelled_images)
    unlabelled_loader = DataLoader(unlabelled_dataset, batch_size=16, shuffle=True, num_workers=0, pin_memory=True)

    print(f"Размеченных батчей (Student): {len(labelled_loader)}")
    print(f"Неразмеченных батчей (Teacher/Student Cons): {len(unlabelled_loader)}")

    # Инициализация моделей
    student = UNet2D(n_channels=1, n_classes=3).to(DEVICE)
    teacher = UNet2D(n_channels=1, n_classes=3).to(DEVICE)
    teacher.load_state_dict(student.state_dict())  # Синхронизация стартовых весов

    optimizer = Adam(student.parameters(), lr=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    consistency_criterion = nn.MSELoss()

    num_epochs = 30
    best_score = 0.0
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    save_path_mt = os.path.join(WEIGHTS_DIR, MODEL_MEAN_TEACHER)

    for epoch in range(num_epochs):
        student.train()
        teacher.train()
        total_sup_loss, total_cons_loss = 0.0, 0.0

        sup_iter = iter(labelled_loader)
        unlab_iter = iter(unlabelled_loader)
        num_batches = min(len(labelled_loader), len(unlabelled_loader))

        progress_bar = tqdm(range(num_batches), desc=f'Epoch {epoch + 1}/{num_epochs} [Mean Teacher]')
        for step in progress_bar:
            # 1. Supervised Step (Обучение Студента на разметке)
            try:
                sup_imgs, sup_masks = next(sup_iter)
            except StopIteration:
                sup_iter = iter(labelled_loader)
                sup_imgs, sup_masks = next(sup_iter)

            sup_imgs, sup_masks = sup_imgs.to(DEVICE), sup_masks.to(DEVICE)
            optimizer.zero_grad()

            student_output = student(sup_imgs)
            sup_loss = combined_loss(student_output, sup_masks)

            # 2. Consistency Step (Согласование на неразмеченных данных)
            try:
                un_img = next(unlab_iter)
            except StopIteration:
                unlab_iter = iter(unlabelled_loader)
                un_img = next(unlab_iter)
            un_img = un_img.to(DEVICE)

            with torch.no_grad():
                teacher_output = teacher(un_img)
                teacher_prob = F.softmax(teacher_output, dim=1)

            strong_img = strong_augment(un_img)
            student_output_strong = student(strong_img)
            student_prob = F.softmax(student_output_strong, dim=1)

            cons_loss = consistency_criterion(student_prob, teacher_prob)
            lambda_cons = rampup(epoch, max_epochs=10) * 1.0

            # Комбинированный Loss
            total_loss = sup_loss + lambda_cons * cons_loss
            total_loss.backward()
            optimizer.step()

            # 3. EMA Step (Обновление Учителя)
            update_teacher(teacher, student)

            total_sup_loss += sup_loss.item() * sup_imgs.size(0)
            total_cons_loss += cons_loss.item() * un_img.size(0)

            progress_bar.set_postfix(
                {'Sup': f'{sup_loss.item():.3f}', 'Cons': f'{cons_loss.item():.3f}', 'λ': f'{lambda_cons:.3f}'})

        # --- ВАЛИДАЦИЯ УЧИТЕЛЯ (Teacher Evaluation) ---
        # В парадигме Mean Teacher именно Учитель показывает лучшее качество
        teacher.eval()
        dice_l_sum, dice_t_sum = 0.0, 0.0
        c_l, c_t = 0, 0

        with torch.no_grad():
            for imgs, masks in tqdm(val_loader, desc='Val Teacher', leave=False):
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                outputs = teacher(imgs)
                pred = torch.argmax(outputs, dim=1)

                for i in range(imgs.size(0)):
                    p, t = pred[i].cpu().numpy(), masks[i].cpu().numpy()
                    if np.any(t == 1):
                        inter = np.logical_and(p == 1, t == 1).sum()
                        union = (p == 1).sum() + (t == 1).sum()
                        if union > 0: dice_l_sum += 2 * inter / union
                        c_l += 1
                    if np.any(t == 2):
                        inter = np.logical_and(p == 2, t == 2).sum()
                        union = (p == 2).sum() + (t == 2).sum()
                        if union > 0: dice_t_sum += 2 * inter / union
                        c_t += 1

        d_liver = dice_l_sum / c_l if c_l > 0 else 0.0
        d_tumor = dice_t_sum / c_t if c_t > 0 else 0.0
        score = (d_liver * 0.3) + (d_tumor * 0.7)
        scheduler.step(d_tumor)

        print(f"[Epoch {epoch + 1}] Val Teacher Dice Liver={d_liver:.4f}, Dice Tumor={d_tumor:.4f}, Score={score:.4f}")

        if score > best_score:
            best_score = score
            torch.save(teacher.state_dict(), save_path_mt)
            print(f" -> Сохранена лучшая модель Учителя (Score={best_score:.4f})")