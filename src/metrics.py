# -*- coding: utf-8 -*-
"""
Модуль вычисления метрик и оценки качества сегментации.
"""

import os
import glob
import numpy as np
import torch
import nibabel as nib
from tqdm import tqdm
from torch.utils.data import DataLoader

from src.models import UNet2D
from src.dataset import LiTS2DDataset
from src.config import DEVICE


def get_3d_stats(vol_list, seg_list):
    """
    Вычисляет статистику по оригинальным 3D-объёмам NIfTI:
    средний объём печени и опухоли (в вокселях).
    """
    n_cases = len(vol_list)
    liver_vols, tumor_vols = [], []
    cases_with_tumor = 0

    for vp, sp in zip(vol_list, seg_list):
        seg_data = nib.load(sp).get_fdata()
        liver = np.sum(seg_data == 1)
        tumor = np.sum(seg_data == 2)

        liver_vols.append(liver)
        tumor_vols.append(tumor)
        if tumor > 0:
            cases_with_tumor += 1

    return {
        'n_cases': n_cases,
        'mean_liver': np.mean(liver_vols),
        'std_liver': np.std(liver_vols),
        'mean_tumor': np.mean(tumor_vols),
        'std_tumor': np.std(tumor_vols),
        'cases_with_tumor': cases_with_tumor
    }


def evaluate_on_test_filtered(model_path, test_image_dir, test_mask_dir):
    """
    Оценивает модель на тестовой выборке.
    ВАЖНО: Метрики (Dice, IoU) вычисляются ТОЛЬКО на срезах, содержащих целевой класс,
    для предотвращения ложноположительного завышения результатов.
    """
    model = UNet2D(n_channels=1, n_classes=3).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    test_images = sorted(glob.glob(os.path.join(test_image_dir, '*.npy')))
    test_masks = sorted(glob.glob(os.path.join(test_mask_dir, '*.npy')))
    test_dataset = LiTS2DDataset(test_images, test_masks)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)

    dice_liver_sum, iou_liver_sum = 0.0, 0.0
    dice_tumor_sum, iou_tumor_sum = 0.0, 0.0
    count_liver_slices, count_tumor_slices = 0, 0

    with torch.no_grad():
        for imgs, masks in tqdm(test_loader, desc='Evaluation (Filtered)'):
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            outputs = model(imgs)
            pred = torch.argmax(outputs, dim=1)

            for i in range(imgs.size(0)):
                pred_mask = pred[i].cpu().numpy()
                true_mask = masks[i].cpu().numpy()

                # Оценка класса 1: Печень
                if np.any(true_mask == 1):
                    inter = np.logical_and(pred_mask == 1, true_mask == 1).sum()
                    union_dice = (pred_mask == 1).sum() + (true_mask == 1).sum()
                    union_iou = np.logical_or(pred_mask == 1, true_mask == 1).sum()

                    if union_dice > 0: dice_liver_sum += 2 * inter / union_dice
                    if union_iou > 0: iou_liver_sum += inter / union_iou
                    count_liver_slices += 1

                # Оценка класса 2: Опухоль
                if np.any(true_mask == 2):
                    inter = np.logical_and(pred_mask == 2, true_mask == 2).sum()
                    union_dice = (pred_mask == 2).sum() + (true_mask == 2).sum()
                    union_iou = np.logical_or(pred_mask == 2, true_mask == 2).sum()

                    if union_dice > 0: dice_tumor_sum += 2 * inter / union_dice
                    if union_iou > 0: iou_tumor_sum += inter / union_iou
                    count_tumor_slices += 1

    dice_liver = dice_liver_sum / count_liver_slices if count_liver_slices else 0.0
    iou_liver = iou_liver_sum / count_liver_slices if count_liver_slices else 0.0
    dice_tumor = dice_tumor_sum / count_tumor_slices if count_tumor_slices else 0.0
    iou_tumor = iou_tumor_sum / count_tumor_slices if count_tumor_slices else 0.0

    return dice_liver, iou_liver, dice_tumor, iou_tumor, count_liver_slices, count_tumor_slices