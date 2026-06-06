# -*- coding: utf-8 -*-
"""
Скрипт 01: Разведочный анализ данных (EDA) и Предобработка.
Выполняет конвертацию NIfTI -> 2D numpy, Hounsfield Unit клиппинг,
геометрический ресемплинг и Z-score нормализацию.
"""

import os
import glob
import numpy as np
import pandas as pd
import nibabel as nib
from tqdm import tqdm
from skimage.transform import resize

import sys

# Добавляем корень проекта в sys.path для корректных импортов
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import BASE_DIR, VOL_PATH, SEG_PATH, TARGET_SIZE, HU_MIN, HU_MAX


def extract_slices_to_npy(volume_files, seg_files, split_name):
    """Извлекает 2D-срезы из 3D-объёмов и сохраняет их в формате .npy."""
    os.makedirs(os.path.join(BASE_DIR, split_name, 'images'), exist_ok=True)
    os.makedirs(os.path.join(BASE_DIR, split_name, 'masks'), exist_ok=True)

    records = []
    for idx, (vol_path, seg_path) in enumerate(
            tqdm(zip(volume_files, seg_files), total=len(volume_files), desc=f'Extrating {split_name}')):
        vol = nib.load(vol_path).get_fdata().astype(np.float32)
        seg = nib.load(seg_path).get_fdata().astype(np.uint8)
        n_slices = vol.shape[2]
        case_name = os.path.basename(vol_path).replace('volume-', 'case_').replace('.nii', '')

        for sl in range(n_slices):
            img_slice = vol[:, :, sl]
            mask_slice = seg[:, :, sl]

            img_filename = f"{case_name}_slice_{sl:04d}.npy"
            mask_filename = f"{case_name}_slice_{sl:04d}.npy"
            img_path = os.path.join(BASE_DIR, split_name, 'images', img_filename)
            mask_path = os.path.join(BASE_DIR, split_name, 'masks', mask_filename)

            np.save(img_path, img_slice)
            np.save(mask_path, mask_slice)

            records.append({
                'split': split_name,
                'case_idx': idx,
                'slice_idx': sl,
                'image_path': img_path,
                'mask_path': mask_path,
                'has_liver': np.any(mask_slice == 1),
                'has_tumor': np.any(mask_slice == 2)
            })
    return pd.DataFrame(records)


def normalize_zscore(image):
    """Z-score нормализация изображения."""
    mean, std = np.mean(image), np.std(image)
    return image - mean if std == 0 else (image - mean) / std


def process_and_save_split(split_name):
    """HU Клиппинг, Ресемплинг до 256x256 и Нормализация."""
    images_dir = os.path.join(BASE_DIR, split_name, 'images')
    masks_dir = os.path.join(BASE_DIR, split_name, 'masks')
    image_files = glob.glob(os.path.join(images_dir, '*.npy'))

    for img_path in tqdm(image_files, desc=f'Processing {split_name}'):
        img = np.load(img_path)
        base_name = os.path.basename(img_path)
        mask_path = os.path.join(masks_dir, base_name)
        mask = np.load(mask_path)

        # 1. Клиппинг (Hounsfield Units)
        img_clipped = np.clip(img, HU_MIN, HU_MAX)

        # 2. Ресемплинг
        img_resized = resize(img_clipped, TARGET_SIZE, preserve_range=True, anti_aliasing=True).astype(np.float32)
        mask_resized = resize(mask, TARGET_SIZE, preserve_range=True, order=0).astype(np.uint8)

        # 3. Нормализация
        img_normalized = normalize_zscore(img_resized)

        np.save(img_path, img_normalized)
        np.save(mask_path, mask_resized)


if __name__ == '__main__':
    print("[INFO] Старт конвейера предобработки данных LiTS...")

    vol_files = sorted(glob.glob(os.path.join(VOL_PATH, 'volume-*.nii')))
    seg_files = sorted(glob.glob(os.path.join(SEG_PATH, 'segmentation-*.nii')))

    if not vol_files:
        print("[WARNING] NIfTI файлы не найдены. Убедитесь, что пути в config.py верны.")
        sys.exit(1)

    # Разбиение индексов, как в оригинальном исследовании
    train_end, val_end = 101, 116
    splits = {
        'train': (vol_files[:train_end], seg_files[:train_end]),
        'val': (vol_files[train_end:val_end], seg_files[train_end:val_end]),
        'test': (vol_files[val_end:], seg_files[val_end:])
    }

    df_list = []
    # Шаг 1: Экстракция
    for split_name, (v_files, s_files) in splits.items():
        df_list.append(extract_slices_to_npy(v_files, s_files, split_name))

    df_all = pd.concat(df_list, ignore_index=True)
    df_all.to_csv(os.path.join(BASE_DIR, 'metadata.csv'), index=False)
    print(f"[INFO] Экстракция завершена. Всего срезов: {len(df_all)}")

    # Шаг 2: Клиппинг и Нормализация
    for split_name in splits.keys():
        process_and_save_split(split_name)

    print("[INFO] Предобработка успешно завершена!")