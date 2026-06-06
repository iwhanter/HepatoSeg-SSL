# -*- coding: utf-8 -*-
"""
Модуль работы с данными.
Содержит классы датасетов (размеченные и неразмеченные) и функции
генерации загрузчиков (DataLoaders) с фиксацией случайного зерна.
"""

import os
import glob
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class LiTS2DDataset(Dataset):
    """
    Датасет для 2D-срезов LiTS (размеченные данные).
    Обеспечивает загрузку .npy файлов и базовую аугментацию (отражения).
    """

    def __init__(self, image_paths, mask_paths, augment=False):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.augment = augment

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = np.load(self.image_paths[idx]).astype(np.float32)
        mask = np.load(self.mask_paths[idx]).astype(np.int64)

        # Преобразование в тензоры PyTorch
        img = torch.from_numpy(img).unsqueeze(0)  # Формат: (C=1, H, W)
        mask = torch.from_numpy(mask).long()  # Формат: (H, W)

        # Пространственные аугментации для повышения обобщающей способности
        if self.augment:
            # Горизонтальное отражение
            if random.random() > 0.5:
                img = torch.flip(img, dims=[2])
                mask = torch.flip(mask, dims=[1])
            # Вертикальное отражение
            if random.random() > 0.5:
                img = torch.flip(img, dims=[1])
                mask = torch.flip(mask, dims=[0])

        return img, mask


class UnlabelledRawDataset(Dataset):
    """
    Датасет для неразмеченных 2D-срезов (используется в Mean Teacher).
    Возвращает только изображения без масок и без начальных аугментаций.
    """

    def __init__(self, image_paths):
        self.image_paths = image_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = np.load(self.image_paths[idx]).astype(np.float32)
        return torch.from_numpy(img).unsqueeze(0).float()


def create_fair_dataloaders(image_dir, mask_dir, batch_size=16, train_fraction=0.1, random_seed=42):
    """
    Методология формирования 'честных выборок'.
    Создаёт обучающий загрузчик на случайной доле срезов и полную валидацию.

    Аргументы:
        image_dir (str): Путь к директории с тренировочными изображениями.
        mask_dir (str): Путь к директории с тренировочными масками.
        batch_size (int): Размер батча.
        train_fraction (float): Доля данных для обучения (по умолчанию 10%).
        random_seed (int): Зерно генератора для гарантированной воспроизводимости.

    Возвращает:
        train_loader (DataLoader): Загрузчик для обучающей выборки.
        val_loader (DataLoader): Загрузчик для эталонной валидационной выборки.
        train_files (list): Список кортежей (image_path, mask_path), отобранных для обучения.
    """
    all_images = sorted(glob.glob(os.path.join(image_dir, '*.npy')))
    all_masks = sorted(glob.glob(os.path.join(mask_dir, '*.npy')))

    # Объединение и детерминированное перемешивание
    combined = list(zip(all_images, all_masks))
    random.seed(random_seed)
    random.shuffle(combined)

    # Выделение доли данных (fraction)
    n_train = int(len(combined) * train_fraction)
    train_files = combined[:n_train]

    # Защита от пустой выборки
    if n_train == 0:
        raise ValueError("Ошибка: Выделено 0 файлов для обучения. Проверьте пути к данным.")

    train_images, train_masks = zip(*train_files)

    # Инициализация Dataset и DataLoader для обучения (с аугментацией)
    train_dataset = LiTS2DDataset(list(train_images), list(train_masks), augment=True)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)

    # Поиск валидационной директории относительно тренировочной
    base_path = os.path.dirname(os.path.dirname(image_dir))
    val_images = sorted(glob.glob(os.path.join(base_path, 'val', 'images', '*.npy')))
    val_masks = sorted(glob.glob(os.path.join(base_path, 'val', 'masks', '*.npy')))

    # Валидационный датасет СТРОГО БЕЗ аугментаций для объективности
    val_dataset = LiTS2DDataset(val_images, val_masks, augment=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    print(f"[INFO] Эксперимент: {train_fraction * 100:.0f}% данных (Seed: {random_seed})")
    print(f"[INFO] Обучение: {len(train_dataset)} срезов (динамическая аугментация)")
    print(f"[INFO] Валидация: {len(val_dataset)} срезов (эталон, без аугментации)")

    return train_loader, val_loader, train_files