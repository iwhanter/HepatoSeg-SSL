# -*- coding: utf-8 -*-
"""
Глобальные конфигурации и константы проекта.
"""
import os
import torch

# --- Настройки путей ---
# Базовая директория (укажите ваш путь до датасета LiTS)
BASE_DIR = r"C:\LiTS"

# Пути к исходным данным NIfTI
VOL_PATH = os.path.join(BASE_DIR, 'volumes')
SEG_PATH = os.path.join(BASE_DIR, 'segmentations')

# Пути к обработанным 2D выборкам
TRAIN_DIR = os.path.join(BASE_DIR, 'train')
VAL_DIR = os.path.join(BASE_DIR, 'val')
TEST_DIR = os.path.join(BASE_DIR, 'test')

# Путь для сохранения весов моделей
WEIGHTS_DIR = os.path.join(BASE_DIR, 'weights')

# --- Настройки препроцессинга ---
# Диапазон HU (Hounsfield Units) для клиппинга
HU_MIN = -200
HU_MAX = 250

# Целевой размер изображений после ресемплинга
TARGET_SIZE = (256, 256)

# --- Настройки обучения ---
# Определение доступного вычислительного устройства
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Фиксированный random seed для воспроизводимости (Fair Dataloaders)
RANDOM_SEED = 42

# --- Имена файлов для сохранения весов ---
MODEL_BASELINE_10 = "best_baseline_10percent.pth"
MODEL_BASELINE_100 = "best_model_100percent.pth"
MODEL_MEAN_TEACHER = "best_mean_teacher_fixed2.pth"