# -*- coding: utf-8 -*-
"""
Модуль функций потерь.
Реализация комбинированной функции потерь для борьбы с экстремальным
дисбалансом классов в медицинских изображениях.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice Loss для многоклассовой сегментации.
    Оптимизирует метрику перекрытия между предсказанной маской и Ground Truth.
    """

    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        """
        Вычисление ошибки.
        Аргументы:
            pred (Tensor): Логиты модели, размерность (B, C, H, W)
            target (Tensor): Истинные метки, размерность (B, H, W)
        """
        pred_softmax = F.softmax(pred, dim=1)
        # One-hot кодирование целевых меток
        target_one_hot = F.one_hot(target, num_classes=pred.shape[1]).permute(0, 3, 1, 2).float()

        dims = (2, 3)  # Оси высоты и ширины
        intersection = torch.sum(pred_softmax * target_one_hot, dims)
        union = torch.sum(pred_softmax + target_one_hot, dims)

        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


def combined_loss(pred, target, ce_weight=0.3, dice_weight=0.7):
    """
    Комбинированная функция потерь: взвешенная CrossEntropy + DiceLoss.
    Веса классов: Фон (0.1), Печень (1.0), Опухоль (4.0).

    Аргументы:
        pred (Tensor): Предсказания модели (логиты).
        target (Tensor): Истинные маски.
        ce_weight (float): Вес для Cross-Entropy.
        dice_weight (float): Вес для Dice Loss.
    """
    # Штрафы за классы (повышенный фокус на опухоль)
    class_weights = torch.tensor([0.1, 1.0, 4.0]).to(pred.device)

    ce_loss = F.cross_entropy(pred, target, weight=class_weights)
    dice_loss = DiceLoss()(pred, target)

    return ce_weight * ce_loss + dice_weight * dice_loss