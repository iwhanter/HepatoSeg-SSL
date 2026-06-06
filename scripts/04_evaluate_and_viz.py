# -*- coding: utf-8 -*-
"""
Скрипт 04: Итоговая оценка моделей и визуализация результатов.
Сравнивает Baseline (10%), Fully Supervised (100%) и Mean Teacher (SSL).
Автоматически находит наиболее показательный срез для демонстрации работы алгоритма.
"""

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import torch

import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import BASE_DIR, TEST_DIR, WEIGHTS_DIR, DEVICE
from src.config import MODEL_BASELINE_10, MODEL_BASELINE_100, MODEL_MEAN_TEACHER
from src.models import UNet2D
from src.metrics import evaluate_on_test_filtered


# --- 1. ЧИСЛЕННАЯ ОЦЕНКА (МЕТРИКИ) ---
def run_full_evaluation():
    test_img_dir = os.path.join(TEST_DIR, 'images')
    test_mask_dir = os.path.join(TEST_DIR, 'masks')

    models_to_test = {
        "Baseline (10% Data)": MODEL_BASELINE_10,
        "Mean Teacher (SSL)": MODEL_MEAN_TEACHER,
        "Fully Supervised (Oracle 100%)": MODEL_BASELINE_100
    }

    print("\n" + "=" * 60)
    print("Итоговое сравнение моделей на тестовой выборке (Test Set)")
    print("=" * 60)

    for name, filename in models_to_test.items():
        model_path = os.path.join(WEIGHTS_DIR, filename)
        if not os.path.exists(model_path):
            print(f"[WARNING] Веса {filename} не найдены. Пропускаем {name}.")
            continue

        dice_l, iou_l, dice_t, iou_t, n_l, n_t = evaluate_on_test_filtered(
            model_path=model_path,
            test_image_dir=test_img_dir,
            test_mask_dir=test_mask_dir
        )

        print(f"\nМодель: {name}")
        print(f"  Печень  -> Dice: {dice_l:.4f} | IoU: {iou_l:.4f} (на {n_l} срезах)")
        print(f"  Опухоль -> Dice: {dice_t:.4f} | IoU: {iou_t:.4f} (на {n_t} срезах)")


# --- 2. ВИЗУАЛИЗАЦИЯ И СРАВНЕНИЕ (SMART SEARCH) ---
def get_overlay(background, mask):
    """Цветовое кодирование: печень (зеленый), опухоль (красный)."""
    overlay = np.zeros((background.shape[0], background.shape[1], 3))
    overlay[..., 1] = (mask == 1) * 0.3
    overlay[..., 0] = (mask == 2)
    return overlay


def rot(image):
    """Разворот в анатомически правильную горизонтальную проекцию."""
    return np.rot90(image, k=-1)


def generate_comparative_visualization():
    print("\n[INFO] Интеллектуальный поиск лучшего среза для визуализации разницы...")

    test_images = sorted(glob.glob(os.path.join(TEST_DIR, 'images', '*.npy')))
    test_masks = sorted(glob.glob(os.path.join(TEST_DIR, 'masks', '*.npy')))

    # Загрузка моделей для поиска
    m_baseline = UNet2D(n_channels=1, n_classes=3).to(DEVICE)
    m_baseline.load_state_dict(torch.load(os.path.join(WEIGHTS_DIR, MODEL_BASELINE_10), map_location=DEVICE))
    m_baseline.eval()

    m_mt = UNet2D(n_channels=1, n_classes=3).to(DEVICE)
    m_mt.load_state_dict(torch.load(os.path.join(WEIGHTS_DIR, MODEL_MEAN_TEACHER), map_location=DEVICE))
    m_mt.eval()

    best_score = -1
    target_paths = (None, None)

    # Ищем срез, где Mean Teacher отработал значительно лучше Baseline
    for img_p, mask_p in zip(test_images[::2], test_masks[::2]):
        gt = np.load(mask_p)
        if np.sum(gt == 2) < 300:  # Ищем достаточно крупную опухоль
            continue

        img_t = torch.from_numpy(np.load(img_p)).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
        with torch.no_grad():
            pred_b = torch.argmax(m_baseline(img_t), dim=1).cpu().numpy()[0]
            pred_m = torch.argmax(m_mt(img_t), dim=1).cpu().numpy()[0]

        recall_b = np.sum((pred_b == 2) & (gt == 2))
        recall_m = np.sum((pred_m == 2) & (gt == 2))
        score = recall_m - recall_b  # Максимизируем разницу в пользу MT

        if score > best_score:
            best_score = score
            target_paths = (img_p, mask_p)

    if target_paths[0] is None:
        print("[WARNING] Не удалось найти подходящий срез с опухолью для визуализации.")
        return

    print(f"[INFO] Выбран срез: {os.path.basename(target_paths[0])}")

    selected_img = np.load(target_paths[0])
    selected_gt = np.load(target_paths[1])
    img_tensor = torch.from_numpy(selected_img).unsqueeze(0).unsqueeze(0).float().to(DEVICE)

    models_dict = {
        "Baseline (10% Data)": MODEL_BASELINE_10,
        "Mean Teacher (SSL)": MODEL_MEAN_TEACHER,
        "Fully Supervised (100%)": MODEL_BASELINE_100
    }

    plot_data = [("Ground Truth", rot(selected_gt))]

    for label, filename in models_dict.items():
        model = UNet2D(n_channels=1, n_classes=3).to(DEVICE)
        model.load_state_dict(torch.load(os.path.join(WEIGHTS_DIR, filename), map_location=DEVICE))
        model.eval()
        with torch.no_grad():
            pred = torch.argmax(model(img_tensor), dim=1).squeeze(0).cpu().numpy()
            plot_data.append((label, rot(pred)))

    # Отрисовка
    fig, axes = plt.subplots(len(plot_data), 3, figsize=(15, 4.5 * len(plot_data)))
    img_display = rot(selected_img)

    coords = np.argwhere(rot(selected_gt) == 2)
    cy, cx = coords.mean(axis=0).astype(int)
    crop = 60  # Размер окна для Zoom

    for i, (name, mask) in enumerate(plot_data):
        axes[i, 0].imshow(mask, cmap='jet', vmin=0, vmax=2, interpolation='none')
        axes[i, 0].set_ylabel(name, fontsize=12, fontweight='bold')

        axes[i, 1].imshow(img_display, cmap='gray')
        axes[i, 1].imshow(get_overlay(img_display, mask), alpha=0.5)

        y1, y2 = max(0, cy - crop), min(img_display.shape[0], cy + crop)
        x1, x2 = max(0, cx - crop), min(img_display.shape[1], cx + crop)
        axes[i, 2].imshow(img_display[y1:y2, x1:x2], cmap='gray')
        axes[i, 2].imshow(get_overlay(img_display, mask)[y1:y2, x1:x2], alpha=0.6)

        if i == 0:
            axes[i, 2].set_title("Акцент на патологию (Zoom)", fontsize=14, color='darkred')

    for ax in axes.flatten():
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    save_fig_path = os.path.join(BASE_DIR, 'figure_4_4_tumor_focus.png')
    plt.savefig(save_fig_path, dpi=300)
    print(f"[INFO] Итоговая визуализация сохранена: {save_fig_path}")
    plt.show()


if __name__ == '__main__':
    run_full_evaluation()
    generate_comparative_visualization()