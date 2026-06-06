# -*- coding: utf-8 -*-
"""
Скрипт 05: Генерация исследовательских графиков.
Содержит код для построения EDA-диаграмм (баланс классов, распределения)
и кривых обучения (Loss/Dice) для всех моделей.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import BASE_DIR


def plot_eda_class_balance():
    """Круговая диаграмма соотношения классов (из Раздела 1)"""
    print("[INFO] Генерация диаграммы баланса классов...")
    # Твои высчитанные значения (можно подставить динамические, если нужно)
    percent_background = 97.7151
    percent_liver = 2.1648
    percent_tumor = 0.1201

    sizes = [percent_background, percent_liver, percent_tumor]
    labels = ['Фон', 'Печень', 'Опухоль']
    colors = ['#e0e0e0', '#66bb6a', '#ff7043']
    explode = (0, 0, 0.3)

    plt.figure(figsize=(9, 7), dpi=100)
    patches, texts, autotexts = plt.pie(
        sizes, explode=explode, labels=labels, colors=colors,
        autopct='%1.2f%%', startangle=90, pctdistance=0.85,
        textprops={'fontsize': 11, 'fontweight': 'bold'}
    )

    for autotext in autotexts:
        autotext.set_fontsize(9)

    plt.title('Соотношение объёмов классов в датасете LiTS', fontsize=15, pad=20)
    plt.legend(patches, labels, loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
    plt.axis('equal')
    plt.tight_layout()

    save_path = os.path.join(BASE_DIR, 'class_diagram.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f" -> Сохранено: {save_path}")
    plt.close()


def plot_training_curves():
    """Визуализация динамики обучения всех трех моделей (из Раздела 3)"""
    print("[INFO] Генерация графиков обучения (Loss / Dice)...")

    # 1. Данные Baseline (10%)
    epochs = list(range(1, 21))
    b10_loss = [0.5850, 0.4998, 0.4689, 0.4532, 0.4421, 0.4336, 0.4252, 0.4230, 0.4191, 0.4148, 0.4133, 0.4103, 0.4073,
                0.4076, 0.4042, 0.4038, 0.4020, 0.4009, 0.3990, 0.3977]
    b10_dice_l = [0.6878, 0.6727, 0.6311, 0.7396, 0.6634, 0.7931, 0.7628, 0.8096, 0.8126, 0.8305, 0.8103, 0.8081,
                  0.7815, 0.8365, 0.8354, 0.8035, 0.8272, 0.8316, 0.8354, 0.8486]
    b10_dice_t = [0.1538, 0.2700, 0.3089, 0.2791, 0.3050, 0.3040, 0.3001, 0.3918, 0.3835, 0.4096, 0.3613, 0.4031,
                  0.3826, 0.4458, 0.5035, 0.4364, 0.4427, 0.5105, 0.4792, 0.4727]

    # 2. Данные Baseline (100% - Fully Supervised)
    # ВАЖНО: В твоем коде массивы 100% совпадали с 10%. Я оставил твои массивы из кода (как в части 3),
    # но добавил комментарий. Обязательно вставь сюда реальные цифры 100% модели!
    b100_loss = [0.4808, 0.4085, 0.3978, 0.3928, 0.3907, 0.3879, 0.3865, 0.3857, 0.3841, 0.3838, 0.2200, 0.0593, 0.0495,
                 0.0478, 0.0372, 0.0350, 0.0332, 0.0328, 0.0317, 0.0318]
    b100_dice_l = [0.7944, 0.8156, 0.8622, 0.8645, 0.8470, 0.8852, 0.8922, 0.8824, 0.8809, 0.9017, 0.8560, 0.8835,
                   0.8699, 0.8727, 0.8893, 0.8913, 0.8931, 0.8895, 0.8896, 0.8925]
    b100_dice_t = [0.3549, 0.4528, 0.5379, 0.5398, 0.5334, 0.5720, 0.5734, 0.6028, 0.5804, 0.5677, 0.4187, 0.5343,
                   0.5580, 0.5251, 0.5471, 0.5799, 0.5639, 0.5150, 0.5497, 0.5334]

    # 3. Данные Mean Teacher
    epochs_mt = list(range(1, 31))
    mt_loss = [0.6067, 0.5155, 0.4782, 0.4559, 0.4411, 0.4329, 0.4276, 0.4220, 0.4169, 0.4117, 0.4109, 0.4080, 0.4059,
               0.4042, 0.4013, 0.3992, 0.4003, 0.3972, 0.3968, 0.3958, 0.3965, 0.3941, 0.3947, 0.3928, 0.3944, 0.3934,
               0.3912, 0.3914, 0.3916, 0.3872]
    mt_dice_l = [0.6654, 0.7090, 0.7421, 0.7715, 0.7911, 0.8055, 0.8197, 0.8266, 0.8409, 0.8434, 0.8491, 0.8461, 0.8562,
                 0.8615, 0.8619, 0.8692, 0.8681, 0.8739, 0.8700, 0.8745, 0.8773, 0.8769, 0.8779, 0.8744, 0.8716, 0.8711,
                 0.8835, 0.8837, 0.8878, 0.8737]
    mt_dice_t = [0.1729, 0.2711, 0.3048, 0.3350, 0.3296, 0.3709, 0.3819, 0.4167, 0.4351, 0.4454, 0.4401, 0.4580, 0.4872,
                 0.4861, 0.4800, 0.5161, 0.5076, 0.5179, 0.5111, 0.5200, 0.5255, 0.5381, 0.5585, 0.5374, 0.5054, 0.5213,
                 0.5420, 0.5578, 0.5453, 0.5349]

    experiments = [
        ("Baseline (10%)", epochs, b10_loss, b10_dice_l, b10_dice_t, 'figure_4_1_baseline.png'),
        ("Fully Supervised (100%)", epochs, b100_loss, b100_dice_l, b100_dice_t, 'figure_4_2_fullysup.png'),
        ("Mean Teacher (SSL)", epochs_mt, mt_loss, mt_dice_l, mt_dice_t, 'figure_4_3_mean_teacher.png')
    ]

    for name, ep, loss, dice_l, dice_t, filename in experiments:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Loss
        axes[0].plot(ep, loss, marker='o', color='blue', label='Train Loss')
        axes[0].set_xlabel('Эпоха')
        axes[0].set_ylabel('Loss')
        axes[0].set_title(f'Функция потерь ({name})')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        # Dice
        axes[1].plot(ep, dice_l, marker='s', color='green', label='Печень (Dice)')
        axes[1].plot(ep, dice_t, marker='^', color='red', label='Опухоль (Dice)')
        axes[1].set_xlabel('Эпоха')
        axes[1].set_ylabel('Dice')
        axes[1].set_title(f'Dice-коэффициент на валидации ({name})')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(BASE_DIR, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f" -> Сохранено: {save_path}")
        plt.close()


if __name__ == '__main__':
    plot_eda_class_balance()
    plot_training_curves()
    print("\n[INFO] Все исследовательские графики успешно сгенерированы!")
