# HepatoSeg-SSL: Semi-Supervised Liver Tumor Segmentation

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

Официальный репозиторий исследования (ВКР): **«Система определения патологий на медицинских изображениях с частичным привлечением учителя»**.
## Актуальность задачи
Сегментация печени и её патологических новообразований на данных компьютерной томографии является критически важной задачей для ранней диагностики, планирования хирургических вмешательств и оценки эффективности терапии. Несмотря на прогресс в области глубокого обучения, методы сегментации, требующие исключительно размеченных данных, ограничены высокой стоимостью и трудоемкостью процесса аннотирования медицинских изображений экспертами-радиолагами. Полуавтоматическое обучение (Semi-Supervised Learning) позволяет эффективно использовать неразмеченные данные, что делает разработку подобных систем ключевым вектором повышения доступности и качества медицинской диагностики.

В данном репозитории представлена реализация пайплайна семантической сегментации печени и опухолей на КТ-снимках. Для решения проблемы экстремального классового дисбаланса (опухоль занимает менее 0.05% объема) и дефицита медицинской разметки применен метод полуавтоматического обучения (Semi-Supervised Learning) с использованием архитектуры Mean Teacher.

## Содержание
- [Архитектура и методы](#архитектура-и-методы)
- [Набор данных (LiTS)](#набор-данных-lits)
- [Установка](#установка)
- [Структура проекта](#структура-проекта)
- [Воспроизведение экспериментов](#воспроизведение-экспериментов)
- [Результаты](#результаты)

## Архитектура и методы
*   **Предобработка:** Извлечение 2D-срезов из NIfTI, HU-клиппинг [-200, 250], Z-score нормализация, ресемплинг.
*   **Модель:** 2D U-Net со skip-connections и пакетной нормализацией.
*   **Оптимизация:** Комбинация Weighted Cross-Entropy (веса: фон 0.1, печень 1.0, опухоль 4.0) и многоклассового Dice Loss. Использование Automatic Mixed Precision (AMP).
*   **Semi-Supervised Learning:** Парадигма Teacher-Student. Модель-студент обучается на сильно аугментированных данных, веса учителя обновляются через экспоненциальное скользящее среднее (EMA, decay=0.99). Согласованность (consistency loss) достигается через MSE с применением функции ramp-up.

## Набор данных (LiTS)
В исследовании используется открытый датасет **Liver Tumor Segmentation Challenge (LiTS)**.

В связи с большим объемом исходных данных (десятки гигабайт 3D КТ-сканов), датасет не включен в данный репозиторий.

**Инструкция по подготовке данных:**
1.  Скачайте исходные данные NIfTI с официальной страницы [LiTS Challenge](https://www.kaggle.com/datasets/sarahelqersh/original-lits-dataset/data).
2.  Создайте директорию `data/` в корне проекта.
3.  Разместите распакованные файлы согласно следующей структуре:
    ```text
    HepatoSeg-SSL/
    ├── data/
    │   ├── volumes/          # Файлы вида volume-0.nii, volume-1.nii...
    │   └── segmentations/    # Файлы вида segmentation-0.nii, segmentation-1.nii...
    ```
    (Пути к данным настраиваются в файле `src/config.py`)

## Установка
Клонирование репозитория и установка необходимых зависимостей:

```bash
git clone https://github.com/YOUR_USERNAME/HepatoSeg-SSL.git
cd HepatoSeg-SSL
pip install -r requirements.txt
```

## Структура проекта
```text
HepatoSeg-SSL/
├── data/                      # Директория для КТ-снимков (не версионируется)
├── weights/                   # Директория для сохранения весов моделей (.pth файлы)
├── notebooks/                 # Jupyter-ноутбуки
│   └── VKR_research.ipynb     # Оригинальный файл исследования (ВКР)
├── src/                       # Исходный код модулей
│   ├── __init__.py
│   ├── config.py              # Глобальные пути и гиперпараметры
│   ├── dataset.py             # Dataloaders, аугментации, стратегии сэмплирования
│   ├── models.py              # Архитектура 2D U-Net
│   ├── losses.py              # Функции потерь (DiceLoss, combined_loss)
│   └── metrics.py             # Логика оценки качества и расчет 3D метрик
├── scripts/                   # Исполняемые скрипты пайплайна
│   ├── 01_eda_and_prep.py     # Статистический анализ и предобработка данных
│   ├── 02_train_baseline.py   # Обучение Baseline (10%) и Upper Bound (100%)
│   ├── 03_train_mean_teacher.py # Обучение Mean Teacher (SSL)
│   ├── 04_evaluate_and_viz.py # Финальная оценка и визуализация результатов
│   └── 05_research_graphs.py  # Генерация графиков для исследовательской части
├── README.md                  # Документация проекта
├── requirements.txt           # Список зависимостей
└── .gitignore                 # Исключения для системы контроля версий
```

## Воспроизведение экспериментов
Все этапы пайплайна запускаются в виде независимых скриптов из корневой директории проекта:

1.  **Предобработка и EDA:**
    ```bash
    python scripts/01_eda_and_prep.py
    ```
2.  **Обучение базовых моделей (Baseline/Full-Supervised):**
    ```bash
    python scripts/02_train_baseline.py
    ```
3.  **Обучение модели Mean Teacher (Semi-Supervised):**
    ```bash
    python scripts/03_train_mean_teacher.py
    ```
4.  **Валидация и визуализация:**
    ```bash
    python scripts/04_evaluate_and_viz.py
    ```
5.  **Генерация графиков метрик и функции потерь:**
    ```bash
    python scripts/05_research_graphs.py
    ```
## Google Colab

Данный проект изначально разрабатывался в среде **Google Colab**. В интерактивном ноутбуке можно ознакомиться с подробными этапами исследования, включая пошаговое выполнение кода и визуализацию результатов в каждой ячейке.

Интерактивная версия проекта доступна по ссылке: [HepatoSeg-SSL на Google Colab](https://colab.research.google.com/drive/1YdD6EH01nR01PW0npJocf3zOBM0Gvbi6?usp=sharing)

## Результаты

В таблице ниже представлены количественные показатели качества сегментации (Dice Score) для различных сценариев обучения.

| Эксперимент | Dice (Печень) | Dice (Опухоль) |
| :--- | :---: | :---: |
| Baseline (10% данных) | 0.8267 | 0.4097 |
| Mean Teacher (10% + 90%) | 0.8749 | 0.4549 |
| Fully Supervised (100% данных) | 0.8748 | 0.4949 |

Применение метода Mean Teacher позволяет существенно повысить точность сегментации в условиях дефицита размеченных данных. В частности, точность сегментации печени при использовании всего 10% разметки и 90% неразмеченных данных практически достигает показателей модели, обученной на 100% размеченном датасете.

### Визуализация результатов

Ниже представлено качественное сравнение результатов сегментации на КТ-снимке с акцентом на опухолевое новообразование (Zoom).

![Сравнение результатов сегментации](https://private-us-east-1.manuscdn.com/sessionFile/z37HCEj6dUAfLHw0kM5kJA/sandbox/7TnpA2mCoW9Nlk7eH4pqwr-images_1780746801080_na1fn_L2hvbWUvdWJ1bnR1L3VwbG9hZC9maWd1cmVfNF80X3R1bW9yX2ZvY3Vz.webp?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9wcml2YXRlLXVzLWVhc3QtMS5tYW51c2Nkbi5jb20vc2Vzc2lvbkZpbGUvejM3SENFajZkVUFmTEh3MGtNNWtKQS9zYW5kYm94LzdUbnBBMm1Db1c5TmxrN2VINHBxd3ItaW1hZ2VzXzE3ODA3NDY4MDEwODBfbmExZm5fTDJodmJXVXZkV0oxYm5SMUwzVndiRzloWkM5bWFXZDFjbVZmTkY4MFgzUjFiVzl5WDJadlkzVnoud2VicCIsIkNvbmRpdGlvbiI6eyJEYXRlTGVzc1RoYW4iOnsiQVdTOkVwb2NoVGltZSI6MTc5ODc2MTYwMH19fV19&Key-Pair-Id=K2HSFNDJXOU9YS&Signature=b29h6WiXbwHMOA4c-zH~mMBKks4DmMcEtMUSigRNWojIn-s0C8jfswsCBlFHyhva3cTH1tSKnNHxkcqQTI6P5zWkMkN9kLHMyRpi~7GlsQx4GeI1iluXlS5lI82ACIfvgNispOzPwedN8ulovAQkc3jFIEqH2gU9p8t0qSUWDmya38tsX9WhhRwARhuPkxt31TqZc~6BUd2bsHREgE~0sS8eEirXqyPIUfXJJQau5YopncTTUHh58rPHO17r6nm1MsLz5qoIriWdRYucVSiXQq2VuEhrVIt5Oj80xLFqmfWFOc1k0OoZEl5tHL4ayb8sXe-ep7fkrUp6d-hlIB24Sg__)

*Рис. 1. Сравнение предсказаний моделей: GT (истинная разметка), Baseline (10% данных), Mean Teacher (предложенный метод) и Fully Supervised (100% данных).*

---
*Работа выполнена в качестве выпускной квалификационной работы.*
