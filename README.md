\# HepatoSeg-SSL: Semi-Supervised Liver Tumor Segmentation



Официальный репозиторий исследования: \*\*«Система определения патологий на медицинских изображениях с частичным привлечением учителя»\*\*.



В данном репозитории представлена реализация пайплайна семантической сегментации печени и опухолей на КТ-снимках. Для решения проблемы экстремального классового дисбаланса (опухоль занимает менее 0.05% объема) и дефицита медицинской разметки применен метод полуавтоматического обучения (Semi-Supervised Learning) с использованием архитектуры Mean Teacher.



\## Содержание

\- \[Архитектура и методы](#архитектура-и-методы)

\- \[Набор данных (LiTS)](#набор-данных-lits)

\- \[Установка](#установка)

\- \[Структура проекта](#структура-проекта)

\- \[Воспроизведение экспериментов](#воспроизведение-экспериментов)

\- \[Результаты](#результаты)



\## Архитектура и методы

\*   \*\*Предобработка:\*\* Извлечение 2D-срезов из NIfTI, HU-клиппинг \[-200, 250], Z-score нормализация, ресемплинг.

\*   \*\*Модель:\*\* 2D U-Net со skip-connections и пакетной нормализацией.

\*   \*\*Оптимизация:\*\* Комбинация Weighted Cross-Entropy (веса: фон 0.1, печень 1.0, опухоль 4.0) и многоклассового Dice Loss. Использование Automatic Mixed Precision (AMP).

\*   \*\*Semi-Supervised Learning:\*\* Парадигма Teacher-Student. Модель-студент обучается на сильно аугментированных данных, веса учителя обновляются через экспоненциальное скользящее среднее (EMA, decay=0.99). Согласованность (consistency loss) достигается через MSE с применением функции ramp-up.



\## Набор данных (LiTS)

В исследовании используется открытый датасет \*\*Liver Tumor Segmentation Challenge (LiTS)\*\*.



В связи с большим объемом исходных данных (десятки гигабайт 3D КТ-сканов), датасет не включен в данный репозиторий.



\*\*Инструкция по подготовке данных:\*\*

1\.  Скачайте исходные данные NIfTI со страницы kaggle \[LiTS Challenge](https://www.kaggle.com/datasets/sarahelqersh/original-lits-dataset?select=masks).

2\.  Создайте директорию `data/` в корне проекта.

3\.  Разместите распакованные файлы согласно следующей структуре:

&#x20;   ```text

&#x20;   HepatoSeg-SSL/

&#x20;   ├── data/

&#x20;   │   ├── volumes/          # Файлы вида volume-0.nii, volume-1.nii...

&#x20;   │   └── segmentations/    # Файлы вида segmentation-0.nii, segmentation-1.nii...

&#x20;   ```

&#x20;   (Пути к данным настраиваются в файле `src/config.py`)



\## Установка

Клонирование репозитория и установка необходимых зависимостей:



```bash

git clone https://github.com/YOUR\_USERNAME/HepatoSeg-SSL.git

cd HepatoSeg-SSL

pip install -r requirements.txt

```



\## Структура проекта

```text

HepatoSeg-SSL/

├── data/                      # Директория для КТ-снимков (не версионируется)

├── weights/                   # Директория для сохранения весов моделей (.pth файлы)

├── notebooks/                 # Jupyter-ноутбуки

│   └── VKR\_research.ipynb     # Оригинальный файл исследования (ВКР)

├── src/                       # Исходный код модулей

│   ├── \_\_init\_\_.py

│   ├── config.py              # Глобальные пути и гиперпараметры

│   ├── dataset.py             # Dataloaders, аугментации, стратегии сэмплирования

│   ├── models.py              # Архитектура 2D U-Net

│   ├── losses.py              # Функции потерь (DiceLoss, combined\_loss)

│   └── metrics.py             # Логика оценки качества и расчет 3D метрик

├── scripts/                   # Исполняемые скрипты пайплайна

│   ├── 01\_eda\_and\_prep.py     # Статистический анализ и предобработка данных

│   ├── 02\_train\_baseline.py   # Обучение Baseline (10%) и Upper Bound (100%)

│   ├── 03\_train\_mean\_teacher.py # Обучение Mean Teacher (SSL)

│   ├── 04\_evaluate\_and\_viz.py # Финальная оценка и визуализация результатов

│   └── 05\_research\_graphs.py  # Генерация графиков для исследовательской части

├── README.md                  # Документация проекта

├── requirements.txt           # Список зависимостей

└── .gitignore                 # Исключения для системы контроля версий

```



\## Воспроизведение экспериментов

Все этапы пайплайна запускаются в виде независимых скриптов из корневой директории проекта:



1\.  \*\*Предобработка и EDA:\*\*

&#x20;   ```bash

&#x20;   python scripts/01\_eda\_and\_prep.py

&#x20;   ```

2\.  \*\*Обучение базовых моделей (Baseline/Full-Supervised):\*\*

&#x20;   ```bash

&#x20;   python scripts/02\_train\_baseline.py

&#x20;   ```

3\.  \*\*Обучение модели Mean Teacher (Semi-Supervised):\*\*

&#x20;   ```bash

&#x20;   python scripts/03\_train\_mean\_teacher.py

&#x20;   ```

4\.  \*\*Валидация и визуализация:\*\*

&#x20;   ```bash

&#x20;   python scripts/04\_evaluate\_and\_viz.py

&#x20;   ```

5\.  \*\*Генерация графиков метрик и функции потерь:\*\*

&#x20;   ```bash

&#x20;   python scripts/05\_research\_graphs.py

&#x20;   ```



\## Результаты



В таблице ниже представлены количественные показатели качества сегментации (Dice Score) для различных сценариев обучения.



| Эксперимент | Dice (Печень) | Dice (Опухоль) |

| :--- | :---: | :---: |

| Baseline (10% данных) | 0.8267 | 0.4097 |

| Mean Teacher (10% + 90%) | 0.8749 | 0.4549 |

| Fully Supervised (100% данных) | 0.8748 | 0.4949 |



Применение метода Mean Teacher позволяет существенно повысить точность сегментации в условиях дефицита размеченных данных. В частности, точность сегментации печени при использовании всего 10% разметки и 90% неразмеченных данных практически достигает показателей модели, обученной на 100% размеченном датасете.



\### Визуализация результатов



Ниже представлено качественное сравнение результатов сегментации на КТ-снимке с акцентом на опухолевое новообразование (Zoom).



!\[Сравнение результатов сегментации](https://private-us-east-1.manuscdn.com/sessionFile/z37HCEj6dUAfLHw0kM5kJA/sandbox/7TnpA2mCoW9Nlk7eH4pqwr-images\_1780746801080\_na1fn\_L2hvbWUvdWJ1bnR1L3VwbG9hZC9maWd1cmVfNF80X3R1bW9yX2ZvY3Vz.webp?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9wcml2YXRlLXVzLWVhc3QtMS5tYW51c2Nkbi5jb20vc2Vzc2lvbkZpbGUvejM3SENFajZkVUFmTEh3MGtNNWtKQS9zYW5kYm94LzdUbnBBMm1Db1c5TmxrN2VINHBxd3ItaW1hZ2VzXzE3ODA3NDY4MDEwODBfbmExZm5fTDJodmJXVXZkV0oxYm5SMUwzVndiRzloWkM5bWFXZDFjbVZmTkY4MFgzUjFiVzl5WDJadlkzVnoud2VicCIsIkNvbmRpdGlvbiI6eyJEYXRlTGVzc1RoYW4iOnsiQVdTOkVwb2NoVGltZSI6MTc5ODc2MTYwMH19fV19\&Key-Pair-Id=K2HSFNDJXOU9YS\&Signature=b29h6WiXbwHMOA4c-zH\~mMBKks4DmMcEtMUSigRNWojIn-s0C8jfswsCBlFHyhva3cTH1tSKnNHxkcqQTI6P5zWkMkN9kLHMyRpi\~7GlsQx4GeI1iluXlS5lI82ACIfvgNispOzPwedN8ulovAQkc3jFIEqH2gU9p8t0qSUWDmya38tsX9WhhRwARhuPkxt31TqZc\~6BUd2bsHREgE\~0sS8eEirXqyPIUfXJJQau5YopncTTUHh58rPHO17r6nm1MsLz5qoIriWdRYucVSiXQq2VuEhrVIt5Oj80xLFqmfWFOc1k0OoZEl5tHL4ayb8sXe-ep7fkrUp6d-hlIB24Sg\_\_)



\*Рис. 1. Сравнение предсказаний моделей: GT (истинная разметка), Baseline (10% данных), Mean Teacher (предложенный метод) и Fully Supervised (100% данных).\*



\---

\*Работа выполнена в качестве выпускной квалификационной работы.\*



