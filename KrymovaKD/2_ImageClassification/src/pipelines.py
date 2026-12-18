from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from .bow import BagOfWords
from .data import FolderDataLoader
from .extractors import FeatureExtractor
from .utils import ensure_dir, read_image
from .visualize import visualize_image_with_histogram

logger = logging.getLogger(__name__)

CLASSICAL_EXTRACTORS = ("sift", "orb")


def create_extractor(args) -> FeatureExtractor:
    """Создать извлекатель признаков по аргументам командной строки."""
    feature_layer = getattr(args, "feature_layer", None)
    if args.extractor in CLASSICAL_EXTRACTORS:
        if feature_layer:
            raise ValueError(
                f"Аргумент --feature-layer применим только к нейросетевым экстракторам, "
                f"а выбран '{args.extractor}'"
            )
        return FeatureExtractor.create(args.extractor)

    return FeatureExtractor.create(
        args.extractor,
        input_size=args.cnn_size,
        device=args.device,
        feature_layer=feature_layer,
    )


def _label_name(label: int, class_names: Sequence[str]) -> str:
    return class_names[label] if label < len(class_names) else f"класс_{label}"


def run_train(args) -> BagOfWords:
    """Обучение BoW: извлечение признаков, словарь K-means, гистограммы, классификатор."""
    logger.info("=== РЕЖИМ TRAIN ===")
    loader = FolderDataLoader(args.data_root, max_per_class=args.max_per_class)
    samples = loader.load("trainval")

    extractor = create_extractor(args)
    bow = BagOfWords(
        extractor,
        vocab_size=args.vocab_size,
        classifier_type=args.classifier,
        hist_norm=args.hist_norm,
        random_state=args.seed,
    )
    bow.class_names = list(loader.class_names)

    descriptors: List[np.ndarray] = []
    labels: List[int] = []
    log_every = max(1, len(samples) // 20)

    for index, (path, label) in enumerate(samples, start=1):
        try:
            image = read_image(path)
            image_descriptors = extractor.detect_and_compute(image)
        except Exception as exc:
            logger.warning("Изображение '%s' пропущено: %s", path, exc)
            continue

        if len(image_descriptors) == 0:
            continue

        descriptors.append(image_descriptors)
        labels.append(label)
        if index % log_every == 0 or index == len(samples):
            logger.info("Извлечение признаков: %d/%d", index, len(samples))

    if len(set(labels)) < 2:
        raise ValueError("Для классификации необходимо не менее двух классов")

    bow.build_vocabulary(descriptors, sample_size=args.vocab_sample_size)

    if bow.hist_norm == "tfidf":
        raw_histograms = [
            bow.compute_histogram(desc, apply_norm=False) for desc in descriptors
        ]
        bow.fit_tfidf(raw_histograms)

    histograms = [bow.compute_histogram(desc) for desc in descriptors]
    bow.train_classifier(histograms, labels, c_value=args.svm_c)

    bow.save_model(args.model_path)
    logger.info("Обучение завершено, модель сохранена в '%s'", args.model_path)
    return bow


def run_test(args) -> float:
    """Оценка точности обученной модели на тестовой выборке."""
    logger.info("=== РЕЖИМ TEST ===")
    bow = BagOfWords.load_model(args.model_path)

    loader = FolderDataLoader(args.data_root, max_per_class=args.max_per_class)
    samples = loader.load("test")

    y_true: List[int] = []
    y_pred: List[int] = []
    log_every = max(1, len(samples) // 20)

    for index, (path, label) in enumerate(samples, start=1):
        try:
            image = read_image(path)
        except Exception as exc:
            logger.warning("Изображение '%s' пропущено: %s", path, exc)
            continue

        histogram = bow.histogram_from_image(image)
        y_pred.append(bow.predict_histogram(histogram))
        y_true.append(label)
        if index % log_every == 0 or index == len(samples):
            logger.info("Тестирование: %d/%d", index, len(samples))

    if not y_true:
        raise ValueError("Ни одно тестовое изображение не удалось обработать")

    accuracy = float(accuracy_score(y_true, y_pred))
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred))
    correct = sum(int(t == p) for t, p in zip(y_true, y_pred))
    logger.info(
        "Точность на тестовой выборке (Accuracy): %.2f%% (%d верных из %d)",
        accuracy * 100,
        correct,
        len(y_true),
    )
    logger.info(
        "Сбалансированная точность (Balanced Accuracy): %.2f%%",
        balanced_acc * 100,
    )
    return accuracy


def run_predict(args) -> int:
    """Классификация одного изображения и сохранение визуализации с BoW-гистограммой."""
    logger.info("=== РЕЖИМ PREDICT ===")
    bow = BagOfWords.load_model(args.model_path)

    image = read_image(args.image)
    histogram = bow.histogram_from_image(image)
    predicted_label = bow.predict_histogram(histogram)
    predicted_name = _label_name(predicted_label, bow.class_names)
    logger.info("Предсказанный класс: %d (%s)", predicted_label, predicted_name)

    output_dir = ensure_dir(Path(args.output_dir))
    save_path = output_dir / f"{Path(args.image).stem}_prediction.png"
    visualize_image_with_histogram(
        image,
        histogram,
        predicted_label=predicted_name,
        save_path=str(save_path),
    )
    return predicted_label