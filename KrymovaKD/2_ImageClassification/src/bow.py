from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from .extractors import FeatureExtractor

logger = logging.getLogger(__name__)

SUPPORTED_CLASSIFIERS = ("svm", "rf", "knn")
SUPPORTED_NORMS = ("l1", "l2", "none", "tfidf")
MODEL_FORMAT = "bow-model-v1"


class BagOfWords:
    """Модель BoW: словарь визуальных слов (K-means) + классификатор поверх гистограмм."""

    def __init__(
        self,
        extractor: FeatureExtractor,
        vocab_size: int = 200,
        classifier_type: str = "svm",
        hist_norm: str = "tfidf",
        random_state: int = 42,
    ) -> None:
        if vocab_size < 2:
            raise ValueError("vocab_size должен быть не меньше 2")
        if classifier_type not in SUPPORTED_CLASSIFIERS:
            raise ValueError(
                f"Неизвестный классификатор: '{classifier_type}'. Доступно: {SUPPORTED_CLASSIFIERS}"
            )
        if hist_norm not in SUPPORTED_NORMS:
            raise ValueError(
                f"Неизвестная нормировка: '{hist_norm}'. Доступно: {SUPPORTED_NORMS}"
            )

        self.extractor = extractor
        self.vocab_size = int(vocab_size)
        self.classifier_type = classifier_type
        self.hist_norm = hist_norm
        self.random_state = int(random_state)

        self.kmeans: Optional[MiniBatchKMeans] = None
        self.classifier: Optional[Any] = None
        self.class_names: List[str] = []
        self.idf_weights: Optional[np.ndarray] = None

    def build_vocabulary(
        self, descriptors_list: Sequence[np.ndarray], sample_size: int = 0
    ) -> None:
        """Построить словарь визуальных слов кластеризацией MiniBatchKMeans."""
        non_empty = [
            np.asarray(d, dtype=np.float32) for d in descriptors_list if len(d) > 0
        ]
        if not non_empty:
            raise ValueError("Не извлечено ни одного дескриптора")

        all_descriptors = np.vstack(non_empty)
        total = all_descriptors.shape[0]
        logger.info(
            "Всего дескрипторов для словаря: %d (размерность %d)",
            total,
            all_descriptors.shape[1],
        )

        if sample_size and total > sample_size:
            rng = np.random.default_rng(self.random_state)
            all_descriptors = all_descriptors[
                rng.choice(total, size=sample_size, replace=False)
            ]
            logger.info("Случайная подвыборка для словаря: %d дескрипторов", sample_size)

        if all_descriptors.shape[0] < self.vocab_size:
            logger.warning(
                "Дескрипторов (%d) меньше размера словаря (%d) — словарь уменьшен",
                all_descriptors.shape[0],
                self.vocab_size,
            )
            self.vocab_size = max(2, all_descriptors.shape[0])

        batch_size = int(min(1024, all_descriptors.shape[0]))
        self.kmeans = MiniBatchKMeans(
            n_clusters=self.vocab_size,
            batch_size=batch_size,
            init_size=min(3 * batch_size, all_descriptors.shape[0]),
            n_init=3,
            max_iter=200,
            random_state=self.random_state,
        )
        logger.info("Кластеризация K-means: %d кластеров...", self.vocab_size)
        self.kmeans.fit(all_descriptors)
        self.idf_weights = None
        logger.info(
            "Словарь построен: %d слов (инерция %.1f)",
            self.vocab_size,
            float(self.kmeans.inertia_),
        )

    def fit_tfidf(self, raw_histograms: Sequence[np.ndarray]) -> None:
        """Вычислить веса IDF по ненормированным гистограммам обучающей выборки."""
        if not raw_histograms:
            self.idf_weights = None
            return
        matrix = np.vstack([np.asarray(h, dtype=np.float32) for h in raw_histograms])
        num_docs = float(matrix.shape[0])
        doc_freq = np.sum(matrix > 0, axis=0).astype(np.float32)
        self.idf_weights = (
            np.log((num_docs + 1.0) / (doc_freq + 1.0)) + 1.0
        ).astype(np.float32)
        logger.info("Вычислены веса TF-IDF для %d визуальных слов", self.vocab_size)

    def compute_histogram(
        self, descriptors: np.ndarray, apply_norm: bool = True
    ) -> np.ndarray:
        """Построить BoW-гистограмму для матрицы дескрипторов (N, D)."""
        self._check_vocabulary()
        descriptors = np.asarray(descriptors, dtype=np.float32)
        if descriptors.size == 0:
            return np.zeros(self.vocab_size, dtype=np.float32)

        words = self.kmeans.predict(descriptors) # ищем индекс ближ центроида
        histogram = np.bincount(words, minlength=self.vocab_size).astype(np.float32) #быстрый счётчик: сколько раз встретилось каждое целое число от 0 до K-1
        return self._normalize(histogram) if apply_norm else histogram

    def histogram_from_image(
        self, image: np.ndarray, apply_norm: bool = True
    ) -> np.ndarray:
        """Извлечь дескрипторы изображения и вернуть его BoW-гистограмму."""
        return self.compute_histogram(
            self.extractor.detect_and_compute(image), apply_norm=apply_norm
        )

    def _normalize(self, histogram: np.ndarray) -> np.ndarray:
        """Нормировка гистограммы: 'l1', 'l2', 'tfidf' (TF-IDF + L2) или 'none'."""
        hist = np.asarray(histogram, dtype=np.float32)
        if self.hist_norm == "l1":
            total = float(hist.sum())
            return hist / total if total > 0 else hist
        if self.hist_norm == "l2":
            norm = float(np.linalg.norm(hist))
            return hist / norm if norm > 0 else hist
        if self.hist_norm == "tfidf":
            total = float(hist.sum())
            tf = hist / total if total > 0 else hist
            weighted = tf * self.idf_weights if self.idf_weights is not None else tf
            norm = float(np.linalg.norm(weighted))
            return weighted / norm if norm > 0 else weighted
        return hist

    def train_classifier(
        self,
        histograms: Sequence[np.ndarray],
        labels: Sequence[int],
        c_value: float = 10.0,
    ) -> float:
        """Обучить классификатор на BoW-гистограммах и вернуть точность на обучении."""
        self._check_vocabulary()
        x = np.vstack([np.asarray(h, dtype=np.float32) for h in histograms])
        y = np.asarray(labels)
        if len(x) != len(y) or len(x) == 0:
            raise ValueError("Некорректные данные для обучения классификатора")

        self.classifier = self._make_classifier(c_value=c_value)
        logger.info(
            "Обучение классификатора '%s': %d объектов, %d признаков...",
            self.classifier_type,
            *x.shape,
        )
        self.classifier.fit(x, y) # запуск обучения
        train_accuracy = float(self.classifier.score(x, y))
        logger.info("Точность на обучающей выборке: %.2f%%", train_accuracy * 100)
        return train_accuracy

    def _make_classifier(self, c_value: float = 10.0):
        if self.classifier_type == "svm":
            return SVC(
                kernel="rbf",
                C=float(c_value),
                gamma="scale",
                random_state=self.random_state,
            )
        if self.classifier_type == "rf":
            return RandomForestClassifier(
                n_estimators=400,
                n_jobs=-1,
                random_state=self.random_state,
            )
        return KNeighborsClassifier(n_neighbors=5, weights="distance")

    def predict_histogram(self, histogram: np.ndarray) -> int:
        """Предсказать индекс класса по BoW-гистограмме."""
        self._check_classifier()
        x = np.asarray(histogram, dtype=np.float32).reshape(1, -1)
        return int(self.classifier.predict(x)[0])

    def save_model(self, path) -> None:
        self._check_vocabulary()
        self._check_classifier()
        payload: Dict[str, Any] = {
            "format": MODEL_FORMAT,
            "vocab_size": self.vocab_size,
            "classifier_type": self.classifier_type,
            "hist_norm": self.hist_norm,
            "random_state": self.random_state,
            "kmeans": self.kmeans,
            "classifier": self.classifier,
            "extractor": {
                "name": self.extractor.name,
                "params": self.extractor.get_params(),
            },
            "class_names": list(self.class_names),
            "idf_weights": self.idf_weights,
        }
        model_path = Path(path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(model_path, "wb") as file:
            pickle.dump(payload, file, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Модель сохранена: %s", model_path)

    @classmethod
    def load_model(cls, path) -> "BagOfWords":
        """Загрузить модель из файла .pkl."""
        model_path = Path(path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Файл модели не найден: {model_path.resolve()}. Сначала обучите модель (режим train)."
            )
        with open(model_path, "rb") as file:
            payload = pickle.load(file)
        if payload.get("format") != MODEL_FORMAT:
            raise ValueError(f"Файл {model_path} не является моделью BoW этого проекта")

        extractor = FeatureExtractor.create(
            payload["extractor"]["name"], **payload["extractor"].get("params", {})
        )
        bow = cls(
            extractor,
            payload["vocab_size"],
            payload["classifier_type"],
            payload["hist_norm"],
            payload.get("random_state", 42),
        )
        bow.kmeans = payload["kmeans"]
        bow.classifier = payload["classifier"]
        bow.class_names = list(payload.get("class_names", []))
        bow.idf_weights = payload.get("idf_weights")
        logger.info(
            "Модель загружена: %s (экстрактор '%s', словарь %d, классификатор '%s', классов: %d)",
            model_path,
            bow.extractor.name,
            bow.vocab_size,
            bow.classifier_type,
            len(bow.class_names),
        )
        return bow

    def _check_vocabulary(self) -> None:
        if self.kmeans is None:
            raise RuntimeError("Словарь не построен — вызовите build_vocabulary или load_model")

    def _check_classifier(self) -> None:
        if self.classifier is None:
            raise RuntimeError("Классификатор не обучен — вызовите train_classifier или load_model")