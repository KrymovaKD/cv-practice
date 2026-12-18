from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Union

import cv2
import numpy as np

PathLike = Union[str, Path]


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Настроить логирование проекта."""
    level_value = getattr(logging, str(level).upper(), logging.INFO)
    logging.basicConfig(
        level=level_value,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    return logging.getLogger("src")


def set_seed(seed: int) -> None:
    """Зафиксировать зерно генераторов случайных чисел."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def read_image(path: PathLike, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """Прочитать изображение с диска (поддерживает кириллические пути) -> BGR np.ndarray."""
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Файл изображения не найден: {image_path.resolve()}")
    data = image_path.read_bytes()
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)
    if image is None:
        raise IOError(f"Не удалось декодировать изображение: {image_path}")
    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Перевести изображение в градации серого."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def ensure_dir(path: PathLike) -> Path:
    """Создать каталог при необходимости и вернуть Path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory