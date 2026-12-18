from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Tuple, Union

logger = logging.getLogger(__name__)

Sample = Tuple[Path, int]
VALID_SPLITS = ("trainval", "test")


class DataLoader(ABC):
    """Абстрактный интерфейс загрузчика данных."""

    @abstractmethod
    def load(self, split: str) -> List[Sample]:
        """Загрузить выборку: 'trainval' или 'test'."""

    @property
    @abstractmethod
    def class_names(self) -> List[str]:
        """Имена классов; индекс совпадает с меткой класса."""

    @staticmethod
    def _check_split(split: str) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(
                f"Неизвестная выборка: '{split}'. Ожидалось: {VALID_SPLITS}"
            )


class FolderDataLoader(DataLoader):
    """Загрузчик датасета из дерева каталогов (плоская и вложенная структура)."""

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    SPLIT_DIR_CANDIDATES = {
        "trainval": ("trainval", "train"),
        "test": ("test", "val", "valid"),
    }

    def __init__(self, root: Union[str, Path], max_per_class: int = 0) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(
                f"Каталог набора данных не найден: {self.root.resolve()}"
            )
        self.split_dirs = {
            split: self._resolve_split_dir(split) for split in VALID_SPLITS
        }
        self.max_per_class = int(max_per_class)
        self._classes = self._discover_class_names(self.split_dirs["trainval"])
        logger.info(
            "Набор данных: %s; классы (%d): %s",
            self.root,
            len(self._classes),
            ", ".join(self._classes),
        )

    def _resolve_split_dir(self, split: str) -> Path:
        candidates = self.SPLIT_DIR_CANDIDATES[split]
        subdirs = {d.name.lower(): d for d in self.root.iterdir() if d.is_dir()}
        for candidate in candidates:
            if candidate in subdirs:
                return subdirs[candidate]
        raise FileNotFoundError(
            f"В {self.root} не найдена папка выборки '{split}' (искали: {', '.join(candidates)})"
        )

    def _find_class_dirs(self, split_dir: Path) -> List[Path]:
        extensions = tuple(self.IMAGE_EXTENSIONS)
        class_dirs: List[Path] = []
        for dirpath, dirnames, filenames in os.walk(split_dir):
            dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
            if any(name.lower().endswith(extensions) for name in filenames):
                class_dirs.append(Path(dirpath))
        if not class_dirs:
            raise FileNotFoundError(
                f"В {split_dir} не найдено каталогов с изображениями"
            )
        class_dirs.sort(key=lambda p: p.relative_to(split_dir).as_posix().lower())
        return class_dirs

    def _discover_class_names(self, split_dir: Path) -> List[str]:
        return sorted({d.name for d in self._find_class_dirs(split_dir)})

    def load(self, split: str) -> List[Sample]:
        self._check_split(split)
        split_dir = self.split_dirs[split]
        class_dirs = self._find_class_dirs(split_dir)

        found_names = sorted({d.name for d in class_dirs})
        if set(found_names) != set(self._classes):
            missing = sorted(set(self._classes) - set(found_names))
            extra = sorted(set(found_names) - set(self._classes))
            raise ValueError(
                f"Классы в '{split_dir}' не совпадают с trainval. "
                f"Отсутствуют: {missing or 'нет'}; лишние: {extra or 'нет'}"
            )

        files_by_class: Dict[str, List[Path]] = {name: [] for name in self._classes}
        for class_dir in class_dirs:
            files = sorted(
                p
                for p in class_dir.iterdir()
                if p.is_file() and p.suffix.lower() in self.IMAGE_EXTENSIONS
            )
            files_by_class[class_dir.name].extend(files)

        samples: List[Sample] = []
        for label, class_name in enumerate(self._classes):
            class_files = sorted(files_by_class[class_name])
            if self.max_per_class > 0:
                class_files = class_files[: self.max_per_class]
            samples.extend((path, label) for path in class_files)

        if not samples:
            raise ValueError(f"В {split_dir} не найдено изображений")
        logger.info(
            "Выборка '%s': %d изображений, %d классов",
            split,
            len(samples),
            len(self._classes),
        )
        return samples

    @property
    def class_names(self) -> List[str]:
        return list(self._classes)
