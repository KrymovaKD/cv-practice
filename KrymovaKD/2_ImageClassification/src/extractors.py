from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Type

import cv2
import numpy as np
import torch
from torchvision import models

from .utils import to_grayscale

logger = logging.getLogger(__name__)

_EXTRACTOR_REGISTRY: Dict[str, Type["FeatureExtractor"]] = {}


def _register_extractor(cls: Type["FeatureExtractor"]) -> Type["FeatureExtractor"]:
    """Регистрирует класс экстрактора в фабрике по его имени."""
    _EXTRACTOR_REGISTRY[cls.name] = cls
    return cls


class FeatureExtractor(ABC):
    """Базовый класс извлекателя локальных признаков: возвращает матрицу (N, D) типа float32."""

    name: str = "feature_extractor"
    descriptor_dim: int = -1

    @abstractmethod
    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        """Извлечь дескрипторы изображения (BGR) -> массив (N, D) float32."""

    def get_params(self) -> Dict[str, Any]:
        """Параметры конструктора, сохраняемые в файл модели."""
        return {}

    @classmethod
    def create(cls, name: str, **params: Any) -> "FeatureExtractor":
        """Создать экземпляр экстрактора по его имени."""
        if name not in _EXTRACTOR_REGISTRY:
            available = ", ".join(sorted(_EXTRACTOR_REGISTRY))
            raise ValueError(
                f"Неизвестный экстрактор: '{name}'. Доступно: {available}"
            )
        instance = _EXTRACTOR_REGISTRY[name](**params)
        logger.info("Создан экстрактор '%s' (параметры: %s)", name, params)
        return instance


class ClassicalExtractor(FeatureExtractor):
    """Базовый класс классических детекторов OpenCV (SIFT, ORB)."""

    def __init__(self, max_side: int = 640) -> None:
        self.max_side = int(max_side)
        self._detector = self._create_detector()

    @abstractmethod
    def _create_detector(self) -> Any:
        """Создать детектор OpenCV с методом detectAndCompute."""

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        """Перевести в градации серого и уменьшить, если большая сторона > max_side."""
        gray = to_grayscale(image)
        height, width = gray.shape[:2]
        long_side = max(height, width)

        if self.max_side > 0 and long_side > self.max_side:
            scale = self.max_side / long_side
            new_size = (
                max(1, int(round(width * scale))),
                max(1, int(round(height * scale))),
            )
            gray = cv2.resize(gray, new_size, interpolation=cv2.INTER_AREA)

        return gray

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        gray = self._prepare_image(image)
        keypoints, descriptors = self._detector.detectAndCompute(gray, None)
        if descriptors is None or len(keypoints) == 0:
            logger.warning("Ключевые точки не найдены — возвращена пустая матрица")
            return np.empty((0, self.descriptor_dim), dtype=np.float32)
        return self._postprocess_descriptors(descriptors)

    def _postprocess_descriptors(self, descriptors: np.ndarray) -> np.ndarray:
        return np.asarray(descriptors, dtype=np.float32)

    def get_params(self) -> Dict[str, Any]:
        return {"max_side": self.max_side}


@_register_extractor
class SiftExtractor(ClassicalExtractor):
    """SIFT с преобразованием RootSIFT (L1-нормировка + корень + L2-нормировка)."""

    name = "sift"
    descriptor_dim = 128

    def __init__(
        self,
        nfeatures: int = 2000,
        max_side: int = 640,
        use_rootsift: bool = True,
    ) -> None:
        self.nfeatures = int(nfeatures)
        self.use_rootsift = bool(use_rootsift)
        super().__init__(max_side=max_side)

    def _create_detector(self) -> Any:
        return cv2.SIFT_create(nfeatures=self.nfeatures)

    def _postprocess_descriptors(self, descriptors: np.ndarray) -> np.ndarray:
        desc = np.asarray(descriptors, dtype=np.float32)
        if not self.use_rootsift:
            return desc
        l1_norm = np.sum(np.abs(desc), axis=1, keepdims=True)
        l1_norm[l1_norm == 0] = 1.0
        desc = np.sqrt(np.maximum(desc / l1_norm, 0.0))
        l2_norm = np.linalg.norm(desc, axis=1, keepdims=True)
        l2_norm[l2_norm == 0] = 1.0
        return (desc / l2_norm).astype(np.float32)

    def get_params(self) -> Dict[str, Any]:
        return {
            "nfeatures": self.nfeatures,
            "max_side": self.max_side,
            "use_rootsift": self.use_rootsift,
        }


@_register_extractor
class OrbExtractor(ClassicalExtractor):
    """ORB (FAST + BRIEF) с распаковкой бинарных дескрипторов в 256-мерный float32."""

    name = "orb"
    descriptor_dim = 256

    def __init__(self, nfeatures: int = 2000, max_side: int = 640) -> None:
        self.nfeatures = int(nfeatures)
        super().__init__(max_side=max_side)

    def _create_detector(self) -> Any:
        return cv2.ORB_create(nfeatures=self.nfeatures)

    def _postprocess_descriptors(self, descriptors: np.ndarray) -> np.ndarray:
        return np.unpackbits(
            np.asarray(descriptors, dtype=np.uint8), axis=1
        ).astype(np.float32)

    def get_params(self) -> Dict[str, Any]:
        return {"nfeatures": self.nfeatures, "max_side": self.max_side}


def resolve_device(device: str = "auto") -> torch.device:
    """Выбрать устройство PyTorch ('auto' -> CUDA при наличии, иначе CPU)."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA недоступна — используется CPU")
        return torch.device("cpu")
    return dev


def _resolve_feature_layer(model: torch.nn.Module, layer_name: str) -> torch.nn.Module:
    """Найти слой модели по пути через точку (например, 'features.18' или 'layer4')."""
    module: Any = model
    for part in layer_name.split("."):
        try:
            module = module[int(part)] if part.lstrip("-").isdigit() else getattr(module, part)
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            top_level = ", ".join(name for name, _ in model.named_children())
            raise ValueError(
                f"Слой '{layer_name}' не найден в {type(model).__name__} "
                f"(доступные модули: {top_level})"
            ) from exc
    return module


class CnnExtractorBase(FeatureExtractor):
    """Базовый класс нейросетевых экстракторов (PyTorch CNN)."""

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        model: torch.nn.Module,
        feature_module: torch.nn.Module,
        input_size: int = 224,
        pretrained: bool = True,
        device: str = "auto",
        normalize: bool = True,
        feature_layer: Optional[str] = None,
    ) -> None:
        self.device_str = str(device)
        self.device = resolve_device(device)
        self.model = model.to(self.device).eval()
        self.input_size = int(input_size)
        self.pretrained = bool(pretrained)
        self.normalize = bool(normalize)
        self.feature_layer = feature_layer or None

        if self.feature_layer:
            feature_module = _resolve_feature_layer(self.model, self.feature_layer)

        self._last_feature_map: Optional[torch.Tensor] = None
        feature_module.register_forward_hook(self._save_feature_map_hook)

        self._mean = torch.tensor(self.IMAGENET_MEAN, device=self.device).view(3, 1, 1)
        self._std = torch.tensor(self.IMAGENET_STD, device=self.device).view(3, 1, 1)

    def _save_feature_map_hook(self, module, inputs, output: torch.Tensor) -> None:
        self._last_feature_map = output.detach()

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        """BGR -> RGB -> resize -> нормализация ImageNet -> тензор (1, 3, H, W)."""
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_CUBIC
        )
        tensor = (
            torch.from_numpy(resized.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .to(self.device)
        )
        tensor = (tensor - self._mean) / self._std
        return tensor.unsqueeze(0)

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        """Снять 4D карту признаков (1, C, H, W) с выбранного слоя -> матрица (H*W, C)."""
        x = self._preprocess(image)
        self._last_feature_map = None
        with torch.no_grad():
            self.model(x)

        if self._last_feature_map is None:
            raise RuntimeError("Forward-hook не сработал для выбранного слоя")

        tensor = self._last_feature_map
        if tensor.ndim != 4:
            raise RuntimeError(
                f"Ожидалась 4D карта признаков (B, C, H, W), получено {tuple(tensor.shape)}"
            )

        channels = tensor.shape[1]
        descriptors = (
            tensor[0].permute(1, 2, 0).reshape(-1, channels).cpu().numpy().astype(np.float32)
        )
        if self.normalize:
            norms = np.linalg.norm(descriptors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            descriptors = descriptors / norms

        self.descriptor_dim = int(descriptors.shape[1])
        return descriptors

    def get_params(self) -> Dict[str, Any]:
        return {
            "input_size": self.input_size,
            "pretrained": self.pretrained,
            "device": self.device_str,
            "normalize": self.normalize,
            "feature_layer": self.feature_layer,
        }


@_register_extractor
class ResNet18Extractor(CnnExtractorBase):
    """Признаки ResNet-18 (по умолчанию слой model.layer4, 512 каналов)."""

    name = "resnet18"
    descriptor_dim = 512

    def __init__(
        self,
        input_size: int = 224,
        pretrained: bool = True,
        device: str = "auto",
        normalize: bool = True,
        feature_layer: Optional[str] = None,
    ) -> None:
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        super().__init__(
            model,
            model.layer4,
            input_size=input_size,
            pretrained=pretrained,
            device=device,
            normalize=normalize,
            feature_layer=feature_layer,
        )


@_register_extractor
class MobileNetV2Extractor(CnnExtractorBase):
    """Признаки MobileNetV2 (по умолчанию слой model.features[-1], 1280 каналов)."""

    name = "mobilenetv2"
    descriptor_dim = 1280

    def __init__(
        self,
        input_size: int = 224,
        pretrained: bool = True,
        device: str = "auto",
        normalize: bool = True,
        feature_layer: Optional[str] = None,
    ) -> None:
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        super().__init__(
            model,
            model.features[-1],
            input_size=input_size,
            pretrained=pretrained,
            device=device,
            normalize=normalize,
            feature_layer=feature_layer,
        )