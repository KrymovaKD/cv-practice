from __future__ import annotations

import argparse
import logging
import sys

from src.pipelines import run_predict, run_test, run_train
from src.utils import set_seed, setup_logging

logger = logging.getLogger("src.main")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Классификация изображений методом Bag of Visual Words (OpenCV + PyTorch).",
    )
    subparsers = parser.add_subparsers(
        dest="mode", required=True, metavar="{train,test,predict}"
    )

    # Общие аргументы
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--extractor",
        choices=("sift", "orb", "resnet18", "mobilenetv2"),
        default="mobilenetv2",
        help="метод извлечения признаков",
    )
    common.add_argument(
        "--data-root",
        default="./data",
        help="корень датасета с подкаталогами trainval/ и test/",
    )
    common.add_argument(
        "--model-path",
        default="./models/bow_model.pkl",
        help="путь к файлу модели (.pkl)",
    )
    common.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="не более N изображений на класс (0 — все)",
    )
    common.add_argument(
        "--cnn-size",
        type=int,
        default=224,
        help="размер входа нейросети (для resnet18 / mobilenetv2)",
    )
    common.add_argument(
        "--feature-layer",
        default=None,
        help="слой нейросети (например, 'features.18' для mobilenetv2 или 'layer4' для resnet18)",
    )
    common.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="устройство для PyTorch",
    )
    common.add_argument("--seed", type=int, default=42, help="зерно случайности")

    # Режим train
    parser_train = subparsers.add_parser(
        "train", parents=[common], help="обучение модели BoW"
    )
    parser_train.add_argument(
        "--vocab-size", type=int, default=200, help="размер словаря визуальных слов K"
    )
    parser_train.add_argument(
        "--classifier",
        choices=("svm", "rf", "knn"),
        default="svm",
        help="классификатор поверх BoW-гистограмм",
    )
    parser_train.add_argument(
        "--hist-norm",
        choices=("l1", "l2", "none", "tfidf"),
        default="tfidf",
        help="нормировка гистограмм",
    )
    parser_train.add_argument(
        "--vocab-sample-size",
        type=int,
        default=150000,
        help="максимум дескрипторов для K-means (0 — все)",
    )
    parser_train.add_argument(
        "--svm-c",
        type=float,
        default=10.0,
        help="параметр регуляризации C для SVM (по умолчанию 10.0)",
    )

    # Режим test
    subparsers.add_parser(
        "test", parents=[common], help="оценка точности на тестовой выборке"
    )

    # Режим predict
    parser_predict = subparsers.add_parser(
        "predict", parents=[common], help="классификация одного изображения"
    )
    parser_predict.add_argument(
        "--image", required=True, help="путь к изображению"
    )
    parser_predict.add_argument(
        "--output-dir",
        default="./outputs",
        help="каталог для сохранения визуализации",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging("INFO")
    set_seed(args.seed)
    try:
        if args.mode == "train":
            run_train(args)
        elif args.mode == "test":
            run_test(args)
        else:
            run_predict(args)
    except KeyboardInterrupt:
        logger.warning("Выполнение прервано пользователем")
        return 130
    except Exception as exc:
        logger.exception("Ошибка выполнения: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())