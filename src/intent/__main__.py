"""Train and serve the production batch cascade."""

import argparse
import logging
from pathlib import Path

import numba
from filelock import FileLock
from threadpoolctl import threadpool_limits

from recsys.config import Config

from .production import RELEASE, predict, train, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("all", "train", "predict", "validate"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--threads", type=int, default=Config().threads)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    cfg = Config(data=args.data, threads=args.threads)
    RELEASE.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    numba.set_num_threads(cfg.threads)
    with (
        FileLock(RELEASE / "pipeline.lock", timeout=0),
        threadpool_limits(limits=1, user_api="blas"),
    ):
        if args.command in ("all", "train"):
            train(cfg)
        if args.command in ("all", "predict"):
            predict(cfg, args.batch_size, args.output)
        if args.command == "validate":
            verify(cfg, args.output)


if __name__ == "__main__":
    main()
