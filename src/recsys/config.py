"""Shared contracts. Time is signed microseconds relative to collection."""

from dataclasses import dataclass
from pathlib import Path

HOUR = 3_600_000_000
DAY = 24 * HOUR
CONTACT = 2
FILES = ("catalog", "history", "requests", "requests_extra")


@dataclass(frozen=True)
class Config:
    """Paths and parameters common to profiling, fitting and serving."""

    data: Path = Path("data")
    out: Path = Path("artifacts")
    cutoff_us: int = 0
    horizon_us: int = DAY
    anchor_us: int = 6 * HOUR
    candidate_k: int = 100
    final_k: int = 10
    block: int = 8192
    shards: int = 48
    seed: int = 42
    threads: int = 6
    validation_mod: int = 16
    epochs: int = 6
    trees: int = 120
    als_steps: int = 3
    negatives: int = 20

    def __post_init__(self) -> None:
        if self.horizon_us != DAY or (self.candidate_k, self.final_k) != (100, 10):
            raise ValueError("Expected 24h, Top-100 and Top-10")
        if (
            min(
                self.anchor_us,
                self.block,
                self.shards,
                self.threads,
                self.validation_mod,
                self.epochs,
                self.trees,
                self.als_steps,
                self.negatives,
            )
            < 1
            or self.seed < 0
        ):
            raise ValueError("Invalid training or batch parameters")

    def path(self, name: str) -> Path:
        return self.data / f"{name}.parquet"

    def split(self) -> dict[str, int]:
        """Each upstream label window ends by the downstream feature cutoff."""
        return {
            stage: self.cutoff_us - d * self.horizon_us
            for stage, d in zip(
                ("tower", "fusion", "heavy", "validation", "holdout", "serve"),
                range(5, -1, -1),
                strict=True,
            )
        }
