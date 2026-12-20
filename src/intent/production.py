"""Versioned training and bounded batch inference for the Avito cascade."""

import csv
import hashlib
import json
import logging
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from catboost import CatBoostClassifier, CatBoostRanker, CatBoostRegressor

from recsys.config import Config
from recsys.data import fingerprint, prepare, profile
from recsys.snapshot import build, segments
from recsys.validation import validate

from .choice import fit_light
from .collect import LIGHT, collect_batches, save_training
from .demand import ROOT, train_demand
from .rerank import FEATURES, FOLDER, evaluate_new, top_groups
from .rerank import train as fit_reranker
from .select_candidates import COLUMNS, LIMIT, OUT, build_graphs, load_selector
from .select_candidates import fit as fit_selector

RELEASE = Path("artifacts/release")
MODEL_INPUTS = {
    "demand.cbm": ROOT / "demand.cbm",
    "choice.npy": ROOT / "choice.npy",
    "selector.cbm": OUT / "selector.cbm",
    "ranker.cbm": FOLDER / "pair.cbm",
}


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def contract() -> dict:
    return {
        "version": 1,
        "light": list(LIGHT),
        "selector": list(COLUMNS),
        "ranker": list(FEATURES),
        "linear_pool": LIMIT,
        "selected": 100,
        "final": 10,
        "observed_only": True,
    }


def current(kind: str) -> Path:
    name = json.loads((RELEASE / f"current_{kind}.json").read_text())["version"]
    if not name or Path(name).name != name or name.startswith("."):
        raise ValueError(f"Invalid {kind} version")
    return RELEASE / kind / name


def install_model(cfg: Config, evaluation: dict) -> Path:
    """Install verified artifacts as one immutable model bundle."""
    parent = RELEASE / "model"
    parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "contract": contract(),
        "hashes": {key: digest(path) for key, path in MODEL_INPUTS.items()},
        "training_inputs": fingerprint(cfg),
        "cutoff_us": cfg.cutoff_us,
        "windows": {
            "demand": [6],
            "choice": [5],
            "selector": [4, 3],
            "ranker": [2],
            "evaluation": [1],
        },
        "metrics": evaluation,
    }
    version = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:16]
    out = parent / version
    if not out.exists():
        with tempfile.TemporaryDirectory(dir=parent, prefix=".staging-") as work:
            stage = Path(work) / "bundle"
            stage.mkdir()
            for name, source in MODEL_INPUTS.items():
                shutil.copyfile(source, stage / name)
            write_json(stage / "manifest.json", metadata)
            load_models(stage)
            stage.rename(out)
    load_models(out)
    write_json(RELEASE / "current_model.json", {"version": version})
    logging.info("Model bundle %s", out)
    return out


def load_models(model_dir: Path):
    meta = json.loads((model_dir / "manifest.json").read_text())
    if meta["contract"] != contract() or any(
        digest(model_dir / name) != meta["hashes"][name] for name in MODEL_INPUTS
    ):
        raise ValueError("Invalid bundle schema or checksum")
    demand, selector, ranker = CatBoostRegressor(), CatBoostClassifier(), CatBoostRanker()
    demand.load_model(str(model_dir / "demand.cbm"))
    selector.load_model(str(model_dir / "selector.cbm"))
    ranker.load_model(str(model_dir / "ranker.cbm"))
    coef = np.load(model_dir / "choice.npy", allow_pickle=False)
    if (
        coef.shape != (len(LIGHT),)
        or not np.isfinite(coef).all()
        or len(selector.feature_names_) != len(COLUMNS)
        or ranker.feature_names_ != list(FEATURES)
    ):
        raise ValueError("Invalid bundle feature shapes")
    return demand, selector, ranker, coef


def train(cfg: Config) -> Path:
    """Train in chronological order, promote the completed bundle after evaluation."""
    profile(cfg)
    prepare(cfg)
    ROOT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    FOLDER.mkdir(parents=True, exist_ok=True)
    train_demand(cfg)
    save_training(cfg, 5)
    fit_light()
    fit_selector(cfg)
    selector = load_selector()
    fitted = fit_reranker(cfg, selector)

    report = {"training": fitted, "evaluation": evaluate_new(cfg, selector)}
    write_json(FOLDER / "production_results.json", report)
    return install_model(cfg, report)


def batch_predictions(cfg, snapshot, models, batch_size):
    """Emit scores and original item IDs with segment state shared across batches."""
    demand, selector, ranker, coef = models
    graph = build_graphs(snapshot)
    for block in collect_batches(
        snapshot, cfg, demand, coef, "serve", candidate_k=LIMIT, batch_size=batch_size
    ):
        lists = list(top_groups(block, selector, cfg.threads, graph, fast=True))
        features = np.concatenate([x for _, _, x in lists])
        scores = (
            ranker.predict(features, thread_count=cfg.threads) if len(features) else np.empty(0)
        )
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite final prediction")
        pos = 0
        for r, (q, ids, _) in enumerate(lists):
            end = pos + len(ids)
            logit = scores[pos:end]
            order = np.lexsort((ids, -logit))[: cfg.final_k]
            raw_ids = snapshot.segment.items["item_id"][ids[order]]
            yield int(snapshot.rows[q]), raw_ids, logit[order], int(block.counts[r])
            pos = end


def predict(cfg: Config, batch_size: int, output: Path, model: Path | None = None) -> Path:
    """Run both input request sets from one ranked result and validate before export."""
    prepare(cfg)
    model = current("model") if model is None else model
    models = load_models(model)
    if json.loads((model / "manifest.json").read_text())["cutoff_us"] > cfg.cutoff_us:
        raise ValueError("Model uses data beyond the serving cutoff")
    extra = pq.read_table(cfg.path("requests_extra"), columns=["request_id"])[0].to_pylist()
    size = np.full(len(extra), -1, np.int32)
    raw = np.zeros((len(extra), cfg.final_k), np.int64)
    score = np.zeros_like(raw, dtype=float)
    pairs = 0
    start = perf_counter()
    for shard in range(cfg.shards):
        for segment in segments(cfg, shard):
            snapshot = build(segment, cfg, "serve")
            if snapshot is None:
                continue
            for idx, items, values, n in batch_predictions(cfg, snapshot, models, batch_size):
                if idx < 0 or idx >= len(extra) or size[idx] >= 0:
                    raise ValueError("Invalid or duplicate request index")
                pairs += n
                size[idx] = len(items)
                raw[idx, : len(items)] = items
                score[idx, : len(items)] = values
        logging.info("Shard %d/%d, %.1fs", shard + 1, cfg.shards, perf_counter() - start)
    if (size < 0).any():
        raise ValueError("Missing request")
    parent = RELEASE / "prediction"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix=".staging-") as work:
        bundle = Path(work) / "bundle"
        observed = bundle / "observed"
        observed.mkdir(parents=True)
        row, rank = np.where(np.arange(cfg.final_k)[None, :] < size[:, None])
        pq.write_table(
            pa.table(
                {"idx": row, "rank": rank + 1, "item_id": raw[row, rank], "score": score[row, rank]}
            ),
            observed / "audit.parquet",
        )
        write_json(observed / "scan.json", {"observed_only": True, "pairs": pairs})
        names = {req: i for i, req in enumerate(extra)}
        for source, dest in (("requests", "answer.csv"), ("requests_extra", "answer_extra.csv")):
            path = bundle / dest
            requests = pq.read_table(cfg.path(source), columns=["request_id"])[0].to_pylist()
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(("request_id", "item_ids"))
                for rid in requests:
                    idx = names[rid]
                    writer.writerow((rid, " ".join(map(str, raw[idx, : size[idx]].tolist()))))
        validate(replace(cfg, out=bundle), bundle, observed_only=True)
        files = ("answer.csv", "answer_extra.csv")
        manifest = {
            "model_manifest": digest(model / "manifest.json"),
            "inputs": fingerprint(cfg),
            "hashes": {name: digest(bundle / name) for name in files},
        }
        version = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
        write_json(bundle / "manifest.json", manifest)
        dest = parent / version
        if not dest.exists():
            bundle.rename(dest)
        for name in files:
            if digest(dest / name) != manifest["hashes"][name]:
                raise ValueError("Corrupt prediction bundle")
        output.mkdir(parents=True, exist_ok=True)
        for name in files:
            temp = output / f".{name}.tmp"
            shutil.copyfile(dest / name, temp)
            temp.replace(output / name)
        write_json(RELEASE / "current_prediction.json", {"version": version})
        logging.info("Exported %s to %s", version, output.resolve())
        return dest


def verify(cfg: Config, output: Path) -> None:
    dest = current("prediction")
    meta = json.loads((dest / "manifest.json").read_text())
    if meta["inputs"] != fingerprint(cfg):
        raise ValueError("The answers use different input files")
    if any(digest(output / name) != check for name, check in meta["hashes"].items()):
        raise ValueError("CSV checksum mismatch")
    validate(replace(cfg, out=dest), output, observed_only=True)
