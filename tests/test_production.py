"""Small batch export through the same model format, Parquet inputs and validator."""

import csv
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from catboost import CatBoostClassifier, CatBoostRanker, CatBoostRegressor, Pool

from intent.production import COLUMNS, FEATURES, LIGHT, MODEL_INPUTS, install_model, predict, verify
from recsys.config import HOUR, Config


def test_package_batch_export_and_validation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = Config(shards=1, threads=2)
    cfg.data.mkdir()

    def write(name, columns):
        pq.write_table(pa.table(columns), cfg.path(name))

    write(
        "catalog",
        {
            "item_id": [-2, 1, 7, 9],
            "microcat_id": [3] * 4,
            "region_id": [4] * 4,
            "location_id": [8] * 4,
        },
    )
    write(
        "history",
        {
            "user_id": [123, 123, 456],
            "item_id": [1, -2, 7],
            "event_type": ["first_text_message", "view", "view"],
            "event_time_offset_us": [-2 * HOUR, -HOUR, -HOUR],
        },
    )
    request = {
        "request_id": ["q"],
        "user_id": [123],
        "anchor_item_id": [-2],
        "anchor_view_offset_us": [-HOUR],
    }
    write("requests", request)
    write("requests_extra", request)
    for artifact in MODEL_INPUTS.values():
        artifact.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    params = dict(iterations=2, thread_count=2, allow_writing_files=False, verbose=False)
    y = [0, 1, 0, 1]
    demand = CatBoostRegressor(loss_function="Poisson", **params)
    demand.fit(rng.normal(size=(4, 26)), y)
    demand.save_model(str(MODEL_INPUTS["demand.cbm"]))
    selector = CatBoostClassifier(**params)
    selector.fit(rng.normal(size=(4, len(COLUMNS))), y)
    selector.save_model(str(MODEL_INPUTS["selector.cbm"]))
    ranker = CatBoostRanker(loss_function="PairLogit", **params)
    ranker.fit(
        Pool(
            rng.normal(size=(4, len(FEATURES))),
            y,
            group_id=[0, 0, 1, 1],
            feature_names=list(FEATURES),
        )
    )
    ranker.save_model(str(MODEL_INPUTS["ranker.cbm"]))
    np.save(MODEL_INPUTS["choice.npy"], np.zeros(len(LIGHT)))
    install_model(cfg, {})
    output = Path("output")
    predict(cfg, 1, output)
    verify(cfg, output)
    with (output / "answer.csv").open(newline="", encoding="utf-8") as file:
        assert list(csv.reader(file)) == [["request_id", "item_ids"], ["q", "7"]]
    (output / "answer.csv").write_text("request_id,item_ids\nq,9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        verify(cfg, output)
