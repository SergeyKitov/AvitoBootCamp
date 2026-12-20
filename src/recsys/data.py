"""Profile raw Parquet and partition by catalog segment, without query-item expansion."""

import hashlib
import json
import logging
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from .config import FILES, Config

CAT = "item_id microcat_id region_id location_id"
SCHEMA = (
    CAT,
    CAT + " user_id event_type event_time_offset_us",
    "user_id request_id anchor_item_id anchor_view_offset_us",
)


def connect(cfg: Config) -> duckdb.DuckDBPyConnection:
    """Return bounded SQL session. Inputs are never modified."""
    cfg.out.mkdir(exist_ok=True, parents=True)
    db = duckdb.connect(
        config={
            "threads": cfg.threads,
            "memory_limit": "5GB",
            "temp_directory": str(cfg.out / "spill"),
            "preserve_insertion_order": True,
        }
    )
    db.execute("set enable_progress_bar=false")
    for name in FILES:
        db.read_parquet(str(cfg.path(name))).create_view(name)
    return db


def fingerprint(cfg: Config) -> dict[str, str]:
    """Bind derived partitions to exact raw files and partition logic."""
    paths = [cfg.path(n) for n in FILES] + [Path(__file__)]
    result = {"shards": str(cfg.shards)}
    for path in paths:
        with path.open("rb") as f:
            result[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


def profile(cfg: Config) -> None:
    """Validate keys, event types, anchor coverage and estimate exact scan sizes."""
    with connect(cfg) as db:
        report = {}

        def record(key: str, sql: str) -> dict:
            cursor = db.execute(sql)
            values = dict(
                zip([col[0] for col in cursor.description], cursor.fetchone(), strict=True)
            )
            logging.info("%s %s", key, values)
            report[key] = values
            return values

        for name, columns in zip(FILES, (*SCHEMA, SCHEMA[-1]), strict=True):
            meta = pq.ParquetFile(cfg.path(name))
            schema = meta.schema_arrow
            for col in columns.split():
                dtype = str(schema.field(col).type)
                allowed = (
                    ("string", "large_string")
                    if col in ("event_type", "request_id")
                    else (("int64",) if col.endswith("_us") else ("int32", "int64"))
                )
                if dtype not in allowed:
                    raise TypeError(f"{name}.{col}: {dtype}")
            nulls = " OR ".join(c + " is null" for c in columns.split() if c != "region_id")
            count = record(name, f"select count(*) n,countif({nulls}) null_rows from {name}")
            if "region_id" in columns:
                count["missing_region"] = db.execute(
                    f"select count(*) from {name} where region_id is null"
                ).fetchone()[0]
            count.update(
                schema=str(schema),
                groups=meta.num_row_groups,
                compression=meta.metadata.row_group(0).column(0).compression,
            )
            if count["null_rows"] or not count["n"]:
                raise ValueError(f"{name}: required fields missing or empty file")
        stats = record(
            "events",
            """select min(event_time_offset_us) first_us,
          max(event_time_offset_us) last_us,count(distinct user_id) users,
          count(distinct item_id) items,countif(event_type='view') views,
          countif(event_type='favorite') favorites,countif(event_type='first_text_message') contacts,
          countif(event_type not in ('view','favorite','first_text_message')) bad from history""",
        )
        if (
            stats["bad"]
            or stats["last_us"] > cfg.cutoff_us
            or stats["first_us"] > cfg.split()["tower"] - cfg.anchor_us
            or stats["last_us"] < cfg.cutoff_us - 60_000_000
        ):
            raise ValueError("Unexpected event types or insufficient time coverage")
        for table, key in (
            ("history", "user_id"),
            ("history", "item_id"),
            ("requests", "user_id"),
            ("requests_extra", "user_id"),
        ):
            record(
                f"{table}_per_{key}",
                f"""select max(n) largest,quantile(n,[.1,.5,.9,.99]) quantiles
                from (select count(*) n from {table} group by {key})""",
            )
        record(
            "event_repeats",
            """select sum(n-1) duplicates from
            (select count(*) n from history group by user_id,item_id,event_type,event_time_offset_us)""",
        )
        record(
            "contact_pairs",
            "select count(distinct (user_id,item_id)) n from history where event_type='first_text_message'",
        )
        if (
            record("items", "select count(distinct item_id) n from catalog")["n"]
            != report["catalog"]["n"]
        ):
            raise ValueError("Duplicate catalog ID")
        record(
            "segment_sizes",
            """select count(*) segments,min(n) smallest,
            quantile(n,[.1,.5,.9,.99]) quantiles,max(n) largest from
            (select count(*) n from catalog group by microcat_id,region_id)""",
        )
        record(
            "history_catalog",
            """select countif(c.item_id is null) absent_events,
            countif(c.region_id!=h.region_id or c.microcat_id!=h.microcat_id) changed_segment,
            count(distinct c.item_id) active_with_history from history h left join catalog c using(item_id)""",
        )
        db.execute("""create temp table contacts as select distinct user_id,item_id,microcat_id,region_id
        from (select user_id,item_id from history where event_type='first_text_message') join catalog using(item_id)""")
        for name in FILES[2:]:
            q = record(
                name + "_keys",
                f"""select count(distinct request_id) ids,count(distinct user_id) users,
             count(distinct (user_id,anchor_item_id)) pairs,min(anchor_view_offset_us) first_us,
             max(anchor_view_offset_us) last_us from {name}""",
            )
            if q["ids"] != report[name]["n"] or q["last_us"] > cfg.cutoff_us:
                raise ValueError(f"Bad {name} keys/time")
            counts = record(
                name + "_scan",
                f"""with anchors as (
              select request_id,user_id,item_id,region_id,microcat_id from {name} join catalog on item_id=anchor_item_id),
              sizes as (select region_id,microcat_id,count(*) n from catalog group by all),
              eligible as (select a.user_id,a.microcat_id,a.region_id,n-1-count(*) filter(where b.item_id!=a.item_id) m
              from anchors a join sizes using(region_id,microcat_id)
              left join contacts b using(user_id,region_id,microcat_id) group by a.request_id,a.user_id,a.microcat_id,a.region_id,n,a.item_id)
              select count(*) queries,count(distinct (microcat_id,region_id)) segments,
              sum(m) eligible,min(m) smallest,quantile(m,[.1,.5,.9,.99]) quantiles,
              max(m) largest,countif(m<10) short,countif(m<100) small from eligible""",
            )
            if counts["queries"] != q["ids"]:
                raise ValueError("Missing or repeated anchor")
        if record(
            "subset",
            """select count(*) missing from requests anti join requests_extra
             using(request_id,user_id,anchor_item_id,anchor_view_offset_us)""",
        )["missing"]:
            raise ValueError("Main requests must be subset of extra")
        record(
            "reconstruction",
            f"""with v as (
          select user_id,microcat_id,region_id,max(event_time_offset_us) t
          from (select user_id,item_id,event_time_offset_us from history where event_type='view'
          and event_time_offset_us>={cfg.cutoff_us - cfg.anchor_us}) join catalog using(item_id) group by all)
          select count(*) n,countif(anchor_view_offset_us=t) latest from requests_extra
          join catalog on anchor_item_id=item_id left join v using(user_id,microcat_id,region_id)""",
        )
        record(
            "matching_views",
            """select count(*) missing from requests_extra x anti join
         (select * from history where event_type='view') h on x.user_id=h.user_id and
          x.anchor_item_id=h.item_id and x.anchor_view_offset_us=h.event_time_offset_us""",
        )
        (cfg.out / "profile.json").write_text(json.dumps(report, indent=2))


def prepare(cfg: Config) -> None:
    """Write contiguous segment shards with signed ID maps and stable request row indices."""
    key = fingerprint(cfg)
    marker = cfg.out / "inputs.json"
    if marker.exists() and json.loads(marker.read_text()) == key:
        return
    marker.unlink(missing_ok=True)
    with connect(cfg) as db:
        db.execute(f"""create temp table items as with segments as
          (select *,dense_rank() over(order by microcat_id,region_id)::int seg from catalog where region_id is not null)
          select *,seg%{cfg.shards} shard,(row_number() over(partition by seg order by item_id)-1)::int i
          from segments""")
        queries = {
            "items": "select * from items order by shard,seg,i",
            "queries": """select shard,seg,idx,user_id,i,anchor_view_offset_us t
          from (select row_number() over()-1 idx,* from requests_extra)
          join items on item_id=anchor_item_id order by shard,seg,user_id,t,i""",
            "events": """select shard,seg,user_id,i,event_time_offset_us t,
          (case event_type when 'view' then 0 when 'favorite' then 1 else 2 end)::tinyint kind
          from history join (select item_id,seg,shard,i from items) using(item_id)
          order by shard,seg,user_id,t,i,kind""",
        }
        for name, sql in queries.items():
            logging.info("Partitioning %s", name)
            dest = str(cfg.out / name).replace("'", "''")
            db.execute(f"copy ({sql}) to '{dest}' (format parquet, partition_by(shard),overwrite)")
    marker.write_text(json.dumps(key, indent=2))
