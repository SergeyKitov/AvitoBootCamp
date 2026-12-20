"""Verify ranking, catalog eligibility and both output files against raw inputs."""

import csv
import json
import logging
from pathlib import Path

from .config import FILES, Config
from .data import connect


def prediction_dir(cfg: Config, observed_only: bool) -> Path:
    """Keep the original score audit and the stricter policy in separate files."""
    return cfg.out / "observed" if observed_only else cfg.out


def validate(cfg: Config, directory: Path, *, observed_only: bool = False) -> None:
    """Compare every CSV row to its ranked scores and rescan raw catalog/contact exclusions."""
    with connect(cfg) as db:
        folder = prediction_dir(cfg, observed_only)
        db.read_parquet(str(folder / "audit.parquet")).create_view("audit")
        if observed_only:
            db.execute(f"""create temp table allowed as select * from catalog semi join
            (select distinct item_id from history where event_time_offset_us <= {cfg.cutoff_us})
            using(item_id)""")
        else:
            db.execute("create temp view allowed as select * from catalog")

        def check(sql: str, reason: str) -> None:
            if db.execute(sql).fetchone()[0]:
                raise ValueError(reason)

        db.execute("""create temp table q as select idx,request_id,user_id,anchor_item_id,
            microcat_id,region_id from (select row_number() over()-1 idx,* from requests_extra)
            left join catalog on item_id=anchor_item_id""")
        check("select count(*) from q where region_id is null or microcat_id is null", "Bad anchor")
        db.execute(f"""create temp table prior as select distinct user_id,item_id,microcat_id,region_id
            from (select item_id,user_id from history where event_type='first_text_message'
            and event_time_offset_us<={cfg.cutoff_us}) join catalog using(item_id)""")
        check(
            """select count(*) from audit a left join q using(idx)
            left join allowed c on a.item_id=c.item_id
            left join prior p on q.user_id=p.user_id and a.item_id=p.item_id
            where q.idx is null or a.item_id=q.anchor_item_id or c.item_id is null
            or c.microcat_id is distinct from q.microcat_id or c.region_id is distinct from q.region_id
            or p.user_id is not null or not isfinite(score) or score is null""",
            "Ineligible item",
        )
        check(
            """select count(*) from (select rank,row_number() over(partition by idx order by score desc,item_id) expected
            from audit) where rank is distinct from expected""",
            "Invalid score order",
        )
        db.execute("""create temp table expected as
            with sizes as (select microcat_id,region_id,count(*) n from allowed group by all),
            counts as (select q.idx,coalesce(n,0)-cast(a.item_id is not null as int)-count(p.item_id) eligible from q
                left join sizes using(microcat_id,region_id)
                left join allowed a on q.anchor_item_id=a.item_id
                left join prior p on q.user_id=p.user_id and q.microcat_id=p.microcat_id
                and q.region_id=p.region_id and q.anchor_item_id!=p.item_id group by q.idx,n,a.item_id),
            answers as (select idx,string_agg(item_id::varchar,' ' order by rank) ids,
                count(*) actual,count(distinct item_id) unique_count from audit group by idx)
            select request_id,coalesce(ids,'') ids,eligible,coalesce(actual,0) actual,
            coalesce(unique_count,0) unique_count from q join counts using(idx) left join answers using(idx)""")
        check(
            """select count(*) from expected where actual!=unique_count
              or actual!=least(eligible,10)""",
            "Invalid recommendation count or duplicate",
        )
        if observed_only:
            pairs = json.loads((folder / "scan.json").read_text())["pairs"]
            if db.execute("select sum(eligible) from expected").fetchone()[0] != pairs:
                raise ValueError("Observed scan volume mismatch")
        for name in FILES[2:]:
            path = directory / (name.replace("requests", "answer") + ".csv")
            if name == "requests" and path.stat().st_size > 5_000_000:
                raise ValueError("Submission exceeds 5 MB")
            with path.open(encoding="utf-8", newline="") as file:
                reader = csv.reader(file, strict=True)
                if next(reader, None) != ["request_id", "item_ids"]:
                    raise ValueError("Invalid CSV header")
                cursor = db.execute(f"""select request_id,ids from
                    (select row_number() over() pos,request_id from {name})
                    left join expected using(request_id) order by pos""")
                count = 0
                while rows := cursor.fetchmany(8192):
                    for row in rows:
                        count += 1
                        if next(reader, None) != list(row):
                            raise ValueError(f"{name} row {count}: CSV and audit differ")
                if next(reader, None) is not None:
                    raise ValueError("Unexpected trailing rows")
                logging.info("Verified %s: %d rows, %d bytes", path, count, path.stat().st_size)
