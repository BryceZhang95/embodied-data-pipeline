"""Export a frozen train/validation pair of WAM episode lists from PostgreSQL."""
import argparse
import json
import os
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import psycopg2
from psycopg2 import sql

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "SDK"))
from datainfra_sdk.config import settings
from datainfra_sdk.definition import Version
from datainfra_sdk.export_wam import predicates

SPLITS = ("train", "validation")


def query_records(conn, version, dataset, where, minimum=(), maximum=()):
    """Use DB episode IDs, group by physical LeRobot root, preserve the stored split."""
    condition, params = predicates(version, where, minimum, maximum)
    query = sql.SQL("""
        SELECT {split}, lerobot_path, lerobot_uuid::text,
               array_agg(in_lerobot_episode_id ORDER BY in_lerobot_episode_id)
        FROM public.data
        WHERE dataset_name = %s AND {condition}
        GROUP BY {split}, lerobot_path, lerobot_uuid
        ORDER BY {split}, lerobot_path
    """).format(split=sql.Identifier(version.physical("split")), condition=condition)
    result = {part: [] for part in SPLITS}
    identifiers, members = {}, set()
    with conn.cursor() as cur:
        cur.execute(query, [dataset, *params])
        for part, root, uuid, ids in cur:
            if part not in result or not root or not uuid:
                raise ValueError(f"Incomplete root identity or split: {root}, {part}")
            if identifiers.setdefault(root, uuid) != uuid:
                raise ValueError(f"Multiple LeRobot IDs at {root}")
            for eid in ids:
                if type(eid) is not int or eid < 0 or (root, eid) in members:
                    raise ValueError(f"Invalid or duplicate episode: {root}, {eid}")
                members.add((root, eid))
            result[part].append(dict(lerobot_uuid=uuid, lerobot_path=root,
                                     dataset_name=dataset, episodes=ids))
    if not members:
        raise ValueError(f"No trainable episodes matched {dataset} and these filters")
    return result


def write_records(directory, records):
    directory.mkdir()
    for part, rows in records.items():
        (directory / f"{part}.json").write_text(
            "[\n" + ",\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n]\n",
            encoding="utf-8",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", help="dataset handoff config.json")
    p.add_argument("--where", type=json.loads, default={}, help='Additional conditions, e.g. {"effector_type":"gripper"}')
    for flag in ("--min", "--max"):
        p.add_argument(flag, action="append", nargs=2, default=[], metavar=("FIELD.PATH", "VALUE"))
    p.add_argument("--env", choices=("test_env", "production_env"), default="production_env")
    p.add_argument("--reader-config", type=Path, default=os.environ.get("DATAINFRA_READER_CONFIG"))
    p.add_argument("--output", type=Path, required=True, help="New output directory")
    args = p.parse_args()
    cfg_path = Path(args.dataset)
    cfg = json.loads(cfg_path.read_bytes())
    version = Version.load(cfg_path.parent / cfg["manifest"])
    if args.output.exists():
        p.error(f"Output already exists: {args.output}")
    with closing(psycopg2.connect(**settings(args.env, args.reader_config, reader=True))) as conn:
        conn.set_session(readonly=True, isolation_level="REPEATABLE READ")
        records = query_records(conn, version, cfg["dataset"], args.where, args.min, args.max)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "manifest"
        write_records(staged, records)
        staged.rename(args.output)
    for part, rows in records.items():
        print(f"{args.output}/{part}.json: {len(rows)} roots, {sum(len(r['episodes']) for r in rows)} episodes")


if __name__ == "__main__":
    main()
