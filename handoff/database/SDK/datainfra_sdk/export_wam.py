"""Generate a WAM sources YAML from versioned, read-only episode results."""

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import psycopg2
import yaml
from psycopg2 import sql
from psycopg2.extras import Json

from .config import settings
from .definition import Version


def predicates(version, filters, minimum=(), maximum=()):
    """Compare scalar columns by equality, and JSONB columns by containment."""
    columns = {c.name: c.type for c in version.columns}
    if columns.get("is_trainable") != "boolean" or columns.get("split") != "text":
        raise ValueError("Version must declare is_trainable (boolean) and split (text)")
    if not isinstance(filters, dict):
        raise TypeError("--where expects a JSON object")
    terms = [
        sql.SQL("{} IS TRUE").format(sql.Identifier(version.physical("is_trainable")))
    ]
    values = []
    for name, value in filters.items():
        if name not in columns or name in ("is_trainable", "split"):
            raise ValueError(
                f"Unsupported filter: {name}. Eligibility and split are managed by the exporter."
            )
        field = sql.Identifier(version.physical(name))
        if value is None:
            terms.append(sql.SQL("{} IS NULL").format(field))
        elif columns[name] == "jsonb":
            terms.append(sql.SQL("{} @> %s::jsonb").format(field))
            values.append(Json(value))
        elif isinstance(value, list):
            if not value or any(
                v is None or isinstance(v, (list, dict)) for v in value
            ):
                raise ValueError(
                    f"Expected a nonempty list of scalar alternatives for {name}"
                )
            terms.append(sql.SQL("{} = ANY(%s)").format(field))
            values.append(value)
        else:
            terms.append(sql.SQL("{} = %s").format(field))
            values.append(value)
    for pairs, op in ((minimum, ">="), (maximum, "<=")):
        for path, bound in pairs:
            name, *keys = path.split(".")
            value = float(bound)
            if (
                not math.isfinite(value)
                or name not in columns
                or any(not k for k in keys)
            ):
                raise ValueError(f"Invalid numeric bound: {path}, {bound}")
            field = sql.Identifier(version.physical(name))
            if columns[name] == "jsonb" and keys:
                # Unmeasured, JSON null and nonnumeric entries must not pass a score threshold.
                term = sql.SQL(
                    "CASE WHEN jsonb_typeof({0} #> %s::text[]) = 'number' "
                    "THEN ({0} #>> %s::text[])::numeric END"
                ).format(field)
                values.extend([keys, keys])
            elif (
                columns[name]
                in ("integer", "bigint", "numeric", "real", "double precision")
                and not keys
            ):
                term = field
            else:
                raise ValueError(
                    f"Expected a numeric column or a numeric JSONB path: {path}"
                )
            terms.append(sql.SQL("{} {} %s").format(term, sql.SQL(op)))
            values.append(value)
    return sql.SQL(" AND ").join(terms), values


def read_selection(conn, version, dataset, filters, parent, minimum=(), maximum=()):
    """Validate the whole dataset in the same snapshot used to evaluate filters."""
    predicate, params = predicates(version, filters, minimum, maximum)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT created_data_columns FROM public.version_info WHERE version_key=%s",
            (version.key,),
        )
        definition = cur.fetchone()
        if not definition or definition[0] != [c.name for c in version.columns]:
            raise ValueError(
                f"{version.key} is missing or its registered columns differ from the manifest"
            )
        query = sql.SQL("""
            SELECT lerobot_path, in_lerobot_episode_id, {split}, {complete}, {eligible}, ({predicate})
            FROM public.data WHERE dataset_name=%s
        """).format(
            split=sql.Identifier(version.physical("split")),
            complete=sql.Identifier(version.key),
            eligible=sql.Identifier(version.physical("is_trainable")),
            predicate=predicate,
        )
        cur.execute(query, [*params, dataset])
        seen, partitioned, selected = (
            set(),
            set(),
            defaultdict(lambda: {"train": [], "validation": []}),
        )
        for root, eid, split, complete, eligible, hit in cur:
            key = (root, eid)
            if key in seen or complete is not True or eligible is None:
                raise ValueError(f"Duplicate episode or incomplete QC result: {key}")
            seen.add(key)
            if split != parent.get(key) or (eligible and split is None):
                raise ValueError(f"Database and parent WAM split disagree: {key}")
            if split is not None:
                partitioned.add(key)
            if hit:
                selected[root][split].append(eid)
    if partitioned != parent.keys():
        raise ValueError("Database does not cover the frozen parent WAM episode set")
    return selected


def parent_partition(release):
    partition = {}
    for row in json.loads((release / "split.json").read_bytes())["roots"]:
        for name in ("train", "validation"):
            for eid in row[name + "_episodes"]:
                key = (row["root"], eid)
                if key in partition:
                    raise ValueError(f"Duplicate episode in parent split: {key}")
                partition[key] = name
    if not partition:
        raise ValueError("Empty parent WAM split")
    return partition


def render(release, selected):
    """Only narrow episode lists. All reading and normalization settings come from this release."""
    config = yaml.safe_load((release / "action_datasets.yaml").read_bytes())
    sources, used, counts = [], set(), Counter()
    for source in config["sources"]:
        roots = source["roots"]
        included = [root for root in roots if root in selected]
        if not included:
            continue
        if used.intersection(included) or len(set(included)) != len(included):
            raise ValueError("Ambiguous root ownership in WAM sources")
        used.update(included)
        episodes = {}
        for root in included:
            episodes[root] = {}
            for part, ids in selected[root].items():
                ordered = sorted(ids)
                if "episodes" in source and not set(ids) <= set(
                    source["episodes"][root][part]
                ):
                    raise ValueError(
                        f"Filtered episode outside parent YAML: {root}, {part}"
                    )
                episodes[root][part] = ordered
                counts[part] += len(ids)
        result = {**source, "roots": included, "episodes": episodes}
        if "required_train_episodes" in source:
            required = source["required_train_episodes"]
            result["required_train_episodes"] = {
                root: sorted(
                    set(required.get(root, ())).intersection(episodes[root]["train"])
                )
                for root in included
            }
        sources.append(result)
    if used != selected.keys() or not counts["train"] or not counts["validation"]:
        raise ValueError(
            "Selection requires known source roots and at least one train and one validation episode"
        )
    return {**config, "sources": sources}, counts


def write_yaml(path, config):
    # Publish a complete new file. A rerun cannot replace a colleague's existing recipe.
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "recipe.yaml"
        with staged.open("w", encoding="utf-8") as stream:
            yaml.safe_dump(config, stream, sort_keys=False)
        os.link(staged, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", type=Path, required=True, help="SDK version manifest"
    )
    parser.add_argument(
        "--release",
        type=Path,
        required=True,
        help="Directory of action_datasets.yaml and split.json",
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--env", choices=("test_env", "production_env"), default="test_env"
    )
    parser.add_argument("--reader-config", type=Path)
    parser.add_argument(
        "--where",
        type=json.loads,
        default={},
        help="JSON object of additional AND conditions",
    )
    parser.add_argument(
        "--min", action="append", nargs=2, default=[], metavar=("FIELD.PATH", "VALUE")
    )
    parser.add_argument(
        "--max", action="append", nargs=2, default=[], metavar=("FIELD.PATH", "VALUE")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    version = Version.load(args.version)
    parent = parent_partition(args.release)
    with closing(
        psycopg2.connect(**settings(args.env, args.reader_config, reader=True))
    ) as conn:
        conn.set_session(readonly=True, isolation_level="REPEATABLE READ")
        with conn:
            selected = read_selection(
                conn, version, args.dataset, args.where, parent, args.min, args.max
            )
    config, counts = render(args.release, selected)
    write_yaml(args.output, config)
    print(f"{args.output}: {counts['train']} train, {counts['validation']} validation")


if __name__ == "__main__":
    main()
