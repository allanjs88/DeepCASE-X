"""Generate this example's training/validation graphs from raw LANL auth events.

No training runs here. Existing output directories are never overwritten.
The native filter scans the raw file; graph_builder.py constructs each graph.
"""

import csv
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

import torch

from .graph_builder import RollingGraph

ROOT = Path(__file__).resolve().parent
from ..paths import project_root

DATA = project_root() / "data/raw/lanl"
EXP1_DATA = project_root() / "data/processed/lanl"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_cache(
    output,
    auth=DATA / "auth.txt",
    fit_limit=45000,
    calibration_limit=5000,
    seed=7,
    fit_end=118080,
    split_time=147600,
    predictions=EXP1_DATA / "predictions_matched.csv",
    vocabulary_path=EXP1_DATA / "vocabulary.json",
    redteam_path=DATA / "redteam.txt",
    development_end=1072594,
):
    # Build a cache of causal graphs for training and validation, using the native filter to scan the raw LANL auth events.
    output = Path(output)
    if not 0 < fit_end < split_time <= development_end:
        raise ValueError("Require 0 < fit_end < split_time <= development_end")

    # Validate the sample limits and output directory.
    if min(fit_limit, calibration_limit) < 1:
        raise ValueError("Sample limits must be positive")
    # Refuse any existing directory, including the cache used by running training.
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    predictions = Path(predictions)
    with predictions.open(newline="") as stream:
        records = [
            r
            for r in csv.DictReader(stream)
            if split_time <= int(r["timestamp"]) <= development_end
        ]
    if not records:
        raise ValueError("No development records in the requested time range")
    records.sort(key=lambda r: int(r["input_line"]))
    selected = {int(r["input_line"]): i for i, r in enumerate(records)}
    if len(selected) != len(records):
        raise ValueError("Duplicate evaluation event IDs")
    vocabulary = json.loads(Path(vocabulary_path).read_text())
    signature = {
        "format": 1,
        "auth": str(Path(auth).resolve()),
        "auth_size": Path(auth).stat().st_size,
        "auth_mtime_ns": Path(auth).stat().st_mtime_ns,
        "predictions_sha256": digest(predictions),
        "vocabulary_sha256": digest(vocabulary_path),
        "redteam_sha256": digest(redteam_path),
        "development_end": development_end,
        "purpose": "training_and_validation_only",
        "fit_limit": fit_limit,
        "calibration_limit": calibration_limit,
        "seed": seed,
        "fit_end": fit_end,
        "split_time": split_time,
        "window": 300,
        "max_context": 20,
        "graph_source_sha256": digest(ROOT / "graph_builder.py"),
        "cache_source_sha256": digest(__file__),
        "filter_source_sha256": digest(ROOT / "phase3_filter.c"),
    }
    cache_path = output / "graphs.pt"
    output.mkdir(parents=True, exist_ok=False)
    intervals = [(0, split_time - 1)]
    intervals += [
        (max(0, int(r["timestamp"]) - 300), int(r["timestamp"])) for r in records
    ]
    merged = []
    for left, right in sorted(intervals):
        if merged and left <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
        else:
            merged.append((left, right))
    ranges_path = output / "ranges.txt"
    ranges_path.write_text("".join(f"{left} {right}\n" for left, right in merged))
    executable = output / "filter"
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-std=c11",
            str(ROOT / "phase3_filter.c"),
            "-o",
            str(executable),
        ],
        check=True,
    )
    redteam = set()
    with Path(redteam_path).open("rb") as stream:
        for line in stream:
            t, user, src, dst = line.strip().split(b",")
            redteam.add((int(t), user, src, dst))
    graph = RollingGraph(max_length=20)
    reservoirs = {"fit": [], "calibration": []}
    seen = {"fit": 0, "calibration": 0}
    limits = {"fit": fit_limit, "calibration": calibration_limit}
    rngs = {"fit": random.Random(seed), "calibration": random.Random(seed + 1)}
    # Keep the historical "test" key so data.load_data can read either cache.
    # Here it contains ONLY development-validation events, never later events.
    test = [None] * len(records)
    group_time = None
    pending = []
    categories_seen = {"<PAD>": 0, "<UNK>": 1}
    token_cache = {}
    start = time.monotonic()
    processed = 0
    stats = None

    # Delay all events at the current timestamp. A target at t sees [t-300, t),
    # excluding itself and every other event at t.
    def flush():
        for event in pending:
            graph.add(*event)
        pending.clear()

    with subprocess.Popen(
        [str(executable), str(auth), str(ranges_path)],
        stdout=subprocess.PIPE,
        bufsize=1024 * 1024,
    ) as process:
        try:
            for raw in process.stdout:
                if raw.startswith(b"#stats\t"):
                    stats = dict(
                        zip(
                            (
                                "physical_rows",
                                "remote_logons",
                                "emitted_rows",
                                "malformed_rows",
                            ),
                            map(int, raw.strip().split(b"\t")[1:]),
                        )
                    )
                    continue
                line_id, raw = raw.split(b"\t", 1)
                line_id = int(line_id)
                row = raw.rstrip(b"\r\n").split(b",")
                timestamp = int(row[0])
                if timestamp != group_time:
                    if group_time is not None:
                        if timestamp - group_time > 300:
                            pending.clear()
                            graph.clear()
                        else:
                            flush()
                    graph.expire(timestamp)
                    group_time = timestamp
                source, destination = row[3], row[4]
                key = (row[5], row[6], row[7], row[8], row[1] != row[2])
                if key not in token_cache:
                    category = "|".join(
                        [x.decode("ascii") for x in key[:4]] + [str(int(key[4]))]
                    )
                    token_cache[key] = (category, vocabulary.get(category, 1))
                category, token = token_cache[key]
                if timestamp < split_time:
                    if category not in categories_seen:
                        categories_seen[category] = len(categories_seen)
                    if (timestamp, row[1], source, destination) in redteam:
                        raise ValueError(
                            "Red Team event in pre-cutoff model/calibration period"
                        )
                    arm = "fit" if timestamp < fit_end else "calibration"
                    seen[arm] += 1
                    # Uniform reservoir sampling, without keeping the full stream.
                    slot = (
                        len(reservoirs[arm])
                        if len(reservoirs[arm]) < limits[arm]
                        else rngs[arm].randrange(seen[arm])
                    )
                    if slot < limits[arm]:
                        snapshot = graph.snapshot(
                            timestamp, source, destination, token, 0
                        )
                        item = (line_id, timestamp, snapshot)
                        if slot == len(reservoirs[arm]):
                            reservoirs[arm].append(item)
                        else:
                            reservoirs[arm][slot] = item
                elif line_id in selected:
                    position = selected[line_id]
                    record = records[position]
                    actual = (
                        timestamp,
                        row[1].decode(),
                        source.decode(),
                        destination.decode(),
                        token,
                    )
                    expected = (
                        int(record["timestamp"]),
                        record["source_user"],
                        record["source_computer"],
                        record["destination_computer"],
                        int(record["event_category_id"]),
                    )
                    if actual != expected:
                        raise ValueError(
                            f"Phase 2 event mismatch at {line_id}: {actual} != {expected}"
                        )
                    label = int((timestamp, row[1], source, destination) in redteam)
                    if label != int(record["redteam_match_for_evaluation"]):
                        raise ValueError(f"Red Team label mismatch at {line_id}")
                    test[position] = graph.snapshot(
                        timestamp, source, destination, token, position
                    )
                pending.append(
                    (timestamp, source, destination, row[1], row[8].decode(), token)
                )
                processed += 1
                if processed % 5000000 == 0:
                    print(
                        f"Graphs: {processed:,} eligible context rows; {sum(x is not None for x in test):,} test snapshots; "
                        f"{(time.monotonic() - start) / 60:.1f} min",
                        flush=True,
                    )
            if process.wait() != 0:
                raise RuntimeError("Native filter failed")
        except BaseException:
            process.terminate()
            raise
    if stats is None or any(x is None for x in test):
        raise RuntimeError("Incomplete stream or missing test snapshots")
    if categories_seen != vocabulary:
        raise ValueError("Training vocabulary differs from saved Phase 1/2 vocabulary")
    for arm, samples in reservoirs.items():
        if len(samples) != limits[arm]:
            raise ValueError(f"Insufficient {arm} events")
        samples.sort(key=lambda item: item[:2])
        for i, (_, _, snapshot) in enumerate(samples):
            snapshot.sample_position = torch.tensor([i])
    cached = dict(
        signature=signature,
        vocabulary=vocabulary,
        records=records,
        test=test,
        **reservoirs,
        audit=dict(
            **stats, reservoir_population=seen, elapsed_seconds=time.monotonic() - start
        ),
    )
    torch.save(cached, output / "graphs.pt.tmp")
    (output / "graphs.pt.tmp").replace(cache_path)
    (output / "audit.json").write_text(
        json.dumps(dict(signature=signature, **cached["audit"]), indent=2)
    )
    print(f"Saved causal graph cache to {cache_path}", flush=True)
    return cached


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP1_DATA / "graph_cache")
    parser.add_argument("--auth", type=Path, default=DATA / "auth.txt")
    parser.add_argument("--redteam", type=Path, default=DATA / "redteam.txt")
    parser.add_argument(
        "--predictions",
        type=Path,
        default=EXP1_DATA / "predictions_matched.csv",
    )
    parser.add_argument(
        "--vocabulary",
        type=Path,
        default=EXP1_DATA / "vocabulary.json",
    )
    parser.add_argument("--fit-limit", type=int, default=45000)
    parser.add_argument("--calibration-limit", type=int, default=5000)
    parser.add_argument("--fit-end", type=int, default=118080)
    parser.add_argument("--split-time", type=int, default=147600)
    parser.add_argument("--development-end", type=int, default=1072594)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    # Limit PyTorch to 2 threads to avoid oversubscription when training with multiple GPUs.
    torch.set_num_threads(2)

    cache = build_cache(
        args.output.resolve(),
        auth=args.auth,
        predictions=args.predictions,
        vocabulary_path=args.vocabulary,
        redteam_path=args.redteam,
        fit_limit=args.fit_limit, calibration_limit=args.calibration_limit,
        fit_end=args.fit_end, split_time=args.split_time,
        development_end=args.development_end, seed=args.seed,
    )
    print(f"Training graphs: {len(cache['fit']):,}")
    print(f"Calibration graphs: {len(cache['calibration']):,}")
    print(f"Development-validation graphs: {len(cache['test']):,}")
    print("Example graph:", cache["fit"][0][2])


if __name__ == "__main__":
    main()
