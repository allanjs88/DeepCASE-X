"""Full LANL prefixes in five-minute shards with full 300-second lookback."""

import io
import math
import os
import shutil
import subprocess
import zlib
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from .preprocessing.graph_builder import RollingGraph

DAY = 1440
ENDS = {"A": 41 * 60, "B": 7 * DAY, "C": 30 * DAY}
VALID = (30 * DAY, 35 * DAY)
WIDTH = 5


def index_auth(auth, out):
    """Each index row contains time, byte offset, preceding rows and eligible count."""
    index_file = out / "minutes.txt"
    if not index_file.exists():
        source = Path(__file__).parent / "preprocessing/exp6_index.c"
        subprocess.run(
            ["gcc", "-O3", str(source), "-o", str(out / "indexer")], check=True
        )
        tmp = out / "minutes.tmp"
        with tmp.open("wb") as f:
            subprocess.run(
                [str(out / "indexer"), str(auth), str(out / "categories.txt")],
                stdout=f,
                check=True,
            )
        tmp.replace(index_file)
    lines = [list(map(int, row.split())) for row in index_file.read_text().splitlines()]
    if lines[-1][1] != auth.stat().st_size or lines[-1][0] < 58 * 86400:
        raise ValueError("Incomplete 58-day index")
    index = {row[0] // 60: row for row in lines}
    for i in reversed(range(58 * DAY)):
        if i not in index:
            index[i] = index[i + 1]
    categories = [
        line.split(" ", 1) for line in (out / "categories.txt").read_text().splitlines()
    ]
    return index, categories


def vocabulary(categories, end):
    return {
        "<PAD>": 0,
        "<UNK>": 1,
        **{name: i + 2 for i, (t, name) in enumerate(categories) if int(t) < end * 60},
    }


class PackedHistory(RollingGraph):
    """Only store tensors actually consumed by HybridContextBuilder."""

    def __init__(self):
        super().__init__()
        self.neighbors = {}
        self.nodes = {}

    def expire(self, t):
        super().expire(t)
        self.nodes.clear()
        self.neighbors.clear()

    def node(self, host, t):
        if host not in self.nodes:
            tokens = [v for time, v in self.history[host] if time >= t - 300]
            self.nodes[host] = (
                tokens + [0] * (10 - len(tokens)),
                [
                    math.log1p(n)
                    for n in (
                        self.out_count[host],
                        self.in_count[host],
                        len(self.out_neighbors[host]),
                        len(self.in_neighbors[host]),
                    )
                ],
            )
        return self.nodes[host]

    def append(self, buf, t, src, dst, token):
        hosts = {src, dst}
        for host in (src, dst):
            if host not in self.neighbors:
                self.neighbors[host] = self._ranked_neighbors(
                    host, False, t
                ) + self._ranked_neighbors(host, True, t)
            hosts.update(self.neighbors[host])
        hosts = sorted(hosts)
        ids = {host: i for i, host in enumerate(hosts)}
        for host in hosts:
            seq, x = self.node(host, t)
            buf["seq"].append(seq)
            buf["x"].append(x)
        edges = []
        for a in hosts:
            for b in self.out_neighbors[a].intersection(ids):
                state = self.pairs[a, b]
                edges.append((-len(state["times"]), a, b))
        edges.sort()
        edges = edges[: self.max_edges]
        buf["edges"].extend((ids[a], ids[b]) for _, a, b in edges)
        buf["meta"].append((len(hosts), len(edges), ids[src], ids[dst], token))
        buf["attr"].append(self._pair_attr(self.pairs.get((src, dst)), t))


def pack(auth, minute, position, expected, vocab):
    start = minute * 60
    history = PackedHistory()
    buf = {k: [] for k in ("seq", "x", "edges", "meta", "attr")}
    pending = []
    previous = None
    with Path(auth).open("rb") as stream:
        stream.seek(position)
        for raw in stream:
            t = int(raw.partition(b",")[0])
            if t >= start + WIDTH * 60:
                break
            if t < start - 300 or b",LogOn," not in raw:
                continue
            _, user, other, src, dst, method, kind, action, outcome = (
                raw.rstrip().split(b",")
            )
            if (
                action != b"LogOn"
                or src == dst
                or src in (b"", b"?")
                or dst in (b"", b"?")
            ):
                continue
            if t != previous:
                for event in pending:
                    history.add(*event)
                pending.clear()
                history.expire(t)
                previous = t
            name = b"|".join(
                [method, kind, action, outcome, b"1" if user != other else b"0"]
            ).decode()
            token = vocab[name]
            pending.append((t, src, dst, user, outcome.decode(), token))
            if t >= start:
                history.append(buf, t, src, dst, token)
    if len(buf["meta"]) != expected:
        raise ValueError(f"Input count mismatch at minute {minute}")
    return {
        k: np.asarray(
            v, dtype={"x": "f4", "attr": "f4", "edges": "u1"}.get(k, "u2")
        ).reshape(-1, {"edges": 2, "x": 4, "attr": 4, "meta": 5, "seq": 10}[k])
        for k, v in buf.items()
    }


class Shards:
    def __init__(self, auth, out, index, categories):
        self.auth = auth
        self.out = out / "cache"
        self.out.mkdir(exist_ok=True)
        self.index = index
        self.vocab = vocabulary(categories, 58 * DAY)

    def __getitem__(self, minute):
        path = self.out / f"{minute:05d}.z"
        if not path.exists():
            data = pack(
                self.auth,
                minute,
                self.index[max(minute - 5, 0)][1],
                self.index[minute + WIDTH][3] - self.index[minute][3],
                self.vocab,
            )
            raw = io.BytesIO()
            np.savez(raw, **data)
            if shutil.disk_usage(self.out).free < 15 * 1024**3:
                raise OSError("Paused with less than 15 GiB available")
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(zlib.compress(raw.getvalue(), 1))
            tmp.replace(path)
        return str(path)


def batches(data, features, size):
    meta = data["meta"].astype(np.int64)
    n = e = 0
    for i in range(0, len(meta), size):
        counts, ec, src, dst, y = meta[i : i + size].T
        offsets = counts.cumsum() - counts
        nn = n + counts.sum()
        ee = e + ec.sum()
        seq = data["seq"][n:nn].astype(np.int64)
        # Tokens are numbered by chronological first appearance. Future types are unknown.
        seq[seq >= features] = 1
        edges = data["edges"][e:ee].astype(np.int64) + np.repeat(offsets, ec)[:, None]
        yield Data(
            sequence=torch.from_numpy(seq),
            lengths=torch.from_numpy((seq != 0).sum(1)),
            x=torch.from_numpy(data["x"][n:nn]),
            edge_index=torch.from_numpy(edges.T.copy()),
            target_index=torch.from_numpy(np.stack([src + offsets, dst + offsets])),
            target_attr=torch.from_numpy(data["attr"][i : i + size]),
            y=torch.from_numpy(np.where(y >= features, 1, y)),
        )
        n, e = nn, ee


def unpack(path):
    with np.load(
        io.BytesIO(zlib.decompress(Path(path).read_bytes())), allow_pickle=False
    ) as archive:
        return dict(archive)
