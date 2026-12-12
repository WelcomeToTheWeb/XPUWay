#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cut a qwen4exp GGUF (Qwen4-35B-A3B, Qwen3.8-Flash-Next) into the two halves of the tensor-parallel layout.

Each GPU of the layout runs every layer on half of every projection's width: half the attention heads (and its KV
head), half the GDN heads (with their conv channels and state), half of every expert's and the shared expert's FFN
width.  Its half is an ordinary GGUF whose metadata says the halved shape, so the engine built for the halved geometry
(-DSTRATA_GEOMETRY=qwen4_35b_a3b_tp2 or flash_next_tp2) loads it with its usual loaders; the window adds the two GPUs' partial sums
after each mixer and FFN (kernels/tp_exchange.hpp).

  tp_shard.py SRC-00001-of-0000N.gguf OUTDIR      writes OUTDIR/tp2-r0/ and OUTDIR/tp2-r1/ (every shard of SRC)
  tp_shard.py --verify SRC-00001-of-0000N.gguf OUTDIR   rebuilds each cut tensor from both halves, compares bytes

The cuts follow the kernels' head maps: GDN value head h reads key head h % HK, so GPU c keeps key heads
[c*HK/2, (c+1)*HK/2) and the value heads whose key head is one of them (two runs when HV = 2 HK); its local value head
j then reads local key head j % (HK/2), as the kernels compute.  Attention query head h reads KV head h / (NH/NKV),
so GPU c keeps query heads [c*NH/2, ...) and KV heads [c*NKV/2, ...).  Projections into the residual (ssm_out,
attn_output, the down rows) keep their input columns of the GPU's heads / FFN half: their outputs are partial sums.
Everything else (embeddings, norms, hyper-connections, router, PLE, indexer, head) is copied whole.
"""
from __future__ import annotations

import argparse
import mmap
import os
import pathlib
import re
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import BLOCK_GEOMETRY, GGUFFile  # noqa: E402

SIZE = 2
HALVED = ("attention.head_count", "attention.head_count_kv", "ssm.group_count", "ssm.time_step_rank",
          "ssm.inner_size", "expert_feed_forward_length", "expert_shared_feed_forward_length")
META_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
META_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class Shape:
    """The model's head layout, from the source's metadata."""

    def __init__(self, meta: dict):
        a = meta["general.architecture"]
        if a != "qwen4exp":
            raise SystemExit(f"tp_shard: {a} files are not supported (qwen4exp only)")
        u = lambda k: int(meta[f"{a}.{k}"])  # noqa: E731
        self.arch = a
        self.hk, self.hv = u("ssm.group_count"), u("ssm.time_step_rank")
        self.ds = u("ssm.state_size")
        self.nh, self.nkv = u("attention.head_count"), u("attention.head_count_kv")
        self.hd = u("attention.key_length")
        self.ff, self.ffs = u("expert_feed_forward_length"), u("expert_shared_feed_forward_length")
        if self.hk % SIZE or self.hv % self.hk or self.nh % SIZE or self.nkv % SIZE or self.ff % SIZE or \
                self.ffs % SIZE or u("ssm.inner_size") != self.hv * self.ds:
            raise SystemExit("tp_shard: the heads or widths do not halve")

    def kheads(self, c: int) -> list[int]:
        n = self.hk // SIZE
        return list(range(c * n, (c + 1) * n))

    def vheads(self, c: int) -> list[int]:
        own = set(self.kheads(c))
        return [h for h in range(self.hv) if h % self.hk in own]


def runs(items: list[int]) -> list[tuple[int, int]]:
    """Ascending indices as (first, count) runs."""
    out: list[tuple[int, int]] = []
    for i in items:
        if out and out[-1][0] + out[-1][1] == i:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((i, 1))
    return out


def heads_rows(heads: list[int], width: int, base: int = 0) -> list[int]:
    return [base + h * width + i for h in heads for i in range(width)]


def rule(name: str, shape: list[int], s: Shape, c: int):
    """('rows', [row indices of dim 1]) / ('cols', [element indices of dim 0]) / ('elems', [...]) / None (whole)."""
    m = re.match(r"blk\.\d+\.(.+)$", name)
    if not m:
        return None
    t = m.group(1)
    kh, vh = s.kheads(c), s.vheads(c)
    qk = s.hk * s.ds
    if t == "attn_qkv_gate.weight":
        vd = s.hv * s.ds
        return "rows", (heads_rows(kh, s.ds) + heads_rows(kh, s.ds, qk) + heads_rows(vh, s.ds, 2 * qk) +
                        heads_rows(vh, s.ds, 2 * qk + vd))
    if t == "ssm_beta_alpha.weight":
        return "rows", vh + [s.hv + h for h in vh]
    # Flash-Next's files keep the gate and the two step projections as tensors of their own
    if t == "attn_qkv.weight":
        return "rows", heads_rows(kh, s.ds) + heads_rows(kh, s.ds, qk) + heads_rows(vh, s.ds, 2 * qk)
    if t == "attn_gate.weight":
        return "rows", heads_rows(vh, s.ds)
    if t in ("ssm_alpha.weight", "ssm_beta.weight"):
        return "rows", vh
    if t == "ssm_conv1d.weight":   # [d_conv, channels]: a row a channel
        return "rows", heads_rows(kh, s.ds) + heads_rows(kh, s.ds, qk) + heads_rows(vh, s.ds, 2 * qk)
    if t in ("ssm_a", "ssm_dt.bias"):
        return "elems", vh
    if t == "ssm_out.weight":
        return "cols", heads_rows(vh, s.ds)
    qh = list(range(c * s.nh // SIZE, (c + 1) * s.nh // SIZE))
    kv = list(range(c * s.nkv // SIZE, (c + 1) * s.nkv // SIZE))
    if t == "attn_q.weight":   # each head's q rows then its gate rows
        return "rows", heads_rows(qh, 2 * s.hd)
    if t in ("attn_k.weight", "attn_v.weight"):
        return "rows", heads_rows(kv, s.hd)
    if t == "attn_output.weight":
        return "cols", heads_rows(qh, s.hd)
    if t in ("ffn_gate_shexp.weight", "ffn_up_shexp.weight"):
        h = s.ffs // SIZE
        return "rows", list(range(c * h, (c + 1) * h))
    if t == "ffn_down_shexp.weight":
        h = s.ffs // SIZE
        return "cols", list(range(c * h, (c + 1) * h))
    if t in ("ffn_gate_exps.weight", "ffn_up_exps.weight"):
        h = s.ff // SIZE
        return "rows", list(range(c * h, (c + 1) * h))
    if t == "ffn_down_exps.weight":
        h = s.ff // SIZE
        return "cols", list(range(c * h, (c + 1) * h))
    return None


def geometry(t) -> tuple[int, int]:
    g = BLOCK_GEOMETRY.get(t.type_name)
    if g is None:
        raise SystemExit(f"tp_shard: {t.name}: type {t.type_name} has no known block size")
    return g


def cut_plan(t, s: Shape, c: int):
    """The output shape and the list of (source byte offset, length) pieces, in order."""
    r = rule(t.name, t.shape, s, c)
    be, bb = geometry(t)
    row_bytes = t.shape[0] // be * bb
    outer = 1
    for d in t.shape[2:]:
        outer *= d
    if r is None:
        return list(t.shape), [(0, t.expected_bytes())]
    kind, idx = r
    if kind == "elems":
        if len(t.shape) != 1 or be != 1:
            raise SystemExit(f"tp_shard: {t.name}: expected a 1-D unquantized vector")
        return [len(idx)], [(f * bb, n * bb) for f, n in runs(idx)]
    rows = t.shape[1] if len(t.shape) > 1 else 1
    if kind == "rows":
        if len(t.shape) < 2 or max(idx) >= rows:
            raise SystemExit(f"tp_shard: {t.name}: shape {t.shape} does not match the head layout")
        pieces = [(o * rows * row_bytes + f * row_bytes, n * row_bytes) for o in range(outer) for f, n in runs(idx)]
        return [t.shape[0], len(idx)] + list(t.shape[2:]), pieces
    # cols: within every row, whole blocks
    if max(idx) >= t.shape[0] or any(f % be or n % be for f, n in runs(idx)):
        raise SystemExit(f"tp_shard: {t.name}: the column cut is not whole {be}-value blocks")
    col = [(f // be * bb, n // be * bb) for f, n in runs(idx)]
    return [len(idx)] + list(t.shape[1:]), ("cols", outer * rows, row_bytes, col)


def extract(mm, base: int, pieces) -> bytes:
    """The bytes of a cut, from the source tensor at `base` (pieces as cut_plan gives them)."""
    if isinstance(pieces, tuple):   # a column cut: every row's byte runs, through a 2-D view
        _, nrows, row_bytes, col = pieces
        a = np.frombuffer(mm, dtype=np.uint8, count=nrows * row_bytes, offset=base).reshape(nrows, row_bytes)
        return np.concatenate([a[:, f:f + n] for f, n in col], axis=1).tobytes()
    return b"".join(mm[base + o:base + o + n] for o, n in pieces)


def cut_bytes(pieces) -> int:
    if isinstance(pieces, tuple):
        return pieces[1] * sum(n for _, n in pieces[3])
    return sum(n for _, n in pieces)


def raw_meta(path: pathlib.Path):
    """The header's metadata entries as (key, type, raw value bytes), and the tensor count."""
    with path.open("rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    pos = 0

    def take(n):
        nonlocal pos
        b = mm[pos:pos + n]
        pos += n
        return b

    def value_bytes(t):
        if t == 8:
            (n,) = struct.unpack("<Q", mm[pos:pos + 8])
            return take(8 + n)
        if t == 9:
            et, count = struct.unpack("<IQ", mm[pos:pos + 12])
            start = pos
            take(12)
            for _ in range(count):
                value_bytes(et)
            return mm[start:pos]
        return take(META_SIZE[t])

    magic, ver, n_t, n_kv = struct.unpack("<IIQQ", take(24))
    out = []
    for _ in range(n_kv):
        (n,) = struct.unpack("<Q", take(8))
        key = take(n).decode()
        (t,) = struct.unpack("<I", take(4))
        out.append((key, t, value_bytes(t)))
    mm.close()
    return out


def kv(key: str, t: int, raw: bytes) -> bytes:
    k = key.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", t) + raw


def shards_of(first: pathlib.Path) -> list[pathlib.Path]:
    m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", first.name)
    if not m:
        return [first]
    n = int(m.group(2))
    return [first.with_name(f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]


def write_half(src: pathlib.Path, dst: pathlib.Path, s: Shape, c: int, source_name: str) -> int:
    g = GGUFFile(src)
    meta = raw_meta(src)
    entries = []
    for key, t, raw in meta:
        if any(key == f"{s.arch}.{h}" for h in HALVED):
            (v,) = struct.unpack("<" + META_FMT[t], raw)
            raw = struct.pack("<" + META_FMT[t], v // SIZE)
        entries.append(kv(key, t, raw))
    for key, val in (("xestrata.tp.rank", c), ("xestrata.tp.size", SIZE)):
        entries.append(kv(key, 4, struct.pack("<I", val)))
    b = source_name.encode()
    entries.append(kv("xestrata.tp.source", 8, struct.pack("<Q", len(b)) + b))
    align = g.alignment
    plans = []
    infos = bytearray()
    off = 0
    for t in g.tensors:
        shape, pieces = cut_plan(t, s, c)
        size = cut_bytes(pieces)
        plans.append((t, pieces, size))
        nm = t.name.encode()
        infos += struct.pack("<Q", len(nm)) + nm + struct.pack("<I", len(shape))
        infos += struct.pack(f"<{len(shape)}Q", *shape) + struct.pack("<IQ", t.type_id, off)
        off = (off + size + align - 1) // align * align
    head = struct.pack("<IIQQ", 0x46554747, 3, len(g.tensors), len(entries)) + b"".join(entries) + bytes(infos)
    head += b"\0" * ((-len(head)) % align)
    tmp = dst.with_name(dst.name + ".part")
    with src.open("rb") as fh, tmp.open("wb") as out:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        out.write(head)
        for t, pieces, size in plans:
            out.write(extract(mm, g.data_start + t.offset, pieces))
            out.write(b"\0" * ((-size) % align))
        mm.close()
    os.replace(tmp, dst)
    return off


def verify(src: pathlib.Path, halves: list[pathlib.Path], s: Shape) -> int:
    g = GGUFFile(src)
    h = [GGUFFile(p) for p in halves]
    by = [{t.name: t for t in x.tensors} for x in h]
    bad = cut = 0
    with src.open("rb") as f0, halves[0].open("rb") as f1, halves[1].open("rb") as f2:
        ms = [mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) for f in (f0, f1, f2)]
        for t in g.tensors:
            for c in range(SIZE):
                shape, pieces = cut_plan(t, s, c)
                ht = by[c].get(t.name)
                if ht is None or ht.shape != shape or ht.type_id != t.type_id:
                    print(f"  {t.name}: half {c} missing or shaped {ht and ht.shape} (want {shape})")
                    bad += 1
                    continue
                want = extract(ms[0], g.data_start + t.offset, pieces)
                start = h[c].data_start + ht.offset
                if ms[1 + c][start:start + len(want)] != want:
                    print(f"  {t.name}: half {c} bytes differ")
                    bad += 1
            if rule(t.name, t.shape, s, 0) is not None:
                cut += 1
                # the two halves cover the source exactly once (each index in one half)
                for c0 in (0,):
                    r0, r1 = rule(t.name, t.shape, s, c0)[1], rule(t.name, t.shape, s, 1)[1]
                    if sorted(r0 + r1) != list(range(len(r0) + len(r1))):
                        print(f"  {t.name}: the halves do not partition it")
                        bad += 1
        for m in ms:
            m.close()
    print(f"{src.name}: {len(g.tensors)} tensors, {cut} cut, {bad} problems")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("src", type=pathlib.Path)
    ap.add_argument("outdir", type=pathlib.Path)
    a = ap.parse_args()
    files = shards_of(a.src)
    s = Shape(GGUFFile(files[0]).metadata)
    dirs = [a.outdir / f"tp2-r{c}" for c in range(SIZE)]
    if a.verify:
        return 1 if sum(verify(f, [d / f.name for d in dirs], s) for f in files) else 0
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    for f in files:
        g = GGUFFile(f)
        whole = not any(rule(t.name, t.shape, s, 0) for t in g.tensors) and \
            not any(k.startswith(s.arch + ".") for k in g.metadata)
        for c, d in enumerate(dirs):
            if whole:   # nothing to cut and no shape to halve (a shard of replicated tensors): the same file
                dst = d / f.name
                dst.unlink(missing_ok=True)
                try:
                    os.link(f, dst)
                except OSError:
                    os.symlink(f.resolve(), dst)
                print(f"{d.name}/{f.name}: the source's, linked", flush=True)
                continue
            n = write_half(f, d / f.name, s, c, f.name)
            print(f"{d.name}/{f.name}: {n / 2**30:.2f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
