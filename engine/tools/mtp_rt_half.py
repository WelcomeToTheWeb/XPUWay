#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""tools/mtp_rt_half.py - the MTP draft layer's runtime files (tools/mtp_rt.py) cut in two for the tensor-parallel layout.

    python tools/mtp_rt_half.py --rt <rt> --out <half 0> <half 1>

For a model whose draft layer is a set of runtime files of its own (Qwen3.8-Flash-Next); where it is in the model's
GGUF (Qwen4-35B-A3B), tools/tp_shard.py cuts it there and tools/mtp_rt_gguf.py writes each half's files.
The cuts are tp_shard.py's: half the attention heads and their K/V head, half of every expert's and the shared expert's
FFN width; outputs into the residual keep the half's input columns, so they are partial sums.  The bytes are the
source's own (whole rows or whole quantization blocks), nothing is quantized again.  The rest is copied whole.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROWS = {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
        "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight"}
COLS = {"self_attn.o_proj.weight", "mlp.shared_expert.down_proj.weight"}


def cut(name: str, kind: str, rows: int, cols: int, raw: bytes, c: int) -> tuple[int, int, bytes]:
    """Half `c` of one dense tensor as (rows, cols, bytes)."""
    if name in ROWS:
        if rows % 2 or len(raw) % rows:
            raise SystemExit(f"mtp_rt_half: {name}: {rows} rows do not halve")
        n = len(raw) // 2
        return rows // 2, cols, raw[c * n:(c + 1) * n]
    if name in COLS:
        if kind != "q8_0" or cols % 64:
            raise SystemExit(f"mtp_rt_half: {name}: {cols} {kind} columns do not halve in whole blocks")
        a = np.frombuffer(raw, np.uint8).reshape(rows, cols // 32, 34)
        n = cols // 64
        return rows, cols // 2, a[:, c * n:(c + 1) * n].tobytes()
    return rows, cols, raw


def cut_blob(blob: np.ndarray, h: int, ff: int, c: int) -> bytes:
    """Half `c` of one expert (tools/mtp_rt.py's blob_of): the code plane of gate/up rows (2r = gate r, 2r + 1 = up r)
    and of the down rows, then the same two of the scales."""
    gu, dn = 2 * ff * (h // 64), h * (ff // 64)
    at, out = 0, []
    for width in (16, 2):
        g = blob[at:at + gu * width].reshape(2 * ff, h // 64, width)
        at += gu * width
        d = blob[at:at + dn * width].reshape(h, ff // 64, width)
        at += dn * width
        out += [g[c * ff:(c + 1) * ff].tobytes(), d[:, c * (ff // 128):(c + 1) * (ff // 128)].tobytes()]
    return b"".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--out", type=Path, nargs=2, required=True)
    a = ap.parse_args()
    table = [ln.split() for ln in (a.rt / "dense.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    shape = {t[0]: (int(t[2]), int(t[3])) for t in table}
    ne, h = shape["mlp.gate.weight"]
    ff = shape["mlp.shared_expert.gate_proj.weight"][0]
    if ff % 128:
        raise SystemExit(f"mtp_rt_half: an FFN width of {ff} does not halve in whole Q2_0 blocks")
    size = 3 * (h * ff * 18 // 64)
    experts = np.memmap(a.rt / "experts.bin", np.uint8, "r")
    if experts.size != ne * size:
        raise SystemExit(f"mtp_rt_half: experts.bin holds {experts.size} bytes, {ne} experts of {size} were expected")
    dense = (a.rt / "dense.bin").read_bytes()
    for c, out in enumerate(a.out):
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "experts.bin", "wb") as f:
            for e in range(ne):
                f.write(cut_blob(experts[e * size:(e + 1) * size], h, ff, c))
        lines, off = [], 0
        with open(out / "dense.bin", "wb") as f:
            for name, kind, rows, cols, o, n in table:
                r, w, raw = cut(name, kind, int(rows), int(cols), dense[int(o):int(o) + int(n)], c)
                pad = (-off) % 256
                f.write(b"\0" * pad)
                off += pad
                f.write(raw)
                lines.append(f"{name} {kind} {r} {w} {off} {len(raw)}")
                off += len(raw)
        for extra in a.rt.glob("*.bin"):      # the draft vocabulary: whole on both
            if extra.name not in ("experts.bin", "dense.bin"):
                shutil.copyfile(extra, out / extra.name)
        (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")   # last: its presence says complete
        print(f"{out}: {ne} experts of {size // 2} B, {off} B of dense weights")
    return 0


if __name__ == "__main__":
    sys.exit(main())
