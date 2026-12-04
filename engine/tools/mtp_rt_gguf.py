# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""tools/mtp_rt_gguf.py - the MTP draft layer's runtime files (tools/mtp_rt.py's output) from the in-file MTP block of
a llama.cpp qwen4exp GGUF (Qwen4-35B-A3B and later: blk.<trunk>.nextn.* plus a full attention + MoE block).

    python tools/mtp_rt_gguf.py --gguf <model>-00001-of-0000N.gguf --out <dir>/rt [--draft-vocab <old rt>/draft_vocab.bin]

The tensors are mapped back to the checkpoint names the engine reads (src/core/mtp.cpp):
  nextn.eh_proj [n | 2n] -> fc_embedding (input columns 0..n-1: llama.cpp concatenates [enorm(e) ; hnorm(h_s)])
                            and fc_hidden (columns n..2n-1)
  nextn.enorm / hnorm / hc_head_* -> pre_fc_norm_embedding / pre_fc_norm_hidden / hyper_connection_mixer.*
  hc_{attn,ffn}_down_inject -> {attn,mlp}_hyper_connection.input_mix_weight_down (hc_lr rows) + block_inject_weight
  attn_*, indexer.*, ffn_*_shexp, ffn_gate_inp(_shexp) -> self_attn.*, mlp.shared_expert.*, mlp.gate, mlp.shared_expert_gate
The GGUF's norm weights already carry the Gemma +1 (llama.cpp's converter adds it), so they are written as they are.
Every weight is dequantized from its GGUF type; the large projections are re-quantized to Q8_0, the hyper-connection
and router weights written BF16, and the routed experts quantized to Q2_0 (tools/mtp_pack.py's scale search) in the
engine's blob layout.  Drafts only: the verify window decides every emitted token.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py  # noqa: E402
add_gguf_py()
import gguf  # noqa: E402
from gguf.quants import dequantize  # noqa: E402
from mtp_pack import q2_0  # noqa: E402
from mtp_rt import q8_0  # noqa: E402


def field(r, key):
    f = r.fields.get(key)
    if f is None:
        return None
    return f.parts[f.data[0]].tolist()[0] if f.types[0] != gguf.GGUFValueType.STRING else bytes(f.parts[f.data[0]]).decode()


def f32_of(t) -> np.ndarray:
    a = dequantize(np.asarray(t.data), t.tensor_type).astype(np.float32)
    shape = [int(x) for x in reversed(list(t.shape))]
    return a.reshape(shape)


def bf16(x: np.ndarray) -> bytes:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)     # round to nearest even
    return r.tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the shard holding blk.<trunk>.* (usually 00001)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--draft-vocab", help="a draft_vocab.bin to copy (same tokenizer)")
    a = ap.parse_args()
    r = gguf.GGUFReader(a.gguf)
    arch = field(r, "general.architecture")
    nb, nn = field(r, f"{arch}.block_count"), field(r, f"{arch}.nextn_predict_layers") or 0
    hc_lr = field(r, f"{arch}.hyper_connection.low_rank")
    if nn != 1:
        print(f"{a.gguf}: nextn_predict_layers = {nn}, expected 1", file=sys.stderr)
        return 1
    p = f"blk.{nb - 1}."
    T = {t.name[len(p):]: t for t in r.tensors if t.name.startswith(p)}
    if "nextn.eh_proj.weight" not in T:
        print(f"{a.gguf}: no {p}nextn.eh_proj (another shard?)", file=sys.stderr)
        return 1
    W = lambda n: f32_of(T[n])  # noqa: E731
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    eh = W("nextn.eh_proj.weight")
    N = eh.shape[0]
    assert eh.shape == (N, 2 * N), eh.shape
    dense: list[tuple[str, str, np.ndarray]] = [
        ("fc_embedding.weight", "q8_0", eh[:, :N]), ("fc_hidden.weight", "q8_0", eh[:, N:]),
        ("pre_fc_norm_embedding.weight", "f32", W("nextn.enorm.weight")),
        ("pre_fc_norm_hidden.weight", "f32", W("nextn.hnorm.weight")),
        ("hyper_connection_mixer.hc_norm.weight", "f32", W("nextn.hc_head_norm.weight")),
        ("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", W("nextn.hc_head_down.weight")),
        ("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", W("nextn.hc_head_up.weight")),
    ]
    for g, hf in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
        di = W(f"hc_{g}_down_inject.weight")
        assert di.shape[0] > hc_lr, di.shape
        dense += [(f"{hf}.input_mix_weight_down.weight", "bf16", di[:hc_lr]),
                  (f"{hf}.block_inject_weight.weight", "bf16", di[hc_lr:]),
                  (f"{hf}.input_mix_weight_up.weight", "bf16", W(f"hc_{g}_up.weight")),
                  (f"{hf}.hc_norm.weight", "f32", W(f"hc_{g}_norm.weight"))]
    dense += [
        ("self_attn.q_proj.weight", "q8_0", W("attn_q.weight")), ("self_attn.k_proj.weight", "q8_0", W("attn_k.weight")),
        ("self_attn.v_proj.weight", "q8_0", W("attn_v.weight")), ("self_attn.o_proj.weight", "q8_0", W("attn_output.weight")),
        ("self_attn.q_norm.weight", "f32", W("attn_q_norm.weight")), ("self_attn.k_norm.weight", "f32", W("attn_k_norm.weight")),
        ("self_attn.indexer.index_qk_proj.weight", "q8_0",
         np.concatenate([W("indexer.q_proj.weight"), W("indexer.k_proj.weight")], axis=0)),
        ("self_attn.indexer.q_layernorm.weight", "f32", W("indexer.q_norm.weight")),
        ("self_attn.indexer.k_layernorm.weight", "f32", W("indexer.k_norm.weight")),
        ("mlp.gate.weight", "bf16", W("ffn_gate_inp.weight")),
        ("mlp.shared_expert_gate.weight", "bf16", W("ffn_gate_inp_shexp.weight").reshape(1, -1)),
        ("mlp.shared_expert.gate_proj.weight", "q8_0", W("ffn_gate_shexp.weight")),
        ("mlp.shared_expert.up_proj.weight", "q8_0", W("ffn_up_shexp.weight")),
        ("mlp.shared_expert.down_proj.weight", "q8_0", W("ffn_down_shexp.weight")),
    ]
    lines, off = [], 0
    with open(out / "dense.bin", "wb") as f:
        for name, kind, x in dense:
            x = np.ascontiguousarray(x, dtype=np.float32)
            if kind == "f32":
                raw, rows, cols = x.tobytes(), 1, x.size
            else:
                x = x.reshape(x.shape[0], -1) if x.ndim > 1 else x.reshape(1, -1)
                rows, cols = x.shape
                raw = q8_0(x) if kind == "q8_0" else bf16(x)
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # experts: [NE, FF, N] gate/up and [NE, N, FF] down -> Q2_0 rows -> blob (gate/up rows interleaved, codes then scales)
    gate, up, down = T["ffn_gate_exps.weight"], T["ffn_up_exps.weight"], T["ffn_down_exps.weight"]
    NE = int(gate.shape[2])
    FF = int(gate.shape[1])
    blob = 3 * (N * FF * 18 // 64)
    raw_g, raw_u, raw_d = (np.asarray(t.data) for t in (gate, up, down))
    with open(out / "experts.bin", "wb") as f:
        for e in range(NE):
            g_ = dequantize(raw_g[e], gate.tensor_type).reshape(FF, N)
            u_ = dequantize(raw_u[e], up.tensor_type).reshape(FF, N)
            d_ = dequantize(raw_d[e], down.tensor_type).reshape(N, FF)
            gub = np.empty((2 * FF, N // 64, 18), dtype=np.uint8)
            gub[0::2] = q2_0(g_).reshape(FF, N // 64, 18)
            gub[1::2] = q2_0(u_).reshape(FF, N // 64, 18)
            dnb = q2_0(d_).reshape(N, FF // 64, 18)
            b = b"".join([gub[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(), gub[:, :, :2].tobytes(), dnb[:, :, :2].tobytes()])
            assert len(b) == blob, (len(b), blob)
            f.write(b)
    if a.draft_vocab:
        shutil.copyfile(a.draft_vocab, out / "draft_vocab.bin")
    print(f"{arch} {p}: experts.bin {NE} x {blob} B (n_embd {N}, ff {FF}), dense.bin {off} B, {len(lines)} tensors -> {out}")
    for line in lines:
        print("  " + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
