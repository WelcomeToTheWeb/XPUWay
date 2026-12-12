# XeWay model families

Everything XeWay 1.0 can run: each family, each model (whose build of it) and every quant on Hugging Face, with what
it needs and whether it fits, plus how fast the models ran on the reference machine.

In the terminal UI the same catalog is **3 Models** (Families › Models › Quants, each quant marked for *your*
machine). From the command line: `xeway families`, `xeway sizes FAMILY` and `xeway recommend ID`.

## How to read the numbers

**The quant tables** list what each repository offered when this file was written (`xeway sizes` asks again).

- **Download** is the files' size; **In memory** is what the model holds while it runs (its per-layer table, where it
  has one, stays on the SSD), before the context's KV cache.
- **1 card / 2 cards** say whether the quant fits the reference machine (32 GB cards, 96 GB of RAM) that way, and
  the suggested start: context × chats at once. **✓** everything in VRAM; **~** it runs, with part of the experts in
  RAM (slower); **✗** it does not fit, and why. The suggestion is conservative (the KV cache kept to a small share of
  VRAM); the setup's Parameters step shows what more context or more chats would cost.
- A dash means the model does not run that way (Hy4 always splits across two cards; the plain-engine families run on
  one).

**The benchmark tables:**

- **Decode** is how fast the answer is written, in tokens per second (tok/s), for one chat unless the row says
  otherwise. **Prefill** is how fast the prompt is read.
- **Reference machine:** 2× Intel Arc Pro B70 (32 GB each), Intel Core i7-14700K, Ubuntu 26.04 (kernel 7.0).
  Most runs had 48 GB of DDR5 RAM; the Qwen4-35B-A3B runs and the quant tables' fit had 96 GB.
- The runs used made-up prompts (random words, needle-in-a-haystack tests), mostly one run per row. Treat the
  numbers as a guide, not as guarantees. Decode moves by about ±5% between runs.
- **Quality** is the score on a private set of 24 hard reasoning questions (12 × 2 variants), with the same probe
  used for every model. **Tools** is the number of correct tool calls out of 40.
- Decode is at temperature 0 (greedy) unless marked *sampled*. Most models are served with temperature 1; that
  lowers MTP draft acceptance, so sampled decode is roughly 10–35% slower than greedy.

## Quick comparison

| Family | Engine | Cards | RAM | Decode, 1 chat | Prefill | Vision | Max context |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | `xeway-1.0-qwen4` | 1 | 32 GB+ | 118–128 tok/s (MTP) | 3,273 tok/s | images + video | 1M |
| [Qwen3.6-35B-A3B](#qwen36-35b-a3b) | `xeway-1.0` | 1 | 32 GB+ | 116–118 sampled, 178–189 greedy | 2,680–2,885 tok/s | images | 256K |
| [Qwen3.8 Flash-Next](#qwen38-flash-next) | `xeway-1.0` | 1–2 | 48–64 GB | 71–94 tok/s (MTP) | 1,567–1,700 tok/s | images + video* | 256K |
| [Hy4-Flash (Maya)](#hy4-flash-maya) | `xeway-1.0` | 2 | 64 GB+ | 41–44 tok/s | 644–669 tok/s | — | 1M |
| [Inkling-2-Mini](#inkling-2-mini) | `xeway-1.0` | 1 | 16 GB+ | 26–29 tok/s | 150–171 tok/s | — | 32K |
| [SenseNova-Loop-9B](#sensenova-loop-9b) | `xeway-1.0` | 1 | 16 GB+ | not measured | not measured | images | 512K |
| [GLM-5.3-Flash](#glm-53-flash-experimental) (experimental) | `xeway-1.0` | 2 | 96 GB | 13 tok/s | 152 tok/s | — | — |

\* Vision on Flash-Next needs a variation that ships a vision encoder (Swift 1.5, ISTA-DASLab, DavidAU, huihui Swift).

"Cards" means 32 GB Intel Arc cards. Smaller Arc cards (B580 12 GB, B60 24 GB, A770 16 GB) also work: more of the
model then sits in RAM and it runs slower. Use `xeway sizes` to see what fits.

---

## Qwen4-35B-A3B

35B parameters with 3B active per token: Qwen3.8 Flash-Next's design at a smaller size. The whole model fits on one
32 GB card. It has its own MTP draft layer, reads pictures and video, and supports up to 1M tokens of context. It
needs the second engine build (`release/xeway-1.0-qwen4`), which `./install.sh` builds by default.

### Qwen4-35B-A3B (Unsloth UD)

`qwen4-35b-unsloth` · by Qwen; Unsloth's quantizations · [huggingface.co/unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · Apache-2.0

35B, 3B active, on one card; Flash-Next's design at a smaller size; up to 1M context; its own MTP drafts; pictures and video.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| UD-IQ1_S | 21.3 GB | 9.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-IQ1_M | 22.3 GB | 10.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-IQ2_XXS | 23.4 GB | 11.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-IQ2_XS | 24.5 GB | 12.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-IQ2_S | 25.5 GB | 13.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-IQ2_M | 26.6 GB | 14.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-Q2_K_XL | 27.7 GB | 15.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-IQ3_XXS | 28.7 GB | 16.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 3-bit i-quant, the bring-up size: 16.0 + 10.7 GiB (n-gram table) |
| UD-IQ3_S | 29.8 GB | 17.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-Q3_K_XL | 30.9 GB | 18.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-IQ4_XS | 32.0 GB | 19.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | ~4-bit i-quant: 19.1 + 10.7 GiB |
| UD-IQ4_NL | 33.1 GB | 20.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-Q4_K_S | 34.2 GB | 21.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-Q4_K_M | 35.2 GB | 22.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-Q4_K_XL | 36.2 GB | 23.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 4-bit: 23.0 + 10.7 GiB |
| UD-Q5_K_S | 41.3 GB | 24.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-Q5_K_M | 42.4 GB | 25.2 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-Q5_K_XL | 43.2 GB | 25.9 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 5-bit: 25.9 + 14.3 GiB |
| UD-Q6_K | 50.9 GB | 27.2 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-Q6_K_XL | 52.2 GB | 28.4 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 6-bit: 28.4 + 20.3 GiB |
| Q8_0 | 60.0 GB | 35.6 GiB | ~ 256K × 1 | ✓ 128K × 6 | 8-bit: 35.6 + 20.3 GiB, two cards |
| UD-Q8_K_XL | 62.3 GB | 37.7 GiB | ~ 256K × 1 | ✓ 128K × 6 | untested size |

### Qwen4-35B-A3B (ISTA-DASLab GSQ-RCO)

`qwen4-35b-gsq` · by Qwen; GSQ-RCO quants by ISTA-DASLab · [huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · Apache-2.0

The original model in 2.75 to 3.5 bits, each tensor's type chosen by a search; IQ3_XXS scores as the full model in its authors' tests; pictures and video.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| IQ2_S | 35.1 GB | 12.5 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 2.75 bits, the smallest: 12.5 + 20.3 GiB (n-gram table) |
| IQ3_XXS | 37.3 GB | 14.5 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 3.25 bits, its authors' best: 14.5 + 20.3 GiB |
| IQ3_S | 38.4 GB | 15.5 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 3.5 bits: 15.5 + 20.3 GiB |

Every size uses the repository's one Q8_0 n-gram table (21.8 GB of the download). It is the same file as in Unsloth's
Q6 and Q8_0 sizes, so it is linked, not downloaded, when one of those is installed. The repository's fourth size,
Q2_K_XL, is not offered: the engine has no GPU kernel for one of its layers. Checked from the files' headers; not run
on a GPU yet.

### Swift Qwen4-35B-A3B (UkisAI)

`qwen4-35b-swift` · by UkisAI's fine-tune of Qwen4-35B-A3B, Unsloth's quantization recipe · [huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF) · Apache-2.0

Thinks shorter (about half the thinking tokens on Terminal-Bench 2.1 by its authors' numbers, its scores at or above the original's in most tests); made for effort xhigh; pictures and video.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| IQ2_XXS | 23.4 GB | 11.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| IQ2_S | 25.5 GB | 13.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| Q2_K_XL | 27.7 GB | 15.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| IQ3_XXS | 28.7 GB | 16.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 3-bit i-quant: 16.0 + 10.7 GiB (n-gram table) |
| IQ3_S | 29.8 GB | 17.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| Q3_K_XL | 30.9 GB | 18.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| IQ4_XS | 32.0 GB | 19.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | ~4-bit i-quant: 19.1 + 10.7 GiB |
| IQ4_NL | 33.1 GB | 20.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| Q4_K_S | 34.2 GB | 21.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| Q4_K_M | 35.2 GB | 22.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| Q4_K_XL | 36.2 GB | 23.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 4-bit, its authors' everyday pick: 23.0 + 10.7 GiB |
| Q5_K_S | 41.3 GB | 24.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| Q5_K_M | 42.4 GB | 25.2 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| Q5_K_XL | 43.2 GB | 25.9 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 5-bit: 25.9 + 14.3 GiB |
| Q6_K | 50.9 GB | 27.2 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| Q6_K_XL | 52.2 GB | 28.4 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 6-bit: 28.4 + 20.3 GiB |
| Q8_0 | 60.0 GB | 35.6 GiB | ~ 256K × 1 | ✓ 128K × 6 | 8-bit: 35.6 + 20.3 GiB, two cards |
| Q8_K_XL | 62.3 GB | 37.7 GiB | ~ 256K × 1 | ✓ 128K × 6 | untested size |

The n-gram tables are Unsloth's own files: they are linked when an Unsloth size with the same table is installed.
Checked from the files' headers; not run on a GPU yet.

### Qwen4-35B-A3B Uncensored (AtomicChat)

`qwen4-35b-atomicchat` · by Qwen; AtomicChat's abliterated quantizations · [huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · Apache-2.0

Qwen4-35B-A3B with the refusal direction removed (AtomicChat 'AD' builds: 3/20 refusals vs 19/20); same engine build as Unsloth's; pictures and video.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| AD-IQ2_XXS | 23.1 GB | 10.8 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| AD-IQ2_XS | 24.2 GB | 11.8 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| AD-IQ3_S | 31.1 GB | 18.2 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 3-bit i-quant: 29.0 GiB with the token table |
| AD-IQ4_XS | 35.4 GB | 21.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | ~4-bit: 33.0 GiB |
| AD-Q4_K_M | 38.6 GB | 22.8 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 4-bit: 35.9 GiB |
| AD-Q5_K_M | 43.7 GB | 26.3 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 5-bit: 40.7 GiB |
| AD-Q6_K | 54.1 GB | 30.2 GiB | ~ 256K × 1 | ✓ 128K × 6 | 6-bit: 50.4 GiB |
| Q8_0 | 60.0 GB | 35.6 GiB | ~ 256K × 1 | ✓ 128K × 6 | 8-bit: 55.9 GiB |

**Needs:** one 32 GB card and 32 GB of RAM (48 GB or more if you also generate images or use long contexts).
With two cards, the 8-bit sizes fit in VRAM as a layer split, or each card runs a copy (more chats at once).

**Measured:**

| Setup | Decode | Prefill | Quality / tools |
| --- | --- | --- | --- |
| UD-IQ3_XXS, 1 card, all experts in VRAM, no MTP | 80–82 tok/s (86 served) | 3,273 tok/s (12.1K prompt in 3.7 s) | 19/24 · 40/40 |
| UD-IQ3_XXS, 1 card, MTP drafts | 118–128 tok/s served (CLI 123 English / 130 code) | — | 20/24 · 40/40 |
| UD-IQ3_XXS, 2 replicas (2 + 2 chats × 256K) | 109–122 · 2 chats 230 · 4 chats **316** in total | — | |
| UD-Q4_K_XL, 2 replicas (2 + 2 chats × 256K) | 89–106 · 2 chats 200 · 4 chats 266 in total | — | 21/24 · 40/40 |
| UD-IQ3_XXS, one engine split across 2 cards | 119–123 · 2 chats 164 · 4 chats 241 in total | — | |
| AtomicChat AD-Q4_K_M, 2 replicas | 92–116 · 2 chats 207 · 4 chats 279 in total | — | 20/24 · 39/40 |

With two cards, **replicas** (one copy of the model per card) beat a layer split under load. A split only buys more
room for context.

## Qwen3.6-35B-A3B

35B parameters with 3B active per token, on XeStrata's plain engine path, on one card. It uses the GGUF's own MTP
layer for drafts. Most variations are uncensored ("heretic").

### Qwen3.6-35B-A3B heretic (llmfan46)

`qwen36-heretic` · by llmfan46, MTP layer kept · [huggingface.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF](https://huggingface.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF) · Apache-2.0

35B, 3B active; refusals reduced (Heretic + MPOA), so check what it writes; MTP drafts.

✓ Vision · – Video · – Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| Q3_K_M | 17.3 GB | 16.1 GiB | ✓ 200K × 1 | ✓ 128K × 3 | untested size |
| Q3_K_L | 18.7 GB | 17.4 GiB | ✓ 200K × 1 | ✓ 128K × 3 | untested size |
| Q4_K_S | 20.4 GB | 19.0 GiB | ✓ 200K × 1 | ✓ 128K × 3 | untested size |
| Q4_K_M | 21.8 GB | 20.3 GiB | ✓ 200K × 1 | ✓ 128K × 3 | 4-bit: 20.3 GiB, room for longer contexts |
| Q5_K_S | 24.6 GB | 22.9 GiB | ✓ 200K × 1 | ✓ 128K × 3 | untested size |
| Q5_K_M | 25.4 GB | 23.6 GiB | ✓ 200K × 1 | ✓ 128K × 3 | 5-bit: 23.6 GiB |
| Q6_K | 29.3 GB | 27.3 GiB | ~ 200K × 1 | ✓ 128K × 3 | 6-bit: 27.3 GiB, little room left on one 32 GB card |
| Q8_0 | 37.8 GB | 35.2 GiB | ~ 200K × 1 | ✓ 128K × 3 | untested size |
| BF16 | 71.1 GB | 66.2 GiB | ~ 200K × 1 | ~ 128K × 3 | untested size |

### Qwen3.6-35B-A3B (Unsloth)

`qwen36` · by Qwen; GGUFs with the MTP layer by Unsloth · [huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF) · Apache-2.0

35B, 3B active, the original model; MTP drafts.

✓ Vision · – Video · – Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| UD-Q4_K_XL | 22.9 GB | 21.3 GiB | ✓ 200K × 1 | ✓ 128K × 3 | 4-bit (Unsloth Dynamic), the engine's tested size: 21.3 GiB |
| UD-Q6_K_XL | 32.6 GB | 30.4 GiB | ~ 200K × 1 | ✓ 128K × 3 | 6-bit: 30.4 GiB |
| Q8_0 | 37.8 GB | 35.2 GiB | ~ 200K × 1 | ✓ 128K × 3 | 8-bit: 35.2 GiB |

### Qwen3.6-35B-A3B heretic (APEX by SC117)

`qwen36-apex` · by llmfan46; APEX GGUFs by SC117 · [huggingface.co/SC117/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-APEX-GGUF](https://huggingface.co/SC117/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-APEX-GGUF) · Apache-2.0

Llmfan46's heretic model in APEX mixed precision; check what it writes; MTP drafts.

✓ Vision · – Video · – Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| MINI | 14.3 GB | 13.3 GiB | ✓ 200K × 1 | ✓ 128K × 3 | 2 and 3 bits: 13.3 GiB |
| Compact | 17.0 GB | 15.8 GiB | ✓ 200K × 1 | ✓ 128K × 3 | 3 and 4 bits: 15.9 GiB |
| Quality | 23.5 GB | 21.9 GiB | ✓ 200K × 1 | ✓ 128K × 3 | mixed 4 to 6 bits, the best by its authors' numbers: 21.9 GiB |
| Balanced | 26.0 GB | 24.2 GiB | ~ 200K × 1 | ✓ 128K × 3 | 5 and 6 bits: 24.2 GiB |

**Needs:** one 32 GB card for the sizes up to about 26 GiB: the experts stay in VRAM and are read from the file
(`--mmap-experts`), so RAM use is small (16 GB works, 32 GB is comfortable). A bigger size keeps the experts one card
cannot hold in RAM (`--resident-experts`), or splits its layers over two cards (the *layer split* layout).

**Measured** (heretic):

| Setup | Decode | Prefill |
| --- | --- | --- |
| Q5_K_M, 32K × 2, FP16 KV, alone | greedy 178–189 tok/s · sampled 116–118 tok/s | 2,777 tok/s (24.6K prompt) |
| Q5_K_M, two chats at once | 94–96 tok/s each, 168–188 in total | — |
| Q5_K_M, 64K × 2, Q8 KV | greedy 142–165 · sampled 114–115 · after a 25K prompt 121 | 2,876 tok/s (25K) · 2,680 tok/s (57K) |
| Q4_K_M, 221K × 2, Q8 KV | 400-token replies with both chats full | 1,700 tok/s (224.5K prompt in ~133 s) |
| Q4_K_M, 110K × 4, Q8 KV | 147 greedy alone · 4 short chats 44–59 each, 155 in total | 2,430 tok/s (111K prompt in 46 s) |

Recall (finding planted codes in long prompts) was 3 of 3 in every long-context run. Tool calls: 9 of 9 correct.

## Qwen3.8 Flash-Next

The large one: a 512-expert MoE whose files are 66–94 GB. The experts that do not fit in VRAM live in RAM, and the
engine keeps the most used ones on the card (an expert cache that learns from your traffic and is saved between
starts). It runs on one card with a lot of RAM, or split across two cards. Its MTP draft layer (about 5 GB, from the
original checkpoint) is downloaded and prepared on the first setup.

### Swift 1.5 (UkisAI, GSQ-RCO)

`swift` · by UkisAI's fine-tune of Qwen3.8-Flash-Next · [huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)

Thinks much shorter (-63% thinking tokens, 1.8x sooner answers by its authors' numbers); reads pictures.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| Q2_0 | 66.5 GB | 35.2 GiB | ~ 256K × 1 | ✓ 128K × 4 | 2-bit, the fastest: 66.4 GB, 48 GB of RAM |
| IQ2_XS | 68.2 GB | 36.7 GiB | ~ 256K × 1 | ✓ 128K × 4 | 2-bit i-quant: 68.0 GB, 48 GB |
| IQ3_XXS | 76.0 GB | 43.9 GiB | ~ 256K × 1 | ✓ 128K × 4 | 3-bit i-quant: 75.8 GB, 60 GB |
| IQ3_S | 83.7 GB | 51.2 GiB | ~ 256K × 1 | ✓ 128K × 4 | 3.5-bit, matches the full model: 83.6 GB, 62 GB |
| IQ3_S_G8 | 84.4 GB | 51.8 GiB | ~ 256K × 1 | ✓ 128K × 4 | untested size |

### Qwen3.8-Flash-Next (DavidAU Turbo Brilliance, abliterated GSQ-RCO)

`davidau-turbo` · by SC117's abliterated GSQ-RCO quant, with DavidAU's Turbo Brilliance model card · [huggingface.co/DavidAU/Qwen3.8-Flash-Next-Abliterated-Uncensored-Turbo-Brilliance-50x-Reasoning-Instruct-GSQ-RCO-GGUF](https://huggingface.co/DavidAU/Qwen3.8-Flash-Next-Abliterated-Uncensored-Turbo-Brilliance-50x-Reasoning-Instruct-GSQ-RCO-GGUF) · Apache-2.0

Refusals removed (abliteration): far fewer refusals and reduced safety filtering, so check what it writes. Its reasoning/instruct modes and AI constructs are prompt text from its model card; reads pictures.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| IQ3_S | 83.9 GB | 51.3 GiB | ~ 256K × 1 | ✓ 128K × 4 | 3.5-bit, matches the full model, needs a 64 GB PC: 83.9 GB, 62 GB |

### Qwen3.8-Flash-Next (ISTA-DASLab GSQ-RCO)

`qwen-gsq` · by Qwen; GSQ-RCO quants by ISTA-DASLab · [huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)

The original model, the four GSQ-RCO sizes; reads pictures.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| Q2_0 | 66.4 GB | 35.1 GiB | ~ 256K × 1 | ✓ 128K × 4 | 2-bit, the fastest: 66.4 GB, 48 GB of RAM |
| IQ2_XS | 68.0 GB | 36.6 GiB | ~ 256K × 1 | ✓ 128K × 4 | 2-bit i-quant: 68.0 GB, 48 GB |
| IQ3_XXS | 75.8 GB | 43.8 GiB | ~ 256K × 1 | ✓ 128K × 4 | 3-bit i-quant, better quality, slower: 75.8 GB, 60 GB |
| IQ3_S | 83.6 GB | 51.1 GiB | ~ 256K × 1 | ✓ 128K × 4 | 3.5-bit, matches the full model, needs a 64 GB PC: 83.6 GB, 62 GB |

### Qwen3.8-Flash-Next (Unsloth UD)

`unsloth` · by Unsloth's 1- to 8-bit quantizations · [huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)

1 to 4 bits (UD-IQ1_M to UD-Q4_K_XL) and 5 to 8 bits; with too little RAM part of the experts is read from the SSD.

– Vision · – Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| UD-IQ1_S | 66.4 GB | 35.0 GiB | ~ 256K × 1 | ✓ 128K × 4 | untested size |
| UD-IQ1_M | 68.0 GB | 36.5 GiB | ~ 256K × 1 | ✓ 128K × 4 | ~1-bit: 68.0 GB |
| UD-Q2_0 | 70.5 GB | 38.9 GiB | ~ 256K × 1 | ✓ 128K × 4 | 2-bit: 70.5 GB |
| UD-IQ2_XS | 75.8 GB | 43.8 GiB | ~ 256K × 1 | ✓ 128K × 4 | 2-bit i-quant: 75.8 GB |
| UD-Q2_K_XL | 79.6 GB | 47.3 GiB | ~ 256K × 1 | ✓ 128K × 4 | 2-3-bit: 79.6 GB |
| UD-IQ3_XXS | 83.6 GB | 51.1 GiB | ~ 256K × 1 | ✓ 128K × 4 | 3-bit i-quant: 83.6 GB |
| UD-Q3_K_XL | 89.5 GB | 56.5 GiB | ~ 256K × 1 | ~ 128K × 4 | 3-bit: 89.5 GB |
| UD-IQ4_XS | 93.7 GB | 60.4 GiB | ~ 256K × 1 | ~ 128K × 4 | ~4-bit i-quant: 93.7 GB |
| UD-Q4_K_XL | 111.3 GB | 76.9 GiB | ~ 256K × 1 | ~ 128K × 4 | 4-bit, EXPERIMENTAL: 77 GB of experts |
| UD-Q5_K_XL | 158.3 GB | 120.6 GiB | ✗ needs 104.5 GiB of RAM, 83.7 usable | ~ 128K × 4 | untested size |
| UD-Q6_K_XL | 169.2 GB | 130.7 GiB | ✗ needs 114.6 GiB of RAM, 83.7 usable | ~ 128K × 4 | untested size |
| Q8_0 | 188.2 GB | 148.5 GiB | ✗ needs 132.4 GiB of RAM, 83.7 usable | ✗ streams from the SSD | 8-bit |
| BF16 | 354.0 GB | 302.9 GiB | ✗ needs 286.8 GiB of RAM, 83.7 usable | ✗ streams from the SSD | untested size |

### Qwen3.8-Flash-Next (huihui-ai, abliterated)

`huihui-unsloth` · by huihui-ai's uncensored copy, Unsloth's sizes · [huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-GGUF](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-GGUF)

Refusals removed (abliteration): far fewer refusals and reduced safety filtering, so check what it writes. Unsloth's 4- and 8-bit files.

– Vision · – Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| UD-IQ4_XS | 93.7 GB | 60.4 GiB | ~ 256K × 1 | ~ 128K × 4 | ~4-bit i-quant (Unsloth v3.0's three shards): 93.7 GB |
| UD-Q4_K_XL | 111.3 GB | 76.9 GiB | ~ 256K × 1 | ~ 128K × 4 | 4-bit: 77 GB |
| Q8_0 | 188.2 GB | 148.5 GiB | ✗ needs 132.4 GiB of RAM, 83.7 usable | ✗ streams from the SSD | 8-bit |
| BF16 | 354.0 GB | 302.9 GiB | ✗ needs 286.8 GiB of RAM, 83.7 usable | ✗ streams from the SSD | the unquantized weights |

### Swift 1.5 (huihui-ai, abliterated)

`huihui-swift` · by huihui-ai's uncensored version of Swift 1.5 · [huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-GGUF](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-GGUF)

Swift 1.5 with its refusals removed: far fewer refusals and reduced safety filtering, so check what it writes.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| IQ2_XS | 68.2 GB | 36.7 GiB | ~ 256K × 1 | ✓ 128K × 4 | 2-bit i-quant: 68.1 GB, 48 GB of RAM |
| IQ3_XXS | 76.0 GB | 43.9 GiB | ~ 256K × 1 | ✓ 128K × 4 | 3-bit i-quant: 75.8 GB, 60 GB |

**Needs:** one or two 32 GB cards and 48–64 GB of RAM (see the size list). With one card, 18–31 GiB of RAM is held
for the experts, depending on context and the number of chats. Fast NVMe storage helps the first start.

**Measured:**

| Setup | Decode | Prefill | Quality / tools |
| --- | --- | --- | --- |
| Unsloth UD-IQ3_XXS, 2 cards (layer split), 128K × 2 | median **94 tok/s** | — | **22/24** · 39/40 |
| Swift 1.5 IQ3_XXS, 2 cards (layer split) | median 88 tok/s; 73–76 in a paired run | 962 tok/s (0.9K) · 1,567 tok/s (25.7K) | 19/24 · 39/40 |
| Swift 1.5 IQ3_XXS, **1 card**, 64K × 1, 18 GiB RAM budget | 74–81 tok/s | 0.7K tok/s (1K prompt) · 1.7K tok/s (32K–58K) | |
| Swift 1.5 IQ3_XXS, **1 card**, 128K × 1, 20 GiB RAM budget | 71–79 tok/s (73–79 at 124K) | ~1.6K tok/s (a 124K prompt in 77 s) | |
| Production traffic, 2 cards, sampled | about 84 tok/s (69% of drafts accepted, 2.34 tokens per check) | — | |

A follow-up message in a long chat reuses the conversation cache: on a 124K-token chat it read 248 new tokens in
0.63 s. Image generation beside it (Qwen-Image-2.1-Turbo, below) did not measurably slow decoding.

## Hy4-Flash (Maya)

A large MoE on XeStrata's plain path, quantized by peasantsmith (Project Maya). It answers one chat at a time: its
weights do not fit in VRAM, so the engine runs it with no parallel slots.

### Hy4-Flash Maya (peasantsmith)

`hy4-maya` · by peasantsmith's Maya quantizations of Hy4-Flash · [huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF)

Text only (no vision tower); its MTP drafter is the sub-variant's file; Strata offers no batch slots for it, so concurrency above 1 is untested.

– Vision · – Video · – Image gen · ✓ MTP drafts · – Batching

| Quant | Download | In memory | 2 cards | Notes |
| --- | ---: | ---: | --- | --- |
| Maya-XS IQ2_XXS | 108.1 GB | 41.7 GiB | ✓ 512K × 1 | IQ2_XXS, 44.8 + 63.4 GB |
| Maya-S IQ2_S | 116.3 GB | 49.3 GiB | ✓ 512K × 1 | IQ2_S, 53.0 + 63.4 GB |
| Maya-M IQ3_XXS | 131.8 GB | 63.7 GiB | ~ 512K × 1 | IQ3_XXS, 68.4 + 63.4 GB |
| Maya-L IQ4_XS | 152.9 GB | 83.4 GiB | ~ 512K × 1 | IQ4_XS, 89.5 + 63.4 GB |

**Needs:** two 32 GB cards and 64 GB or more of RAM.

**Measured** (Maya-M, 2 cards, MTP drafter Q8, `--spec 3`): layer split 23 gave prefill 652–669 tok/s and decode
41 tok/s; split 24 gave 644 tok/s and 44 tok/s. A 2-hour soak test served 384 requests with no failures.

## Inkling-2-Mini

1.8B active parameters out of 128 experts, with a 3-pass loop and a 32K context. A thinking model: give it enough
`max_tokens`, or the answer ends up in `reasoning_content`.

### Inkling-2-Mini (QSA)

`inkling-qsa` · by Thinking Machines; .strata by strata-engine; QSA indexer by tamanekokoro · [huggingface.co/strata-engine/Inkling-2-Mini-Strata](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · Apache-2.0

1.8B active of 128 experts, a 3-pass loop, hybrid attention; the block-sparse QSA indexer makes long chats faster, though it may miss details far back. Text only, 32K context.

– Vision · – Video · – Image gen · – MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | Notes |
| --- | ---: | ---: | --- | --- |
| SQ-10 | 10.5 GB | 9.8 GiB | ✓ 32K × 8 | 2- and 3-bit experts, the smallest: 10.5 GB, 14.3 GiB of card |
| SQ-15 | 14.3 GB | 13.4 GiB | ✓ 32K × 8 | 4- and 5-bit experts, the middle: 14.3 GB, 17.9 GiB of card |
| SQ-20 | 19.3 GB | 18.0 GiB | ✓ 32K × 8 | NVFP4 and MXFP8 experts as published, the largest: 19.3 GB, 22.5 GiB of card |

### Inkling-2-Mini

`inkling` · by Thinking Machines; .strata by strata-engine · [huggingface.co/strata-engine/Inkling-2-Mini-Strata](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · Apache-2.0

The same model without the QSA indexer: exact recall of many facts at once is better here than with it. Text only, 32K context.

– Vision · – Video · – Image gen · – MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | Notes |
| --- | ---: | ---: | --- | --- |
| SQ-10 | 10.5 GB | 9.8 GiB | ✓ 32K × 3 | 2- and 3-bit experts: 10.5 GB, 14.3 GiB of card |
| SQ-15 | 14.3 GB | 13.4 GiB | ✓ 32K × 3 | 4- and 5-bit experts: 14.3 GB, 17.9 GiB of card |
| SQ-20 | 19.3 GB | 18.0 GiB | ✓ 32K × 3 | NVFP4 and MXFP8 experts as published: 19.3 GB, 22.5 GiB of card |

**Needs:** one card with enough VRAM for the size (all of it stays on the card); RAM use is under 1 GB.

**Measured** (SQ-20, 1 card, 32K × 4): decode 25.8–29 tok/s alone, 59 tok/s in total with 4 chats; prefill
150–171 tok/s. It holds 23.1 GiB of VRAM and 0.3 GiB of RAM.

## SenseNova-Loop-9B

A 9B dense model whose 32-layer block runs in a loop 56 times, with QSA sparse attention, 512K context, text and
pictures.

### SenseNova-Loop-9B (QSA)

`sensenova-loop-qsa` · by SenseNova (Apache-2.0); the QSA GGUFs by MistVVK · [huggingface.co/MistVVK/SenseNova-Loop-9B-QSA-GGUF](https://huggingface.co/MistVVK/SenseNova-Loop-9B-QSA-GGUF) · Apache License 2.0

9B dense, 32 layers run 56 times with two-stream mHC; block-sparse QSA attention; text and images, up to 512K context. The plain serve path: one request at a time is what is proven.

✓ Vision · – Video · – Image gen · – MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| Q4_K_M | 6.0 GB | 5.6 GiB | ✓ 32K × 2 | ✓ 128K × 1 | 4-bit, with QSA indexers: 6.0 GB |
| Q5_K_M | 6.8 GB | 6.3 GiB | ✓ 32K × 2 | ✓ 128K × 1 | 5-bit: 6.8 GB |
| Q8_0 | 9.9 GB | 9.3 GiB | ✓ 32K × 2 | ✓ 128K × 1 | 8-bit: 9.9 GB |
| BF16 | 18.6 GB | 17.3 GiB | ✓ 32K × 2 | ✓ 128K × 1 | the unquantized weights: 18.6 GB |

**Needs:** one card with 16 GB or more. Not benchmarked on the reference machine.

## GLM-5.3-Flash (experimental)

Runs on the `xeway-1.0` engine with a hand-written config (it is not in the setup wizard yet). Tested with
peasantsmith's Maya-S v2 (96.5 GB) on 2 cards (layer split 31) with 48 GB of RAM: decode 13.3 tok/s, prefill
152 tok/s at 23K, quality 20/24, tools 40/40. About 9× slower than Flash-Next on that machine; more RAM should help,
since about 38 GiB of experts are read through the file cache.

---

## Image generation

Any Flash-Next or Qwen4-35B-A3B server can also generate images with **Qwen-Image-2.1-Turbo** (uncensored text encoder, Q8_0)
on XeStrata's image engine, through `POST /v1/images/generations` on the same port.

| Size | Time |
| --- | --- |
| 768×768 | 8 s (Q4_K_M) |
| 1024×1024 | 4.5 s warm, 11.8 s first (Q8_0) · 9.1 s (Q4_K_M) |
| 1328×1328 | 13.6 s (Q4_K_M) |

It keeps about 5.5 GB of VRAM on its card (`--vram-reserve-mib 5632`).

## Running two models at once

With two cards you can run one server per card, each on its own port. On the reference machine, Flash-Next on
the first card and Qwen4-35B-A3B (4 chats × 128K, with image generation) on the second ran side by side with
96 GB of RAM. `xeway start` checks the RAM before it starts a second server and refuses when there isn't enough.
