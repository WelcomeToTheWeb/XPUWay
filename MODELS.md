# XPUWay model families

What XPUWay 1.0 can run, what each model needs, and how fast it ran on the reference machine.

`xpuway families` prints this list with what is installed on your machine. `xpuway sizes FAMILY` lists the sizes
on Hugging Face and marks the ones that fit your machine. `xpuway recommend ID` suggests a context length and a
number of parallel chats for your VRAM and RAM.

## How to read the numbers

- **Decode** is how fast the answer is written, in tokens per second (tok/s), for one chat unless the row says
  otherwise. **Prefill** is how fast the prompt is read.
- **Reference machine:** 2× Intel Arc Pro B70 (32 GB each), Intel Core i7-14700K, Ubuntu 26.04 (kernel 7.0).
  Most runs had 48 GB of DDR5 RAM; the Qwen4 runs had 96 GB.
- The runs used made-up prompts (random words, needle-in-a-haystack tests), mostly one run per row. Treat the
  numbers as a guide, not as guarantees. Decode moves by about ±5% between runs.
- **Quality** is the score on a private set of 24 hard reasoning questions (12 × 2 variants), with the same probe
  used for every model. **Tools** is the number of correct tool calls out of 40.
- Decode is at temperature 0 (greedy) unless marked *sampled*. Most models are served with temperature 1; that
  lowers MTP draft acceptance, so sampled decode is roughly 10–35% slower than greedy.

## Quick comparison

| Family | Engine | Cards | RAM | Decode, 1 chat | Prefill | Vision | Max context |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | `xpuway-1.0-qwen4` | 1 | 32 GB+ | 118–128 tok/s (MTP) | 3,273 tok/s | images + video | 1M |
| [Qwen3.6-35B-A3B](#qwen36-35b-a3b) | `xpuway-1.0` | 1 | 32 GB+ | 116–118 sampled, 178–189 greedy | 2,680–2,885 tok/s | images | 256K |
| [Qwen3.8 Flash-Next](#qwen38-flash-next) | `xpuway-1.0` | 1–2 | 48–64 GB | 71–94 tok/s (MTP) | 1,567–1,700 tok/s | images + video* | 256K |
| [Hy4-Flash (Maya)](#hy4-flash-maya) | `xpuway-1.0` | 2 | 64 GB+ | 41–44 tok/s | 644–669 tok/s | — | 1M |
| [Inkling-2-Mini](#inkling-2-mini) | `xpuway-1.0` | 1 | 16 GB+ | 26–29 tok/s | 150–171 tok/s | — | 32K |
| [SenseNova-Loop-9B](#sensenova-loop-9b) | `xpuway-1.0` | 1 | 16 GB+ | not measured | not measured | images | 512K |
| [GLM-5.3-Flash](#glm-53-flash-experimental) (experimental) | `xpuway-1.0` | 2 | 96 GB | 13 tok/s | 152 tok/s | — | — |

\* Vision on Flash-Next needs a variation that ships a vision encoder (Swift 1.5, ISTA-DASLab, DavidAU, huihui Swift).

"Cards" means 32 GB Intel Arc cards. Smaller Arc cards (B580 12 GB, B60 24 GB, A770 16 GB) also work: more of the
model then sits in RAM and it runs slower. Use `xpuway sizes` to see what fits.

---

## Qwen4-35B-A3B

35B parameters with 3B active per token: Qwen3.8 Flash-Next's design at a smaller size. The whole model fits on one
32 GB card. It has its own MTP draft layer, reads pictures and video, and supports up to 1M tokens of context. It
needs the second engine build (`release/xpuway-1.0-qwen4`), which `./install.sh` builds by default.

| Variation | Size | Download | Notes |
| --- | --- | --- | --- |
| **Unsloth UD** (`qwen4-35b-unsloth`) | UD-IQ3_XXS | 16.0 GiB + 10.7 GiB n-gram table | recommended start; every expert fits in VRAM |
| | UD-IQ4_XS | 19.1 + 10.7 GiB | |
| | UD-Q4_K_XL | 23.0 + 10.7 GiB | about 15% slower than IQ3_XXS, slightly better quality |
| | UD-Q5_K_XL / UD-Q6_K_XL | 25.9 + 14.3 / 28.4 + 20.3 GiB | |
| | Q8_0 | 35.6 + 20.3 GiB | two cards |
| **AtomicChat Uncensored** (`qwen4-35b-atomicchat`) | AD-IQ3_S … Q8_0 | 29.0–55.9 GiB including the token table | refusals removed; check what it writes |

**Needs:** one 32 GB card and 32 GB of RAM (48 GB or more if you also generate images or use long contexts).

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

| Variation | Sizes |
| --- | --- |
| **heretic** by llmfan46 (`qwen36-heretic`) | Q4_K_M 20.3 GiB · Q5_K_M 23.6 GiB · Q6_K 27.3 GiB |
| **Unsloth** (`qwen36`) | UD-Q4_K_XL 21.3 GiB · UD-Q6_K_XL 30.4 GiB · Q8_0 35.2 GiB (two cards) |
| **heretic APEX** by SC117 (`qwen36-apex`) | MINI 13.3 · Compact 15.9 · Quality 21.9 · Balanced 24.2 GiB |

**Needs:** one 32 GB card. The experts stay in VRAM and are read from the file (`--mmap-experts`), so RAM use is
small: 16 GB works and 32 GB is comfortable.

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

| Variation | Sizes (download, RAM needed) |
| --- | --- |
| **Swift 1.5** by UkisAI (`swift`): about 63% fewer thinking tokens; reads pictures | Q2_0 66.4 GB, 48 GB · IQ2_XS 68.0 GB, 48 GB · **IQ3_XXS 75.8 GB, 60 GB** · IQ3_S 83.6 GB, 62 GB |
| **ISTA-DASLab GSQ-RCO** (`qwen-gsq`): reads pictures | the same four sizes as Swift |
| **Unsloth UD** (`unsloth`): text only | UD-IQ1_M 68.0 · UD-Q2_0 70.5 · UD-IQ2_XS 75.8 · UD-Q2_K_XL 79.6 · **UD-IQ3_XXS 83.6** · UD-Q3_K_XL 89.5 · UD-IQ4_XS 93.7 GB |
| **DavidAU Turbo Brilliance** (`davidau-turbo`): abliterated; reads pictures | IQ3_S 83.9 GB, needs 64 GB RAM |
| **huihui-ai abliterated** (`huihui-unsloth`, `huihui-swift`) | UD-IQ4_XS, UD-Q4_K_XL, Q8_0, BF16 · Swift IQ2_XS / IQ3_XXS |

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

| Variation | Sizes (model + MTP/side files) |
| --- | --- |
| **Hy4-Flash Maya** (`hy4-maya`) | Maya-XS (IQ2_XXS) 44.8 + 63.4 GB · Maya-S (IQ2_S) 53.0 + 63.4 GB · **Maya-M (IQ3_XXS) 68.4 + 63.4 GB** · Maya-L (IQ4_XS) 89.5 + 63.4 GB |

**Needs:** two 32 GB cards and 64 GB or more of RAM.

**Measured** (Maya-M, 2 cards, MTP drafter Q8, `--spec 3`): layer split 23 gave prefill 652–669 tok/s and decode
41 tok/s; split 24 gave 644 tok/s and 44 tok/s. A 2-hour soak test served 384 requests with no failures.

## Inkling-2-Mini

1.8B active parameters out of 128 experts, with a 3-pass loop and a 32K context. A thinking model: give it enough
`max_tokens`, or the answer ends up in `reasoning_content`.

| Variation | Sizes (download, VRAM) |
| --- | --- |
| **Inkling-2-Mini** (`inkling`) and the **QSA** build (`inkling-qsa`) | SQ-20 19.3 GB, 22.5 GiB · SQ-15 14.3 GB, 17.9 GiB · SQ-10 10.5 GB, 14.3 GiB |

**Needs:** one card with enough VRAM for the size (all of it stays on the card); RAM use is under 1 GB.

**Measured** (SQ-20, 1 card, 32K × 4): decode 25.8–29 tok/s alone, 59 tok/s in total with 4 chats; prefill
150–171 tok/s. It holds 23.1 GiB of VRAM and 0.3 GiB of RAM.

## SenseNova-Loop-9B

A 9B dense model whose 32-layer block runs in a loop 56 times, with QSA sparse attention, 512K context, text and
pictures.

| Variation | Sizes |
| --- | --- |
| **SenseNova-Loop-9B QSA** by MistVVK (`sensenova-loop-qsa`) | Q4_K_M 6.0 GB · Q5_K_M 6.8 GB · Q8_0 9.9 GB · BF16 18.6 GB |

**Needs:** one card with 16 GB or more. Not benchmarked on the reference machine.

## GLM-5.3-Flash (experimental)

Runs on the `xpuway-1.0` engine with a hand-written config (it is not in the setup wizard yet). Tested with
peasantsmith's Maya-S v2 (96.5 GB) on 2 cards (layer split 31) with 48 GB of RAM: decode 13.3 tok/s, prefill
152 tok/s at 23K, quality 20/24, tools 40/40. About 9× slower than Flash-Next on that machine; more RAM should help,
since about 38 GiB of experts are read through the file cache.

---

## Image generation

Any Flash-Next or Qwen4 server can also generate images with **Qwen-Image-2.1-Turbo** (uncensored text encoder, Q8_0)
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
96 GB of RAM. `xpuway start` checks the RAM before it starts a second server and refuses when there isn't enough.
