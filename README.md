# qwen4ampere

Run Qwen4-35B-A3B on one 24 GiB NVIDIA GeForce RTX 3090 (GA102, CUDA `sm_86`). The project uses Unsloth's published GGUFs and tunes the runtime for long-context inference on this card.

## Targets

| Requirement | Target |
| --- | --- |
| Model weights | Unsloth `UD-IQ4_XS` or higher |
| Engram | Unsloth standalone `Q8_0`, mapped on the host via `--ple` |
| Context | At least 200,000 actual prompt tokens with room to generate |
| KV precision | At least 8 bits per cached value for both K and V over the entire retained history. Start with `q8_0` for both. |
| Vision | Image input works. The vision encoder and projector may run on CPU. |
| Single-stream decode | Maximize sustained emitted tokens/s on representative 200K prompts. |
| Prefill | Aim for at least 2,000 prompt tokens/s on the full 200K prompt. Measure the final chunk separately. |

## Stack

Start with a thin llama.cpp fork in C++ and CUDA. Reuse llama.cpp's model loader, tokenizer, chat template, and vision integration. Keep ggml for graph execution and allocation. Use Unsloth's model, engram, and vision projector as published. Custom packing and load-time weight repacking are out of scope.

Keep a separate, pinned upstream llama.cpp build as the logits oracle. Add targeted CUDA kernels after profiling. A dedicated decode loop inside the fork is an option if the measurements justify it.

## Completed baseline

The initial fit sweep tested `UD-IQ4_XS`, `UD-IQ4_NL`, `UD-Q4_K_S`, and `UD-Q4_K_M` with a single sequence, a 204,800-token allocation, 200,000 actual prompt tokens, Q8 K and V, an `IQ4_NL` engram on the host, all experts on GPU, autofit off, and MTP off. Both IQ4 variants completed prefill, generated 512 tokens, and passed CPU vision. Both Q4_K variants ran out of VRAM during context initialization.

`UD-IQ4_XS` with the host-mapped `Q8_0` engram is the active target for profiling and optimization. `UD-Q4_K_S` is deferred until CUDA compute-buffer or KV memory use can be reduced within the context and cache-precision requirements.

[Fit and correctness baseline](baseline/README.md)

## Decode progress

The synthetic fixtures continue either a repeated Python function with changing numeric suffixes or a repeated river-gauge paragraph in numbered field notes. They test actual 200K context behavior and correctness. On these continuations, 89% of code and 93% of prose eight-token output windows already occurred in the prompt. [Fixture details](baseline/README.md#what-the-fixtures-measure)

| Configuration (synthetic 200K prompt, 512 emitted) | Prose *(avg / 32-token peak / median full-accept cycle)* | Code *(avg / 32-token peak / median full-accept cycle)* |
| --- | --- | --- |
| Pinned llama.cpp, MTP off | `40.68` avg | `40.59` avg |
| Compact Q8 attention, MTP off | `75.60` avg | `75.80` avg |
| Compact Q8 attention, MTP depth 2 | `88.42` avg | `80.67` avg |
| + #1 Selected-row multi-token Q8→F16 | `114.74` / `123.07` / `125.26` tok/s | `105.73` / `122.55` / `126.55` tok/s |
| + #2 Fused Q8 pooled-key indexer | `122.76` / `131.97` / `134.82` tok/s | `112.53` / `131.37` / `135.63` tok/s |
| + #3 Direct top-k row IDs into attention | `128.88` / `139.35` / `142.98` tok/s | `116.95` / `136.75` / `141.44` tok/s |
| **+ #4 Incremental `set_input_kpool`** | **`136.84` / `147.27` / `150.94` tok/s** | **`125.84` / `147.33` / `152.59` tok/s** |
| #4 + prompt lookup with GPU replay | `257.87` / `290.23` / `284.04` tok/s | `263.83` / `288.40` / `283.96` tok/s |

The native depth-2 candidate sustained **2,459–2,464 prompt tok/s** at 200K and peaked at **24,080 MiB** VRAM. It passed teacher-forced and MTP-2 rollback parity checks. Lookup with replay sustained **2,893–2,905 prompt tok/s** and peaked at **22,676 MiB**. Both modes matched all 512 oracle greedy tokens on each fixture and passed the CPU vision probes. A full-accept cycle commits three tokens with MTP depth 2 or eight with seven lookup drafts. [Native MTP profiles and results](baseline/README.md#mtp-2-profiling-and-qsa-optimization-pass) · [Lookup replay experiment](baseline/README.md#prompt-lookup-with-gpu-recurrent-replay)

### Fresh coding task

A single 140-token prompt asked for a dependency-free Node.js TODO app. Each mode generated a different app and both passed functional smoke tests.

| Mode | Full-response avg tok/s | Peak 32-token tok/s | Median full-accept cycle tok/s | Draft acceptance | Decode time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native MTP depth 2 | **147.67** | 188.42 | 173.72 | 82.2% | 16.46 s |
| Prompt lookup with GPU replay | **84.37** | 372.27 | 306.91 | 23.3% | 28.03 s |

GPU replay made lookup verification cheaper. Sustained speed still depended on the drafter finding enough useful tokens per pass. Treat lookup as an option for source-reuse tasks. Native MTP is the starting point for fresh generation. [TODO app results](baseline/README.md#fresh-nodejs-todo-app)

## Next benchmark

Compare native depth-2 MTP with MTP-off on the same optimized build using representative 200K coding and document prompts. Those measurements will establish practical long-context throughput and guide the next host, graph, or GPU kernel work. Keep the synthetic continuations for performance and correctness regression checks. [Benchmark and profiling plan](baseline/README.md#next-profiling-and-optimization-pass)

- [Qwen4-35B-A3B model and architecture](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Unsloth GGUFs and projector](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- [Unsloth Qwen4 guide](https://unsloth.ai/docs/models/qwen4)
- [Upstream llama.cpp Qwen4 support](https://github.com/ggml-org/llama.cpp/pull/33626)
