# qwen4ampere agent handoff

The fit and correctness baseline, QSA optimizations, and incremental `kpool` work (#1–#4) are complete. The GPU recurrent replay experiment for prompt lookup is also complete. **Next, measure native depth-2 MTP versus MTP-off on the same optimized candidate with representative 200K requests.** Prompt lookup is a secondary experiment for tasks that return large spans of source text. Realistic 200K decode throughput is still unknown.

## Scope

- Target Qwen4-35B-A3B on one stock 24 GiB RTX 3090. Build the custom CUDA path for `sm_86`. Other GPUs are outside project scope.
- Use the published Unsloth GGUFs, standalone `Q8_0` engram, and vision projector. The weight quantization floor is `UD-IQ4_XS`. Keep custom packing and load-time weight repacking out of scope. CUDA kernels may dequantize GGUF blocks during execution.
- Preserve at least 200,000 actual prompt tokens with room for generation and at least 8-bit precision for both K and V throughout the retained history. Preserve working image input. CPU vision is acceptable.
- Maximize sustained single-stream decode after 200K prefill and preserve at least 2,000 prompt tokens/s averaged over the full prefill.
- Whenever reporting decode throughput to the user, give the **512-token average**, **peak 32-token rolling rate** from `completion.events.jsonl`, and **median full-accept cycle rate** for speculative runs. A full cycle commits three tokens at MTP depth 2 or eight with seven lookup drafts. For tasks that run to EOS, also give the full-response average and elapsed decode time.

## Current baseline

- [Baseline report and reproducibility instructions](baseline/README.md) record the sweep results, artifact hashes, run flags, fixture digests, and reference tolerances. Local raw logs and token IDs live in `.baseline/runs/`. See `AGENTS.local.md` on this PC for model paths.
- The oracle and candidate start from upstream llama.cpp `74e7f44650e264c311e777cd894e24f9847dc050`. Keep the oracle clean. For comparisons, keep one sequence, 204,800 allocated slots, 200,000 actual prompt tokens, 512 generated tokens, `q8_0` K and V, GPU-resident experts, the host-mapped `Q8_0` engram passed via `--ple`, and CPU vision. Use `--fit off` and MTP off for the baseline.
- With the `Q8_0` engram, `UD-IQ4_XS` passed text and CPU vision, peaked at 22,632 MiB during prefill, and averaged about 2,950 prompt tok/s at 200K. Use the existing fixtures for performance and correctness regressions. Compare teacher-forced distributions at the saved short, deep, resumed, and image-conditioned positions.
- Keep `UD-Q4_K_S` deferred. It allocated the Q8 attention and QSA caches on the GPU, then ran out of VRAM reserving prefill compute buffers even at microbatch 32. Revisit it only after reducing CUDA compute-buffer or KV memory use while preserving at least 200,000 actual prompt tokens and at least 8-bit K and V. The sweep results for `UD-IQ4_NL` and `UD-Q4_K_M` remain in the report. Their local weight shards were removed.

## Current candidate

The current candidate builds on the initial compact Q8 patch (`baseline/patches/qsa-compact-q8-decode.patch`) with four verified optimizations:

1. **#1 Selected-row multi-token Q8→F16 conversion** (`baseline/patches/qsa-sparse-f16rows.patch`) moved mask compaction before K/V conversion in `fattn-common.cuh` and passed `KV_max.ptr` into `to_fp16_rows` (`3.182 → 0.150 ms/tok`).
2. **#2 Fused Q8 pooled-key indexer** (`baseline/patches/qsa-fused-q8-indexer.patch`) added the `sm_86` indexed kernel and fused `GET_ROWS -> RESHAPE -> LIGHTNING_INDEXER` (`1.044 → 0.336 ms/tok`).
3. **#3 Direct top-k row IDs into attention** (`baseline/patches/qsa-ampere-all.patch`) fused `TOP_K_MASK -> RESHAPE -> FLASH_ATTN_EXT` for one to four queries (`0.668 → 0.031 ms/tok`).
4. **#4 Incremental `set_input_kpool`** (`baseline/patches/qsa-incremental-kpool.patch`) added persistent shadow tables and incremental host buffer patching in `src/llama-memory-hybrid-idx.cpp`.

With `FIT_MTP_DEPTH=2` and `FIT_MTP_UBATCH=128` (target batch/ubatch 512, Q8 K/V on target and draft), the current candidate sustains **2,459–2,464 prompt tok/s** at 200K, peaks at **24,080 MiB** VRAM, matches **512/512** greedy tokens on both `code` and `prose` (`0` mismatches vs. pinned Q8 oracle), and passes CPU vision, teacher-forced parity (`KL ≤ 1.68e-6`), and natural MTP-2 rollback parity (`KL ≤ 2.32e-6`). Acceptance is `310/401` on code and `328/364` on prose. See [baseline/README.md](baseline/README.md#mtp-2-profiling-and-qsa-optimization-pass) for full details.

## What the throughput numbers cover

The 2K and 200K `code` and `prose` fixtures are raw greedy continuations with prompt caching disabled and EOS ignored. Code repeats a Python `read_station_N` function with a changing number. Prose repeats one river-gauge paragraph under numbered field notes. On the 200K runs, 89% of the code and 93% of the prose eight-token output windows already occurred in the prompt. These runs exercise the real cache footprint and verifier at depth. The vision checks are two short color-recognition probes. [Fixture generator](baseline/completion.py#L11) · [Benchmark report](baseline/README.md#run)

| Workload and mode | Average tok/s | Peak 32-token tok/s | Median full-accept cycle tok/s |
| --- | ---: | ---: | ---: |
| 200K synthetic code, native MTP-2 | 125.84 | 147.33 | 152.59 |
| 200K synthetic prose, native MTP-2 | 136.84 | 147.27 | 150.94 |
| 200K synthetic code, prompt lookup with replay | 263.83 | 288.40 | 283.96 |
| 200K synthetic prose, prompt lookup with replay | 257.87 | 290.23 | 284.04 |
| Fresh TODO app, 140 prompt tokens, native MTP-2 | 147.67 | 188.42 | 173.72 |
| Fresh TODO app, 140 prompt tokens, prompt lookup with replay | 84.37 | 372.27 | 306.91 |

The 200K averages cover 512 generated tokens. The TODO averages cover the full responses. On that task native MTP finished in 16.46 s with 82.2% draft acceptance. Lookup took 28.03 s with 23.3% acceptance despite its higher peak. Each mode ran once and produced a different valid app. Both passed HTTP and restart-persistence smoke checks. [TODO app results](baseline/README.md#fresh-nodejs-todo-app)

The lookup patch extends the existing GPU recurrent replay mechanism, which native MTP already uses, to single-slot Qwen4 n-gram lookup. It eliminated a 63.09 MiB host checkpoint before each wide verification attempt. Both 200K lookup runs matched the oracle token for token. At the sampled post-rejection position, GPU replay and stock lookup both matched the oracle top token and retained reference support. KL was `3.48e-5` and `2.81e-5` respectively, with different verification batch shapes. Keep replay available for evaluating wider verification and stronger drafters. [Replay patch](baseline/patches/qwen4-prompt-lookup-replay.patch) · [Lookup experiment](baseline/README.md#prompt-lookup-with-gpu-recurrent-replay)

## Next benchmarks and profiling

1. Start with fresh generation over real repository files and question answering over diverse documents. Use short prompts to establish the control and 200,000 actual prompt tokens to measure long-context performance. Save the exact prompts and token IDs. Compare `FIT_MTP_DEPTH=0` and `FIT_MTP_DEPTH=2` (`FIT_MTP_UBATCH=128`) on the same optimized build. Use the separate pinned oracle for correctness. Record acceptance, verified and committed tokens per pass, full prefill, decode rates, time to first token, elapsed decode time, and peak VRAM.
2. Evaluate lookup on source-reuse tasks if that workload matters, for example a small edit that returns the full file. Compare to native MTP and MTP-off. Check the outputs and record where the greedy streams diverge so work on different continuations stays visible.
3. Profile the representative runs before choosing between the remaining host/graph work (#5A) and GPU kernels (#5B). The post-#3 trace measured `0.962 ms/committed token` in QSA. It also showed a 2.98 MB logits transfer per verification, 17 graph launches per MTP cycle, and substantial time in dense projections and small elementwise kernels. Use the old trace to select measurements for the new runs. Check each optimization independently on synthetic regressions and representative tasks. Repeat the saved-logit, post-rejection, and CPU vision checks. [Profiling candidates and prior measurements](baseline/README.md#next-profiling-and-optimization-pass)

Keep llama.cpp and ggml for model loading, vision, serving, and graph execution. Break down QSA scoring, top-k selection and selected-row attention, routed experts, Gated DeltaNet state, and the output head. Only pursue a dedicated decode loop if the profile shows a meaningful cost at the graph boundary.

Use Strata as a reference for pooled QSA keys, selected-row attention on INT8 KV, and expert-grouped prefill. Use qwen38-megakernel for persistent scheduling and on-device verification ideas, and NInfer-3090 for GA102 MoE kernels and recurrent-state replay. Measure Qwen4's own kernels before borrowing design choices.

- [Strata](https://github.com/Niko1221/Strata)
- [qwen38-megakernel](https://github.com/cutlerbenjamin1-cmd/qwen38-megakernel)
- [NInfer-3090](https://github.com/Don-Chad/ninfer-3090)
