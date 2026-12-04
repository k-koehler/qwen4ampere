# Fit, correctness, and performance

The active profiling and correctness baseline pairs `UD-IQ4_XS` weights with the standalone `Q8_0` engram. The initial fit sweep used a standalone `IQ4_NL` engram.

- Oracle is upstream llama.cpp commit `74e7f44650e264c311e777cd894e24f9847dc050`. The oracle checkout is detached and the separate candidate worktree starts at the same commit. [Upstream Qwen4 support](https://github.com/ggml-org/llama.cpp/pull/33626)
- The initial host is an RTX 3090 with 24,576 MiB of VRAM, driver `580.82.09`, CUDA toolkit `12.4.99`, GCC `13.3.0`, and CMake `3.28.3`. CMake configured CUDA architecture `86` and included the `q8_0` K/V Flash Attention combination.
- All artifacts are pinned to Hugging Face revision `baa46a43ed24a6d0a8f058087cab2cae7f4e84cd`. The four quants have the same bundled IQ4_NL table. The initial fit sweep used the published standalone IQ4_NL table through `--ple`, with the model shard in its original format. [Pinned Unsloth artifacts](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/baa46a43ed24a6d0a8f058087cab2cae7f4e84cd)

| Artifact | Bytes | Published SHA-256 |
| --- | ---: | --- |
| `UD-IQ4_XS` shard 1 | 20,516,282,464 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| `UD-IQ4_NL` shard 1 | 21,581,766,752 | `0a424f33976fab7bd827b2234482eb53e1b330bda3fc8a9c2d0fdb0c8c67c71b` |
| `UD-Q4_K_S` shard 1 | 22,655,508,576 | `2c7ff82385a3c49321cc38c45f9f69b637d896237ee9d8111c3dbe7b6c5e79df` |
| `UD-Q4_K_M` shard 1 | 23,664,328,800 | `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` |
| Standalone `IQ4_NL` engram | 11,520,258,240 | `da740466adc6ca45106b7bb1612a6f47be3c0079364be382c299aa001287ba2b` |
| Standalone `Q8_0` engram | 21,760,487,616 | `0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec` |
| `mmproj-BF16.gguf` | 902,822,144 | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

## Run

Use the pinned upstream checkout and an installed CUDA toolkit.

```bash
cmake -S "$oracle_source" -B "$oracle_build" \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_COMPILER="$cuda_root/bin/nvcc" -DCUDAToolkit_ROOT="$cuda_root" \
  -DCMAKE_BUILD_RPATH="$cuda_root/lib64" \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$oracle_build" --parallel 8 --target llama-server llama-mtmd-cli
bash baseline/run-fit.sh "$oracle_build/bin/llama-server" \
  "$model_shard_1" "$q8_0_engram" "$bf16_projector" "$results_dir"
```

Set `q8_0_engram` to `Qwen4-35B-A3B-engram-Q8_0.gguf_file` under the model directory. The runner passes it through `--ple` and sets one sequence, 204,800 allocated tokens, 200,000 actual prompt tokens, 512 generated tokens, `q8_0` K and V, and MTP off. It requests all layers on GPU, the engram mapped on the host, and vision on CPU. Inspect `server.log` to verify placement and identify the stage of any allocation failure. `environment.log` records the full launch command and initial free VRAM. `gpu.csv` records sampled GPU-wide VRAM and `host-memory.log` records server RSS and host paging counters. Use the UTC timestamps in the event and memory logs to identify samples during prefill.

The runner saves the exact token IDs, fixture digest, event stream, and timings for each successful request. The final progress interval measures the last change in prompt progress reported by the server. The final batch window covers at least one configured batch so a small tail can be interpreted alongside a comparable interval. Decode wall time is measured between the first and last streamed tokens, using the number of output tokens after the first as the numerator. The two short image requests test color recognition using the same model, context allocation, and cache settings.

Use `FIT_WORKLOAD=prose` or `FIT_WORKLOAD=code` to select the fixture and `FIT_PROMPT_TOKENS=2048` for a short run. `FIT_BATCH` and `FIT_UBATCH` default to 512 and should be recorded whenever changed. Give each attempt a fresh result directory.

Set `FIT_PARITY_FIXTURE` to a saved 200K `completion.tokens.json` to sample next-token distributions after fixed prefixes of 64, 512, 199,488, and 200,000 tokens. The runner also probes the red image and compares against a resumed prompt after saving, erasing, and restoring the slot. Run the same fixture with the `Q8_0` engram on the reference and candidate, then use `python3 baseline/parity.py compare REFERENCE_JSON CANDIDATE_JSON`. The server reports pre-sampler log probabilities for the full vocabulary. Differences of log probabilities give the corresponding logit margins.

### What the fixtures measure

`code` repeats the same five-line Python `read_station_N` function with a changing number. `prose` repeats one four-sentence river-gauge paragraph under numbered field notes. The runner tokenizes these strings and trims them to exactly the requested number of tokens. Both the 2K and 200K tests ask for a raw greedy continuation, disable prompt caching, and ignore EOS to get a fixed 512-token output. The output generally continues the numbered pattern. [Fixture generator and request settings](completion.py#L11)

On the 200K native MTP-2 runs after #4, 450 of the 505 eight-token output windows on code (89.1%) and 470 on prose (93.1%) also occurred in the prompt. This counts overlapping windows in the emitted token IDs from `completion.events.jsonl`, with prompt membership checked against `completion.tokens.json`. The fixtures are useful for measuring cold prefill, full-depth cache behavior, wide verification with high acceptance, and correctness regressions. Application decode rates require representative tasks and corpora.

## Initial results with the `IQ4_NL` engram

`UD-IQ4_XS` fit with 204,800 allocated slots and produced 512 output tokens after both 200K prompts. All four rows use batch 512, microbatch 512, no request cache reuse, MTP off, and the pinned oracle. The prose and code runs were separate server launches. Linux's filesystem cache was available throughout.

| Workload | Prompt tokens | Full prefill tok/s | Final 512 tok/s | TTFT (s) | Decode tok/s | Peak prefill VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prose | 2,048 | 2,457.76 | 1,835.13 | 0.836 | 99.29 | 22,632 |
| Code | 2,048 | 2,436.14 | 1,815.60 | 0.843 | 98.96 | 22,632 |
| Prose | 200,000 | 2,950.61 | 1,309.46 | 67.871 | 40.82 | 22,632 |
| Code | 200,000 | 2,945.72 | 1,340.31 | 67.982 | 40.72 | 22,632 |

For the deep prose run, the last internal progress step was 4 tokens in 148 ms. The final 512-token window includes that step. Runtime logs showed `42/42` layers offloaded, an 18,655.56 MiB CUDA model buffer, and a 10,986.57 MiB CPU-mapped engram. The input token embedding occupied a separate 333.44 MiB CPU mapping. The loader reported no other tensor buffer fallbacks. The GPU held 2,125 MiB of Q8 K/V plus a 531.25 MiB Q8 key-only QSA index cache. The server reached a 19.42 GiB RSS high-water mark and reported no process swap. Two color probes passed with the CPU vision backend after the deep prose run and after both short runs.

Local raw logs and token IDs are in `.baseline/runs/`. The saved deep prose fixture has SHA-256 `c306360c2fb45d7a33780458f2111e12cd0faee0758310bf321db223d0a7a1be`. The deep code fixture has SHA-256 `c932cb13303732c2f0a258a3700afad0e0be9c9d9b52aba8b741d122e859eb21`.

### Reference numerical drift

The pinned executable produced the same top token at all sampled positions with batch/microbatch 512 and 256. The largest observed KL divergence was `1.54e-5` at 512 tokens. At 199,488 and 200,000 tokens, cold-run KL was `4.45e-7` and `1.54e-7`, respectively. The red-image distributions matched exactly. There were no top-1 disagreements at which to report a reference margin. Use `2e-5` as the initial KL tolerance on this fixture and these sampled positions.

The 512/512 checkpoint round trip restored 199,488 tokens, evaluated the remaining 512, and matched the fresh 200K top token at KL `4.19e-7`. The 256/256 resumed result also matched the 512/512 fresh top token at KL `7.36e-8`. The comparison files are in `.baseline/runs/iq4-xs-parity-512-retry/` and `.baseline/runs/iq4-xs-parity-256/`.

### Quant sweep

| Quant | Batch / microbatch | 200K prose prefill tok/s | Decode tok/s | Peak prefill VRAM (MiB) | Result |
| --- | --- | ---: | ---: | ---: | --- |
| `UD-IQ4_XS` | 512 / 512 | 2,950.61 | 40.82 | 22,632 | 512 generated tokens and both CPU vision probes passed |
| `UD-IQ4_NL` | 512 / 512 | 2,948.53 | 40.25 | 23,710 | 512 generated tokens and both CPU vision probes passed |
| `UD-Q4_K_S` | 512 / 512 through 32 | — | — | — | CUDA OOM during prefill compute-buffer reservation |
| `UD-Q4_K_M` | 512 / 512 | — | — | — | CUDA OOM allocating recurrent-state cache |

`UD-IQ4_NL` used the same token fixture, engram, projector, and invocation as `UD-IQ4_XS`. The server logged a 19,732.32 MiB CUDA model buffer and the same CUDA cache sizes. The run overlapped downloads for later quants and the server reached 168 MiB of process swap, so the throughput numbers for this row are incidental to the fit test.

`UD-Q4_K_S` loaded all 42 GPU layers in a 20,756.32 MiB model buffer and allocated the 2,125 MiB attention KV and 531.25 MiB indexer caches on GPU. The rejected prefill compute allocations were 852.66, 642.27, 537.07, 446.92, and 426.88 MiB in decreasing microbatch order. Each attempt exited during context initialization, before a prompt or image could be evaluated.

`UD-Q4_K_M` loaded all 42 GPU layers in a 21,657.78 MiB model buffer and allocated the 2,125 MiB attention KV. CUDA then rejected a 63.09 MiB recurrent-state cache allocation. This happened at context initialization before prefill compute reservations, so changing the microbatch would leave the failing allocation in place.

`UD-IQ4_XS` cleared the 2,000 tok/s full-prefill target for both fixtures and left 1,491 MiB free at peak prefill. Both IQ4 weight variants passed vision on CPU in their deep prose runs.

`UD-Q4_K_S` is retained for a later fit attempt after CUDA compute-buffer or KV memory reductions that preserve the 200K context and at least 8-bit K and V. The `UD-IQ4_NL` and `UD-Q4_K_M` weight shards were removed from the host. The standalone `IQ4_NL` engram was removed from local project storage.

## Active baseline with the `Q8_0` engram

The pinned oracle uses the published `UD-IQ4_XS` shard and memory-maps the standalone Q8 table on the host. The runtime reported a 20,752.42 MiB CPU-mapped engram and all 42 layers offloaded.

Both 200K fixtures used batch and microbatch 512, generated all 512 tokens, and passed both CPU vision probes. Both K and V remained `q8_0`, with autofit and MTP off. The prompt token IDs match the corresponding initial fit fixtures.

| Workload | Full prefill tok/s | Final 512 tok/s | TTFT (s) | Decode tok/s | Peak prefill VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prose | 2,955.43 | 1,333.33 | 67.758 | 40.68 | 22,632 |
| Code | 2,942.25 | 1,354.50 | 68.070 | 40.59 | 22,632 |

Raw logs are in `.baseline/runs/iq4-xs-q8-engram-prose-200k/` and `.baseline/runs/iq4-xs-q8-engram-code-200k/`.

The pinned Q8 oracle distributions are in `.baseline/runs/iq4-xs-q8-engram-parity-512/parity.json`. Restoring 199,488 tokens and evaluating the final 512 preserved the fresh 200K top token at KL `4.97e-8`. The distributions use the prose fixture digest above.

## Decode profile

Nsight Systems 2025.5.2 traced CUDA graph nodes on the same Q8 prose fixture at 2,048 and 200,000 tokens. Each trace generated 96 tokens. The table uses the 72-token window between receipt of tokens 12 and 84. Unprofiled runs are the throughput reference.

| GPU kernels | 2K ms/token | 200K ms/token |
| --- | ---: | ---: |
| QSA attention | 0.243 | 12.508 |
| QSA pooled key gather and scoring | 0.119 | 1.512 |
| QSA top-k and mask | 0.274 | 0.572 |
| Routed expert projections, routing, and reduction | 1.592 | 1.590 |
| Output projection | 0.487 | 0.486 |
| Gated DeltaNet state update | 0.156 | 0.156 |
| Other kernels, including dense projections and activation quantization | 6.764 | 6.735 |
| GPU kernel or copy activity | 9.756 | 23.735 |
| Wall time | 11.099 | 25.640 |

The deep run issued 10 stream synchronizations per token, spending 21.42 ms per token inside those calls. This duration overlaps GPU work. The timeline left 1.91 ms per token outside the union of GPU kernel and copy intervals. H2D traffic rose from 29,380 to 1,117,536 bytes/token. D2H traffic was 993,280 bytes/token at both depths, the size of one full-vocabulary FP32 output row.

The host restricts NVIDIA hardware counters to administrators, so DRAM counter bytes are unavailable. Logical per-token footprints at 200K were 2,077 MiB of Q8 K/V for one traversal per QSA layer, 554 MiB to read, materialize, and score the pooled keys, 520 MiB of routed expert weights for eight of 256 experts per layer, 398 MiB for the Q6_K output head, and 120 MiB to read and write the 30 DeltaNet layers' recurrent matrices. These footprints count tensor accesses from the graph and omit hardware caching effects and repeated reads across attention heads.

```bash
FIT_OUTPUT_TOKENS=96 FIT_PROMPT_TOKENS=200000 \
  nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none \
    --cpuctxsw=none --export=sqlite --output="$trace_path" \
    bash baseline/run-fit.sh "$oracle_build/bin/llama-server" \
    "$model_shard_1" "$q8_0_engram" "$bf16_projector" "$results_dir"
python3 baseline/profile.py "$trace_path.sqlite" "$results_dir/completion.events.jsonl"
```

The traces and JSON summaries are in `.baseline/profiles/`, with capture prefixes `q8-prose-2048-nsys` and `q8-prose-200000-nsys`.

## Selected-row Q8 decode

At 200K the ten QSA attention layers launched the Q8 vector kernel over all 200,192 padded cache rows. The [candidate patch](patches/qsa-compact-q8-decode.patch) uses ggml's CUDA mask compactor and indexed Q8 vector kernel on `sm_86` for sparse, single-token, single-stream attention. A stride-aligned 2,304-row work list covers the 2,051-row selection bound, giving a logical per-token K/V footprint of at most 24 MiB for one traversal per QSA layer.

| 200K workload | Pinned decode tok/s | Candidate decode tok/s | Candidate prefill tok/s | Candidate peak prefill VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Prose | 40.68 | 75.60 | 2,956.38 | 22,632 |
| Code | 40.59 | 75.80 | 2,942.76 | 22,632 |

Both candidate runs used MTP off, generated 512 tokens, matched every greedy output token from the pinned Q8 oracle, and passed both CPU vision probes.

The candidate trace reduced QSA attention from 12.508 to 1.173 ms/token, including 0.892 ms for mask compaction and 0.225 ms for the indexed vector attention kernel. GPU kernel or copy activity dropped from 23.735 to 12.435 ms/token and wall time dropped from 25.640 to 14.404 ms/token under Nsight. CUDA copy payloads were unchanged. The trace prefix is `.baseline/profiles/q8-selected-prose-200000-nsys`.

Apply the patch to a separate worktree pinned to the oracle commit and build with the same CMake flags above. The local candidate measurement relinked the CUDA backend after compiling the patched translation unit with the same CUDA 12.4 `sm_86` flags. The other objects and the server came from the pinned build.

The candidate matched the pinned logits distributions at the 64, 512, 199,488, and 200,000-token fresh prefixes and the image-conditioned probe. At the resumed 200K position, the top token matched at KL `4.97e-8` against the fresh oracle, the same difference as the oracle checkpoint round trip. Across the first 12 emitted prose tokens, all top tokens matched, no reference support was lost, and maximum KL was `1.08e-6`. Raw data are in `.baseline/runs/q8-selected-{prose,code}-200k/` and `.baseline/runs/q8-mtp0-rollback-prose/`.

## MTP fit

The GGUF declares one NextN block. The MTP-off loader skipped all 30 tensors in `blk.40`, a total of 593,886,208 bytes on disk. Removing those tensors from the GGUF would yield no runtime VRAM for a larger quant because the off path already skips their allocation.

Set `FIT_MTP_DEPTH=1` or `2` to enable the built-in MTP head with that maximum draft length. Both draft caches are `q8_0`. The default draft microbatch of 512 failed to reserve an 838.82 MiB draft compute buffer for either depth at 204,800 slots. The target model had already reserved its compute buffer and the MTP context had allocated 212.50 MiB of K/V and 53.13 MiB of indexer cache. `FIT_MTP_UBATCH` changes only the draft microbatch.

With draft microbatch 128, the pinned build reserved 530.97 MiB for draft compute and completed both fixtures at each depth. The target batch and microbatch were 512. All runs generated 512 tokens, matched the corresponding MTP-off greedy token stream, and passed both CPU vision probes. Acceptance comes from the server's accepted and generated draft counts. The decode rates count committed output tokens.

| Workload | Max draft depth | Accepted / drafted | Prefill tok/s | Decode tok/s | Peak prefill VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prose | Off | — | 2,955.43 | 40.68 | 22,632 |
| Prose | 1 | 255 / 255 | 2,449.79 | 68.91 | 24,046 |
| Prose | 2 | 329 / 362 | 2,447.93 | 81.43 | 24,048 |
| Code | Off | — | 2,942.25 | 40.59 | 22,632 |
| Code | 1 | 255 / 255 | 2,440.25 | 68.22 | 24,046 |
| Code | 2 | 312 / 397 | 2,444.01 | 74.74 | 24,048 |

Peak total VRAM was 22,652 MiB with MTP off, 24,074 MiB with depth 1, and 24,076 MiB with depth 2. That adds 1,422–1,424 MiB over the off path. The draft results are specific to these fixed synthetic fixtures. Raw runs are in `.baseline/runs/q8-mtp{1,2}-{prose,code}-200k-dub128/`. The table uses the clean depth-1 prose repeat in `.baseline/runs/q8-mtp1-prose-200k-dub128-retry/`. The initial completion measured 68.51 tok/s.

### Compact Q8 decode with MTP

The compact CUDA path also speeds up single-token calls from the MTP context. With depth 2 and draft microbatch 128, the combined runs matched all 512 greedy output tokens from the pinned MTP-off oracle and passed both CPU vision probes. Peak prefill VRAM was 24,048 MiB for each fixture and peak total VRAM was 24,076 MiB. Both the target and draft retained Q8 K/V. Raw runs are in `.baseline/runs/q8-selected-mtp2-{prose,code}-200k/`.

| 200K workload | Accepted / drafted | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: | ---: |
| Prose | 329 / 362 | 2,451.74 | 88.42 |
| Code | 312 / 397 | 2,443.30 | 80.67 |

### Rollback at 200K

The prose probe captured six emitted tokens with forced rejection at depths 1 and 2. Each probe yielded four positions with a subsequent full-vocabulary distribution. All eight matched the no-draft prefix and top token, with full reference support. Maximum KL was `9.26e-7` at depth 1 and `2.14e-6` at depth 2.

Set `FIT_DECODE_PARITY_FIXTURE` to the saved 200K `completion.tokens.json` to capture emitted-token distributions after the ordinary fit and vision requests. Set `FIT_DECODE_PARITY_TOKENS=6` and `FIT_MTP_FORCE_REJECT=1` to reproduce the controlled probe with MTP enabled. The latter passes `--spec-synth-len 1` and exercises rejection on every verification. The performance table uses natural acceptance. The same comparison can inspect natural rejections when the capture reaches the next emitted token.

```bash
python3 baseline/parity.py compare-decode "$off/decode-parity.json" \
  "$draft/decode-parity.json" --mtp-log "$draft/server.log"
```

The comparator uses the server's logged rejection positions and scores a distribution only when the prior emitted token IDs match. Captures and comparisons are in `.baseline/runs/q8-mtp{1,2}-forced-reject-complete/` and `.baseline/runs/q8-mtp0-rollback-prose/`.

The compact CUDA path with depth-2 MTP also passed natural partial rejection on prose. In the first 32 emitted tokens, the verifier twice kept the first draft token and rejected the second. The following distributions at emitted positions 22 and 24 matched the pinned MTP-off prefix and top token, with full reference support and maximum KL `4.81e-7`. The captures are in `.baseline/runs/q8-selected-mtp2-prose-200k/` and `.baseline/runs/q8-mtp0-rollback-prose-32/`.

## Short-context decode

The compact Q8 candidate was measured with 2,048 actual prompt tokens, 204,800 allocated slots, one sequence, 512 emitted tokens, and target batch and microbatch 512. The MTP runs used draft microbatch 128 and Q8 draft K/V. These values are sustained rates from the first through the last emitted token. All six runs passed both CPU vision probes.

| Max draft depth | Prose decode tok/s | Code decode tok/s | Prose accepted / drafted | Code accepted / drafted |
| --- | ---: | ---: | ---: | ---: |
| Off | 98.67 | 99.56 | — | — |
| 1 | 133.64 | 132.99 | 255 / 255 | 255 / 255 |
| 2 | 161.09 | 150.37 | 332 / 356 | 320 / 380 |

Use `FIT_PROMPT_TOKENS=2048` with the candidate to reproduce these runs. Raw data are in `.baseline/runs/q8-selected-mtp{0,1,2}-{prose,code}-2048/`.

## MTP-2 profiling and QSA optimization pass

### Initial 200K MTP-2 code profile

Nsight Systems traced the compact Q8 v1 candidate (`FIT_WORKLOAD=code`, `FIT_PROMPT_TOKENS=200000`, `FIT_OUTPUT_TOKENS=96`, `FIT_MTP_DEPTH=2`, `FIT_MTP_UBATCH=128`, trace `.baseline/profiles/q8-selected-mtp2-code-200000-nsys`). Over the 72-token window (`12..84`, 28 verification cycles, 2.57 committed tokens/cycle), wall time was `12.891 ms/tok` (`10.87 ms/tok` GPU busy + `1.993 ms/tok` host idle gaps):

- **Full-cache Q8→FP16 KV dequantization (`3.182 ms/tok`, 29% of GPU time):** during multi-token verification (`n=3` target + `n=2..3` MTP update), `launch_fattn` ran `dequantize_block_q8_0_f16` over all `200,192` rows on all 11 QSA layers before compacting the sparse mask, even though `flash_attn_ext_f16` attended to only `≤2,051` rows (`0.131 ms/tok`).
- **QSA pooled-key gather + FP32 scoring (`1.044 ms/tok`):** `k_get_rows` dequantized 50K Q8 pooled keys to 25.6 MB FP32 per layer (`0.532 ms/tok`), then `lightning_indexer_kernel_vec` read that FP32 buffer 3× for `n_batch=3` (`0.512 ms/tok`).
- **QSA dense-mask scatter + scan (`0.668 ms/tok`):** `top_k_mask_kernel` (`0.080 ms/tok`) + `flash_attn_mask_to_sparse_indices` (`0.588 ms/tok`).
- **Host / graph-boundary idle gaps (`1.993 ms/tok`):** 4 graph launches per cycle (Draft 1, Draft 2, Target Verify, MTP Update) separated by 1.2–1.5 ms idle GPU gaps, driven by `set_input_kpool` rebuilding and uploading 1.3 MB of static 200K QSA tables 4× per cycle plus CPU sampling and chunked `cudaGraphLaunch` calls.

### Optimization #1–#4 progression (200K, `FIT_MTP_DEPTH=2`, `FIT_MTP_UBATCH=128`, 512 emitted)

Each step was applied incrementally, benchmarked unprofiled on 200K `code` and `prose`, and verified against the pinned Q8 oracle (512/512 greedy token match, CPU vision, teacher-forced short/deep/resumed/image parity, and natural MTP-2 rollback decode parity):

| Step & Patch | 200K Code *(avg / 32-tok peak / 3-tok cycle peak)* | 200K Prose *(avg / 32-tok peak / 3-tok cycle peak)* | Prefill tok/s | Peak VRAM |
| --- | --- | --- | ---: | ---: |
| Compact Q8 v1 (`qsa-compact-q8-decode.patch`) | `80.67` avg | `88.42` avg | 2,443–2,452 | 24,076 MiB |
| **#1** Selected-row Q8→F16 ([qsa-sparse-f16rows.patch](patches/qsa-sparse-f16rows.patch)) | `105.73` / `122.55` / `126.55` tok/s | `114.74` / `123.07` / `125.26` tok/s | 2,431–2,432 | 24,080 MiB |
| **#2** Fused Q8 pooled-key indexer ([qsa-fused-q8-indexer.patch](patches/qsa-fused-q8-indexer.patch)) | `112.53` / `131.37` / `135.63` tok/s | `122.76` / `131.97` / `134.82` tok/s | 2,416–2,428 | 24,080 MiB |
| **#3** Direct top-k row IDs ([qsa-ampere-all.patch](patches/qsa-ampere-all.patch)) | `116.95` / `136.75` / `141.44` tok/s | `128.88` / `139.35` / `142.98` tok/s | 2,428–2,435 | 24,080 MiB |
| **#4** Incremental `set_input_kpool` ([qsa-incremental-kpool.patch](patches/qsa-incremental-kpool.patch)) | **`125.84` / `147.33` / `152.59` tok/s** | **`136.84` / `147.27` / `150.94` tok/s** | **2,459–2,464** | **24,080 MiB** |

- **Step #1:** Moved `ggml_cuda_flash_attn_ext_compact_mask` ahead of Q8→FP16 K/V conversion in `fattn-common.cuh` and wired `KV_max.ptr` into `to_fp16_rows`. Saved `2.94 ms/tok` on code (`3.182 → 0.150 ms/tok` in Nsight).
- **Step #2:** Added standalone `sm_86` `lightning_indexer_q8_indexed_kernel` in `lightning-indexer.cu` and `GET_ROWS -> RESHAPE -> LIGHTNING_INDEXER` fusion in `ggml-cuda.cu`, reading Q8 pooled keys once across all `n_batch` queries (`1.044 → 0.336 ms/tok`).
- **Step #3:** Added standalone `sm_86` `top_k_to_sparse_indices_kernel` in `fattn.cu` and `TOP_K_MASK -> RESHAPE -> FLASH_ATTN_EXT` fusion in `ggml-cuda.cu` for both `n=1` and `n=2..4` sparse attention (`0.668 → 0.031 ms/tok`).
- **Step #4:** Added persistent shadow tables (`shadow_pcell`, `shadow_pidx`, `rep_refcount`) and an O(1) incremental `set_input_kpool` patch path in `src/llama-memory-hybrid-idx.cpp`, built into `.baseline/candidate-cuda/libllama.so.1`. Saved `0.60 ms/tok` on code and `0.45 ms/tok` on prose.
- **Correctness after #4:** `512/512` exact greedy token match on both 200K `code` and `prose`, acceptance `310/401` (code) and `328/364` (prose), both CPU vision probes passed. Teacher-forced parity (`.baseline/runs/q8-inc-kpool-parity/`): `top1_agreement = 1.0`, `0` lost support, `KL = 0.0` (`red-image`, `64`, `512`), `1.68e-6` (`199,488`), `3.30e-7` (`200,000`), `3.84e-7` (`200,000-resumed`). Natural MTP-2 rollback parity (`.baseline/runs/q8-inc-kpool-mtp2-rollback-prose/`): positions `4` and `9` matched prefix and top-1 with `0` lost support (`KL = 1.43e-7` and `2.32e-6`).

### Post-#3 Nsight profile (200K MTP-2 code)

A second Nsight capture after #3 (`.baseline/profiles/q8-direct-rows-mtp2-code-200000-nsys`, `9.387 ms/tok` wall time under Nsight) showed all five QSA stages combined dropped from `5.33 ms/tok` to **`0.962 ms/tok`** (`0.336` fused Q8 indexer, `0.293` top-k, `0.152` attention, `0.150` selected-row KV dequant, `0.031` direct row IDs). The remaining budget was dominated by:

- **Host / graph-boundary idle gaps:** `2.630 ms/tok` before #4 (`~2.0 ms/tok` remaining after #4) — including `0.985 ms` CPU sampling/verification after the `2.98 MB` D2H full-vocab logits copy, `~0.16 ms/tok` H2D uploads of `pool_idxs`/`pool_cells`/`pool_mask`, and `17` chunked `cudaGraphLaunch` calls/cycle (`215 µs/call` CPU).
- **Dense GEMV/GEMM:** `2.070 ms/tok`
- **Small elementwise / norms / misc:** `1.472 ms/tok` (~40K tiny 1.5–3 µs kernels)
- **Routed MoE + routing:** `0.992 ms/tok`
- **LM head (`Q6_K`):** `0.630 ms/tok` (`0.393` draft `n=1` × 2 + `0.237` target `n=3`)
- **Activation quantization (`q8_1`):** `0.347 ms/tok`
- **Gated DeltaNet:** `0.111 ms/tok`

## Next profiling and optimization pass

First measure native depth-2 MTP and MTP-off on the same optimized CUDA candidate with representative 200K requests. Start with real repository context for a coding task and diverse documents for a question-answering task. Keep the exact prompts, token IDs, and generation settings. Run the pinned oracle separately for correctness. Measure the first 512 emitted tokens consistently and capture elapsed time and full-response rates for tasks that run to EOS. Document output differences, draft acceptance, verified and committed tokens per pass, full prefill, time to first token, and peak VRAM.

Use the repetitive continuations for regression checks and wide-verifier measurements. Compare prompt lookup on representative source-reuse tasks if needed, such as returning a complete edited file after changing a small portion. A fresh TODO app run already shows how sharply lookup acceptance can drop when the output is mostly new. [Prompt lookup with GPU recurrent replay](#prompt-lookup-with-gpu-recurrent-replay) · [Fresh TODO app](#fresh-nodejs-todo-app)

The following profiling candidates come from the synthetic MTP-2 runs. Recheck their costs on representative prompts before choosing the next kernel or runtime change.

1. **#5A — Host / sampling / graph-launch gap (`~1.8–2.0 ms/tok` remaining):**
   - Profile the post-#4 host gaps (`q8-inc-kpool`) if needed to isolate CPU sampling/verification (`0.985 ms` in Gap 4 + `2.98 MB` D2H full-vocab logits copy per verify), `17` chunked `cudaGraphLaunch` calls/cycle (`chunk_size` tuning or unchunked decode graph), and GPU-resident `pool_cells`/`pool_idxs`/`pool_mask` to drop the remaining 1.3 MB × 4 H2D copies.
   - Evaluate on-device argmax / backend sampling for greedy and MTP verification so only token IDs (bytes, not 3 MB of FP32 logits) cross PCIe.
2. **#5B — Non-QSA Ampere GPU kernels (`~5.5 ms/tok`):**
   - Fuse high-frequency small elementwise/norm ops (`dsv4_hc_pre`/`post`, `rms_norm_f32` + `quantize_q8_1`, `scale_f32`, `op_sigmoid`/`op_silu`).
   - Evaluate GA102-tuned MoE (`0.99 ms/tok`) and `Q6_K` LM head (`0.63 ms/tok`, especially the two `n=1` draft calls at `488 µs` each).

Check each optimization independently. Report average decode, peak 32-token rolling decode, and median full-accept cycle rate where applicable. Repeat the greedy token comparison, CPU vision, saved-logit, and post-rejection checks.

## Prompt lookup with GPU recurrent replay

The stock `ngram-simple` driver verifies prompt-lookup drafts on the target model and prepares a 63.09 MiB host checkpoint before each speculative batch at 200K. The patch extends the existing Qwen4 GPU recurrent replay mechanism used by native MTP to single-slot lookup when the draft and its anchor fit in one microbatch. The target retains the inputs of the verification batch on the GPU and replays the accepted prefix on a rejection. The same rollback mechanism remains useful when evaluating stronger drafters. [Recurrent replay patch](patches/qwen4-prompt-lookup-replay.patch)

Set `FIT_LOOKUP_DRAFT=7` in `run-fit.sh` to run `ngram-simple` with a three-token lookup and up to seven draft tokens. Use the same single-slot, 200K, 512-output, Q8 K/V setup for both builds. The benchmark loads the candidate CUDA and llama libraries for both builds. The replay run adds `.baseline/lookup-replay/libllama-common.so.1` at the front of `LD_LIBRARY_PATH`. That library was linked from the pinned build with `common.cpp.o` rebuilt from the patched source. A normal candidate build with the patch applied also enables replay.

| Fixture | Rollback | Average tok/s | 32-token peak tok/s | Median 8-token cycle tok/s | Full prefill tok/s | Drafts accepted | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | Host checkpoints | 156.59 | 199.38 | 197.56 | 2,927.43 | 433/459 | 22,658 MiB |
| Code | GPU replay | **263.83** | **288.40** | **283.96** | 2,892.96 | 444/467 | 22,676 MiB |
| Prose | Host checkpoints | 165.70 | 205.44 | 197.14 | 2,943.51 | 438/467 | 22,658 MiB |
| Prose | GPU replay | **257.87** | **290.23** | **284.04** | 2,904.97 | 443/475 | 22,674 MiB |

The average uses the full 512-token stream. The rolling peak counts the 32 tokens after each starting arrival. The cycle median uses consecutive token arrivals separated by less than 1 ms to identify emission bursts and reports the median rate for eight-token bursts. The replay runs eliminated all 66 code and 67 prose speculative host checkpoints. Both reproduced all 512 pinned-oracle greedy tokens and passed the two CPU vision probes. Raw runs are in `.baseline/runs/q8-lookup-n3-m7-{code,prose}-200k-*` and `.baseline/runs/q8-lookup-replay-n3-m7-{code,prose}-200k-20261204T175446/`.

The saved short, deep, resumed, and image-conditioned distributions all matched the oracle's top token and retained full reference support. KL was at most `5.83e-7`. The resumed request reused all 199,488 cached prompt tokens.

The natural code rejection probe checks emitted position 19. Both lookup builds matched the oracle prefix and top token with full reference support. KL against the non-speculative Q8 oracle was `3.48e-5` for GPU replay and `2.81e-5` for host checkpoints. The replay capture requested 32 tokens and the host checkpoint capture requested 20. The host build also reverified a shorter batch after restoring its checkpoint. The KL measurement includes these batch-shape differences. The existing MTP-2 path matched all 32 short-context smoke-test tokens and passed both vision probes.

The fixtures deliberately repeat and favor prompt lookup. They measure the cost of verification and rollback when a cheap draft is available. Code edits and document tasks with different amounts of copied text need their own measurements.

### Fresh Node.js TODO app

The same build received a 140-token prompt for a single-file, dependency-free Node.js app. Both runs used greedy sampling and 204,800 allocated slots, with an empty prompt cache. Each configuration ran once. The runs produced different valid continuations and both generated apps passed HTTP smoke checks for serving the page, adding, completing, reopening, deleting, and retaining tasks across a restart. Run artifacts are in `.baseline/runs/todo-node-fresh-20261204T181622/`.

| Drafter | First 512 avg tok/s | Full response avg tok/s | 32-token peak tok/s | Median full-accept cycle tok/s | Drafts accepted | Emitted tokens | Decode seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompt lookup, up to 7 drafts | 77.98 | 84.37 | 372.27 | 306.91 (8 tokens) | 570/2,442 (23.3%) | 2,366 | 28.03 |
| Native MTP, up to 2 drafts | 147.03 | 147.67 | 188.42 | 173.72 (3 tokens) | 1,511/1,838 (82.2%) | 2,431 | 16.46 |

Prompt lookup had the higher burst rate and the longer completion time. Native MTP is the starting point for fresh generation, with MTP-off as the control for the net gain from drafting. Wider drafting should be judged on accepted tokens per pass, verification latency, and sustained decode together. This is one short-prompt task. Representative 200K application throughput is still unmeasured.
