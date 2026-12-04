# qwen4ampere agent handoff

The repository begins with the project plan. The next task is the fit and correctness baseline described below.

## Scope

- Target Qwen4-35B-A3B on one stock 24 GiB RTX 3090. Build the custom CUDA path for `sm_86`. Other GPUs are outside project scope.
- Use the published Unsloth GGUFs, engram, and vision projector. The weight quantization floor is `UD-IQ4_XS`. Keep custom packing and load-time weight repacking out of scope. CUDA kernels may dequantize GGUF blocks during execution.
- Preserve at least 200,000 actual prompt tokens with room for generation and at least 8-bit precision for both K and V throughout the retained history. Preserve working image input. CPU vision is acceptable.
- Aim for at least 100 emitted tokens/s on a single stream after 200K prefill and at least 2,000 prompt tokens/s averaged over the full prefill. Treat 200 emitted tokens/s or higher at that depth as the stretch goal.

## Start here

1. Pin a Qwen4-capable upstream llama.cpp revision as the oracle. Qwen4 support landed in `74e7f44`. Record the upstream and candidate commits, GGUF and projector revisions or hashes, driver and CUDA versions, run flags, prompt fixtures, and available VRAM. Keep the oracle free of candidate optimization patches.
2. Sweep `UD-IQ4_XS`, `UD-IQ4_NL`, `UD-Q4_K_S`, and `UD-Q4_K_M` in ascending file size. Use one sequence, 204,800 allocated tokens, `q8_0` K and V, host-mapped engram, GPU-resident experts, and MTP off. Prefill 200,000 actual tokens, generate 512, and verify the runtime's tensor and cache placement. Record out-of-memory points and peak prefill VRAM. Check image input and CPU vision with the same quant and cache settings.
3. Establish logit parity with identical artifacts, teacher-forced token IDs, positions, and image inputs. Record KL divergence, top-1 agreement, and reference logit margins at disagreements. Sample short positions and positions near 200K. Check chunked prefill, cache resume, and image-conditioned logits. Use reference runs across valid batch shapes to establish tolerances for numerical drift.
4. Measure full prefill throughput, final-chunk prefill throughput, time to first token, and single-stream generation throughput. Use fixed prose and code workloads at short and deep context. Report accepted output tokens per wall-clock second during generation. Record cache reuse and MTP settings with each measurement.

## Optimize after profiling

Keep llama.cpp and ggml for model loading, vision, serving, and the initial execution path. Profile Qwen Sparse Attention (QSA) scoring, top-k selection, selected-row attention, routed experts, Gated DeltaNet state, the output head, and host synchronizations at depth. Measure GPU memory traffic per emitted token alongside time per kernel. Start with targeted CUDA changes and compare each change to the same pinned baseline.

Use Strata as a reference for pooled QSA keys, selected-row attention on INT8 KV, and expert-grouped prefill. Use qwen38-megakernel for persistent scheduling and on-device verification ideas, and NInfer-3090 for GA102 MoE kernels and recurrent-state replay. Measure Qwen4's own kernels before borrowing design choices. Only pursue a dedicated decode loop if the profile shows a meaningful cost at the graph boundary.

Evaluate MTP after the baseline passes. Compare off and draft depths 1 and 2 on the same workloads and at the same context depth. Check rollback by comparing the next logits after rejection with the no-draft path. Report acceptance, committed-token throughput, and VRAM overhead.

- [Strata](https://github.com/Niko1221/Strata)
- [qwen38-megakernel](https://github.com/cutlerbenjamin1-cmd/qwen38-megakernel)
- [NInfer-3090](https://github.com/Don-Chad/ninfer-3090)
