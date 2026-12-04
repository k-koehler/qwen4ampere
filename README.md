# qwen4ampere

Run Qwen4-35B-A3B on one 24 GiB NVIDIA GeForce RTX 3090 (GA102, CUDA `sm_86`). The project uses Unsloth's published GGUFs and tunes the runtime for long-context inference on this card.

## Targets

| Requirement | Target |
| --- | --- |
| Model weights | Unsloth `UD-IQ4_XS` or higher |
| Context | At least 200,000 actual prompt tokens with room to generate |
| KV precision | At least 8 bits per cached value for both K and V over the entire retained history. Start with `q8_0` for both. |
| Vision | Image input works. The vision encoder and projector may run on CPU. |
| Single-stream decode | Aim for at least 100 emitted tokens/s after a 200K prompt. Stretch goal is 200 tokens/s or higher. |
| Prefill | Aim for at least 2,000 prompt tokens/s on the full 200K prompt. Measure the final chunk separately. |

## Stack

Start with a thin llama.cpp fork in C++ and CUDA. Reuse llama.cpp's model loader, tokenizer, chat template, and vision integration. Keep ggml for graph execution and allocation. Use Unsloth's model, engram, and vision projector as published. Custom packing and load-time weight repacking are out of scope.

Keep a separate, pinned upstream llama.cpp build as the logits oracle. Add targeted CUDA kernels after profiling. A dedicated decode loop inside the fork is an option if the measurements justify it.

## First milestone

Produce a reproducible fit report for `UD-IQ4_XS`, `UD-IQ4_NL`, `UD-Q4_K_S`, and `UD-Q4_K_M`. Start with a single sequence, a 204,800-token allocation, a real 200,000-token prompt, Q8 K and V, the engram on the host, all experts on GPU, and multi-token prediction (MTP) disabled. A quant passes the fit test after completing prefill and generating 512 tokens. Verify image input with the same quant and memory settings.

Record peak VRAM, prefill and decode throughput, vision results, and logit agreement. Use the results to choose the first CUDA optimization.

- [Qwen4-35B-A3B model and architecture](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Unsloth GGUFs and projector](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- [Unsloth Qwen4 guide](https://unsloth.ai/docs/models/qwen4)
- [Upstream llama.cpp Qwen4 support](https://github.com/ggml-org/llama.cpp/pull/33626)
