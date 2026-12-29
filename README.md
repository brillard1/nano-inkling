# nano-inkling

**Fast and memory-efficient local inference for Inkling 2 Mini, a looped mixture-of-experts model.**

<p align="center"><img src="assets/overview.gif" alt="nano-inkling overview" width="900"></p>

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is a looped Mixture-of-Experts model. Each of
its 24 layers routes every token to 8 of 128 experts, and the core layers (6–17) run three times per token with shared
weights, so a token makes 48 layer visits. nano-inkling is a lightweight engine written from scratch in PyTorch,
Triton, CUDA and C++. It treats each visit as the unit of work and plans GPU memory, CPU work and the KV cache around
the loop. As a result, nano-inkling runs the full 26.4B-parameter model (19.5 GB) on just 4 GB of GPU memory and 16 GB of RAM.

## Getting started

```bash
git clone https://github.com/brillard1/nano-inkling
cd nano-inkling
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu126
nano-inkling download
nano-inkling chat                  # use the whole GPU
nano-inkling chat --gpu-mem 4GB    # limit GPU memory; the remaining experts run on the CPU
nano-inkling serve --port 8000     # OpenAI-compatible server
```

**Tested on:** RTX A4000, L40S, A100 and H100. The full model fits on a GPU with about
30 GB; with less, the remaining experts run on the CPU, down to 4 GB of GPU memory.

## Key ideas

- Expert placement weighted by visits: when the GPU cannot hold every expert, it keeps the ones used most often. Experts in the looped layers are used three times per token, so they count three times.
- Rolling buffer KV cache: most layers use sliding-window attention and only look at the last 1,024 tokens, so their cache is a fixed-size buffer that overwrites the oldest entries. Only the few global-attention layers keep the whole context (Mistral 7B).
- Experts read in place: the CPU kernels read the checkpoint's NVFP4/MXFP8 format straight from the memory-mapped file, so the engine itself allocates only about 1 GB, and the rest is file cache the operating system can free. Engines that offload experts instead keep a second, pinned copy of them in RAM, which roughly doubles their RAM use.
- Hybrid CPU/GPU prefill: while the prompt is processed, each expert that is not on the GPU is either computed on the CPU or copied to the GPU, whichever is predicted to be faster, and the two run in parallel (Fiddler, HybriMoE).

## Engine

- Custom NVFP4/MXFP8 MoE, attention and fused kernels, with CUDA graphs.
- Speculative decoding with the DSpark drafter and a confidence-based verify length.
- Optional FP8 KV cache (`--kv-cache-dtype fp8`), which halves the KV cache memory.
- An OpenAI-compatible server and an interactive CLI.

## Performance

End-to-end time to generate 256 tokens, including prompt processing, measured with a 16-bit KV cache in all engines. Speedup is relative to the next-fastest engine. Versions: llama.cpp b13358, Strata v0.2.33, vLLM 0.35.0.

| GPU memory | prompt | nano-inkling | llama.cpp | Strata | vLLM | speedup |
|---|---|---:|---:|---:|---:|---:|
| 4 GB (A4000) | 1k | **28.9 s** | 42.6 s | 53.3 s | OOM | 1.5× |
| | 8k | **40.6 s** | 82.2 s | 136.9 s | OOM | 2.0× |
| 8 GB (A100) | 1k | **6.3 s** | 10.8 s | 9.9 s | OOM | 1.6× |
| | 8k | **8.9 s** | 17.7 s | 25.3 s | OOM | 2.0× |
| 94 GB (H100 NVL) | 1k | 0.76 s | 1.66 s | 1.74 s | **0.74 s** | 0.97× |
| | 128k | **11.2 s** | 96.8 s | 45.6 s | 13.3 s | 1.2× |
| | 1M | **242 s** | 5,554 s | 1,320 s | OOM | 5.5× |

**Memory**

| | nano-inkling | llama.cpp | Strata | vLLM |
|---|---:|---:|---:|---:|
| KV cache at 1M tokens | **32 GiB** | ~44 GiB | **32 GiB** | 61 GiB |
| GPU peak at 1M tokens (H100 NVL) | 55.6 GiB | 61.8 GiB | **53.2 GiB** | OOM |
| Runs with 16 GB RAM (GPU memory 4–16 GB) | **at every budget** | only at 16 GB | killed at load | OOM |

## License

MIT
