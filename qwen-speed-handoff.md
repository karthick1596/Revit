# Handoff: faster Qwen token rate (from "QVAC grid in GitHub" session)

## Goal
Raise local token rate for **Qwen** (not Ministral) on my own PC, using the methods QVAC Grid uses.

## QVAC Grid (github.com/tetherto/qvac-grid, Apache-2.0)
- C++20 / LibTorch port of SGLang. Linux + NVIDIA only. OpenAI-compatible `/v1`.
- Qwen support: only **Qwen3.8-27B** (BF16 or NVFP4) on RTX 5090 (32 GB), DGX Spark, H100;
  Qwen3.8-Flash-Next on 2x H100. No GGUF.
- Its Qwen profiles (`configs/model_defaults/qwen3_5.json`):
  - Built-in draft head (NEXTN / MTP): 3 steps, top-k 1, 4 draft tokens
  - FP8 KV cache
  - NVFP4 (4-bit) weights
  - RTX 5090 single GPU: 1 request at a time, memory fraction 0.915, 180K context,
    prefill CUDA graphs off (frees ~1 GB, no speed loss)
- Other speed methods:
  - NGRAM drafting: no draft model, optional external JSONL corpus; cannot combine with NEXTN
  - Adaptive draft length (`configs/speculative/cost-positive-drafts.json`):
    up to 7 steps at 1 request, only 1 step at 64 requests
  - Prefix (radix) cache: reuses an identical prompt start

## My hardware (from my skill notes, not yet confirmed)
- RTX 5060 Ti 16 GB, Windows, models through Ollama
- Grid itself won't fit: Qwen3.8-27B NVFP4 weights are about 16-17 GB
- About 448 GB/s memory bandwidth, so a ~14B Q4 model tops out around 40-45 tok/s

## Plan (same methods, applied to my card)
1. Use a Qwen that fits 100% on the GPU (~14B Q4_K_M). Check with `ollama ps`.
2. Set `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`, then restart Ollama.
3. Set `OLLAMA_NUM_PARALLEL=1`; use `num_ctx` of 16-32K, not the maximum.
4. Speculative decoding through llama.cpp `llama-server` (Ollama lacks it, as far as known).
   It has the same OpenAI-style API, so agents only change the URL. Two options:
   - Small same-family Qwen as a draft model: `-md <small-qwen>.gguf --draft-max 4 --draft-min 1`
   - N-gram lookup, for repetitive C#, JSON and element lists
   - Estimated 1.5-2x faster (not benchmarked)
5. Keep the system prompt byte-identical on every call so its cache is reused.
6. Don't share the GPU with Unreal while the model runs.

## Next steps (in the new session, on my PC)
- Run `nvidia-smi`, `ollama list` and `ollama ps` to confirm the GPU and my current Qwen model.
- Then write an exact `llama-server` launch line sized for 16 GB
  (model + draft model or n-gram lookup, q8_0 KV, context size).
