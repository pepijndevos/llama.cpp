#pragma once

#include "common.cuh"

// "ggml_internal_qsa_kv_cache": a VRAM row cache over a QSA K/V cache kept in pinned, device-mapped host memory.
// The cache is managed on the GPU (no host round trip), see qsa-kv-cache.cu and src/llama-qsa-lru.h.
bool ggml_cuda_qsa_kv_cache_supported(const ggml_tensor * op);
void ggml_cuda_qsa_kv_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_qsa_kv_gather_supported(const ggml_tensor * op);
void ggml_cuda_qsa_kv_gather(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
