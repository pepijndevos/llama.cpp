#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

// Persistent per-QSA-layer VRAM hot-row LRU cache for LLAMA_QWEN4_KV_HOST=1.
// Keeps the most recently accessed QSA KV rows resident on the layer's GPU (e.g. 8192 rows = ~85 MiB
// across all 10 QSA layers for Q8_0) backed by full host-RAM QSA KV, uploading only cache misses
// in coalesced contiguous DMA runs via llama_context::sched_copy_experts.
struct llama_qsa_kv_lru {
    struct miss_run {
        int32_t dst_slot  = 0;
        int32_t count     = 0;
        int32_t stage_off = 0;
    };

    struct stage_buf {
        ggml_backend_buffer_ptr buf;
        size_t                  size = 0;
        uint8_t *               ptr  = nullptr;

        bool ensure(ggml_backend_dev_t dev, size_t need) {
            if (size >= need && ptr != nullptr) {
                return true;
            }
            buf.reset();
            size = 0;
            ptr  = nullptr;
            ggml_backend_buffer_type_t hbuft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
            if (hbuft == nullptr) {
                hbuft = ggml_backend_cpu_buffer_type();
            }
            buf.reset(ggml_backend_buft_alloc_buffer(hbuft, need));
            if (!buf) {
                buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), need));
            }
            if (!buf) {
                return false;
            }
            size = need;
            ptr  = (uint8_t *) ggml_backend_buffer_get_base(buf.get());
            return ptr != nullptr;
        }
    };

    struct layer_state {
        int                il         = -1;
        int32_t            n_slots    = 0;
        ggml_backend_dev_t dev        = nullptr;
        ggml_context_ptr   ctx;
        ggml_backend_buffer_ptr buf;
        ggml_tensor *      k_gpu      = nullptr;
        ggml_tensor *      v_gpu      = nullptr;
        ggml_context_ptr   ctx_state;
        ggml_backend_buffer_ptr buf_state;
        ggml_tensor *      state      = nullptr; // mode 2: the cache state on the GPU, see ggml-cuda/qsa-kv-cache.cu
        ggml_tensor *      gather     = nullptr; // mode 2: scratch of the prompt row gather (ggml_internal_qsa_kv_gather)
        int64_t            kv_size    = 0;
        const void *       last_k_ptr = nullptr;

        std::vector<int32_t>  row_to_slot;
        std::vector<int32_t>  slot_to_row;
        std::vector<uint64_t> slot_stamp;
        uint64_t              step_tick  = 0;
        int32_t               clock_hand = 0;

        std::vector<std::pair<int32_t, int32_t>> miss_pairs; // (dst_slot, host_row)
        std::vector<miss_run>                    miss_runs;

        llama_qsa_kv_lru * parent = nullptr;

        void reset_entries() {
            std::fill(row_to_slot.begin(), row_to_slot.end(), -1);
            std::fill(slot_to_row.begin(), slot_to_row.end(), -1);
            std::fill(slot_stamp.begin(),  slot_stamp.end(),  0);
            step_tick  = 0;
            clock_hand = 0;
            miss_runs.clear();
        }

        void invalidate_idxs(const ggml_tensor * k_idxs) {
            if (!k_idxs || !k_idxs->data) {
                return;
            }
            GGML_ASSERT(k_idxs->type == GGML_TYPE_I64);
            const int64_t * idxs = (const int64_t *) k_idxs->data;
            const int64_t   n    = k_idxs->ne[0];
            for (int64_t i = 0; i < n; ++i) {
                const int64_t row = idxs[i];
                if (row >= 0 && (size_t) row < row_to_slot.size()) {
                    const int32_t s = row_to_slot[(size_t) row];
                    if (s >= 0) {
                        row_to_slot[(size_t) row] = -1;
                        slot_to_row[(size_t) s]   = -1;
                        slot_stamp[(size_t) s]    = 0;
                    }
                }
            }
        }
    };

    // the GPU cache: state header, slot_to_row, stamp, row_to_slot, miss_slot, miss_row
    static constexpr int64_t GPU_HDR = 8;

    int32_t n_slots = 0;
    int32_t min_age = 0; // LLAMA_QWEN4_KV_GPU_AGE: mode 2 evicts the slots used in the last min_age steps last
    int     mode    = 1; // LLAMA_QWEN4_KV_HOST: 1 = LRU planned on the host, 2 = LRU on the GPU over device-mapped host KV
    std::map<int, std::unique_ptr<layer_state>> layers;
    std::unordered_map<ggml_backend_dev_t, stage_buf> k_stages;
    std::unordered_map<ggml_backend_dev_t, stage_buf> v_stages;

    ~llama_qsa_kv_lru() {
        if (mode != 2) {
            return;
        }
        uint64_t n_lookup = 0;
        uint64_t n_miss   = 0;
        for (auto & it : layers) {
            if (it.second && it.second->state) {
                int32_t hdr[GPU_HDR];
                ggml_backend_tensor_get(it.second->state, hdr, 0, sizeof(hdr));
                uint64_t a, b;
                memcpy(&a, hdr + 4, sizeof(a));
                memcpy(&b, hdr + 6, sizeof(b));
                n_lookup += a;
                n_miss   += b;
            }
        }
        if (n_lookup > 0) {
            fprintf(stderr, "[qsa_gpu_cache] %d slots/layer, %zu layers: lookups = %llu, misses = %llu, hit rate = %.2f%%\n", n_slots, layers.size(),
                    (unsigned long long) n_lookup, (unsigned long long) n_miss, 100.0*(1.0 - (double) n_miss/(double) n_lookup));
        }
    }

    explicit llama_qsa_kv_lru(int32_t slots) : n_slots(slots), mode(env_mode()) {
        if (const char * e = std::getenv("LLAMA_QWEN4_KV_GPU_AGE")) {
            min_age = std::atoi(e);
        }
        if (mode == 2 && n_slots < 1024) {
            n_slots = 1024; // the plan kernel scans 1024 slots at a time
        }
    }

    static int env_mode() {
        const char * host_env = std::getenv("LLAMA_QWEN4_KV_HOST");
        return host_env ? std::atoi(host_env) : 0;
    }

    int64_t gpu_state_size(int64_t kv_size) const {
        return GPU_HDR + 2*(int64_t) n_slots + kv_size + 2*(int64_t) n_slots;
    }

    // drop all cached rows, e.g. after the host KV was written outside of the graphs
    void reset_gpu(layer_state & ls) {
        if (ls.state == nullptr) {
            return;
        }
        std::vector<int32_t> init(gpu_state_size(ls.kv_size), 0);
        if (ls.kv_size > 0 && ls.buf) {
            ggml_backend_tensor_get(ls.state, init.data() + 4, 4*sizeof(int32_t), 4*sizeof(int32_t)); // keep the stats
        }
        init[3] = min_age;
        std::fill(init.begin() + GPU_HDR, init.begin() + GPU_HDR + n_slots, -1);
        std::fill(init.begin() + GPU_HDR + 2*n_slots, init.begin() + GPU_HDR + 2*n_slots + ls.kv_size, -1);
        ggml_backend_tensor_set(ls.state, init.data(), 0, init.size()*sizeof(int32_t));
    }

    // mode 2 with --phase-buffers: the slots use the VRAM that the pp phase frees, so they exist only in the tg phase
    bool elastic  = false;
    bool phase_tg = true;

    // zeroed, so that the masked rows (-1 reads slot 0) are finite
    bool alloc_cache(layer_state & ls) {
        ls.k_gpu->data = nullptr; ls.k_gpu->buffer = nullptr;
        ls.v_gpu->data = nullptr; ls.v_gpu->buffer = nullptr;
        ls.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ls.ctx.get(), ggml_backend_dev_buffer_type(ls.dev)));
        if (!ls.buf) {
            park_cache(ls);
            return false;
        }
        ggml_backend_buffer_clear(ls.buf.get(), 0);
        reset_gpu(ls);
        return true;
    }

    // no VRAM: the tensors point at the state, no graph of this phase reads them
    void park_cache(layer_state & ls) {
        ls.buf.reset();
        for (ggml_tensor * t : { ls.k_gpu, ls.v_gpu }) {
            t->buffer = ls.state->buffer;
            t->data   = ls.state->data;
        }
    }

    // called before the pp compute buffers grow and after the tg ones shrink
    void set_phase(bool tg) {
        if (!elastic || mode != 2 || tg == phase_tg) {
            return;
        }
        phase_tg = tg;
        for (auto & it : layers) {
            if (!it.second || !it.second->state) {
                continue;
            }
            if (tg) {
                if (!alloc_cache(*it.second)) {
                    GGML_ABORT("QSA GPU KV cache: out of VRAM for %d slots/layer, lower LLAMA_QWEN4_KV_LRU", n_slots);
                }
            } else {
                park_cache(*it.second);
            }
        }
        if (getenv("LLAMA_QWEN4_KV_GPU_DEBUG") && !layers.empty()) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(layers.begin()->second->dev, &free, &total);
            size_t bytes = 0;
            for (auto & it : layers) {
                bytes += it.second && it.second->buf ? ggml_backend_buffer_get_size(it.second->buf.get()) : 0;
            }
            fprintf(stderr, "[qsa_gpu_cache] %p %s phase: %zu layers, slots %.1f MiB, device free %.1f MiB\n", (void *) this, tg ? "tg" : "pp", layers.size(), bytes/1048576.0, free/1048576.0);
        }
    }

    void reset_all() {
        for (auto & it : layers) {
            if (it.second && it.second->state) {
                reset_gpu(*it.second);
            } else if (it.second) {
                it.second->reset_entries();
            }
        }
    }

    static int32_t env_slots(uint32_t n_ctx) {
        const char * host_env = std::getenv("LLAMA_QWEN4_KV_HOST");
        if (!host_env || host_env[0] == '\0' || host_env[0] == '0') {
            return 0;
        }
        int32_t slots = 8192;
        const char * lru_env = std::getenv("LLAMA_QWEN4_KV_LRU");
        if (lru_env && lru_env[0] != '\0') {
            slots = std::atoi(lru_env);
        }
        if (slots <= 0) {
            return 0;
        }
        if (n_ctx > 0 && (int64_t) slots > (int64_t) n_ctx) {
            slots = (int32_t) n_ctx;
        }
        return slots;
    }

    layer_state * find_layer(int il) {
        auto it = layers.find(il);
        return it != layers.end() ? it->second.get() : nullptr;
    }

    layer_state * get_or_init_layer(
            int                il,
            ggml_type          type_k,
            ggml_type          type_v,
            int64_t            n_embd_head,
            int64_t            n_head_kv,
            ggml_backend_dev_t dev,
            int64_t            kv_size = 0) {
        if (n_slots <= 0 || dev == nullptr) {
            return nullptr;
        }
        auto & ptr = layers[il];
        if (ptr) {
            if (ptr->dev == dev && ptr->kv_size == (mode == 2 ? kv_size : 0) &&
                ptr->k_gpu->type == type_k && ptr->v_gpu->type == type_v &&
                ptr->k_gpu->ne[0] == n_embd_head && ptr->k_gpu->ne[1] == n_head_kv) {
                return ptr.get();
            }
            ptr.reset();
        }

        auto ls = std::make_unique<layer_state>();
        ls->il      = il;
        ls->n_slots = n_slots;
        ls->dev     = dev;
        ls->parent  = this;

        ggml_init_params gparams = {
            /*.mem_size   =*/ 2 * ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ls->ctx.reset(ggml_init(gparams));
        ls->k_gpu = ggml_new_tensor_4d(ls->ctx.get(), type_k, n_embd_head, n_head_kv, n_slots, 1);
        ls->v_gpu = ggml_new_tensor_4d(ls->ctx.get(), type_v, n_embd_head, n_head_kv, n_slots, 1);
        ggml_format_name(ls->k_gpu, "qsa_lru_k-%d", il);
        ggml_format_name(ls->v_gpu, "qsa_lru_v-%d", il);

        if (mode == 2) {
            GGML_ASSERT(kv_size > 0);
            ls->kv_size = kv_size;
            ls->ctx_state.reset(ggml_init(gparams));
            ls->state = ggml_new_tensor_1d(ls->ctx_state.get(), GGML_TYPE_I32, gpu_state_size(kv_size));
            ggml_format_name(ls->state, "qsa_lru_state-%d", il);
            ls->gather = ggml_new_tensor_1d(ls->ctx_state.get(), GGML_TYPE_I32, 2*kv_size + 8);
            ggml_format_name(ls->gather, "qsa_gather_scratch-%d", il);
            ls->buf_state.reset(ggml_backend_alloc_ctx_tensors_from_buft(ls->ctx_state.get(), ggml_backend_dev_buffer_type(dev)));
            if (!ls->buf_state) {
                return nullptr;
            }
            ggml_backend_tensor_memset(ls->state, 0, 0, ggml_nbytes(ls->state));
            {
                // idle gather scratch: every row unmapped, empty union
                std::vector<int32_t> init(2*kv_size + 8, 0);
                std::fill(init.begin(), init.begin() + kv_size, -1);
                ggml_backend_tensor_set(ls->gather, init.data(), 0, ggml_nbytes(ls->gather));
            }
            reset_gpu(*ls);
            // with elastic phases the slots get VRAM only in the tg phase, see set_phase
            if (!elastic || phase_tg) {
                if (!alloc_cache(*ls)) {
                    return nullptr;
                }
            } else {
                park_cache(*ls);
            }
            ptr = std::move(ls);
            return ptr.get();
        }

        ls->buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ls->ctx.get(), ggml_backend_dev_buffer_type(dev)));
        if (!ls->buf) {
            return nullptr;
        }

        // Zero slot 0 so masked (-1) entries read finite zeros on first use
        ggml_backend_tensor_memset(ls->k_gpu, 0, 0, ls->k_gpu->nb[2]);
        ggml_backend_tensor_memset(ls->v_gpu, 0, 0, ls->v_gpu->nb[2]);

        ls->slot_to_row.assign(n_slots, -1);
        ls->slot_stamp.assign(n_slots, 0);

        if (!k_stages[dev].ensure(dev, (size_t) n_slots * ls->k_gpu->nb[2]) ||
            !v_stages[dev].ensure(dev, (size_t) n_slots * ls->v_gpu->nb[2])) {
            return nullptr;
        }

        ptr = std::move(ls);
        return ptr.get();
    }

    // Invoked by llama_context::sched_copy_experts when copying mapped_rows ("qsa_lru_rows-<il>")
    // from CPU to GPU right before the GPU FlashAttention split runs.
    bool copy_and_upload(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst) {
        if (src->op != GGML_OP_CUSTOM || strncmp(src->name, "qsa_lru_rows-", 13) != 0) {
            return false;
        }
        const int il = std::atoi(src->name + 13);
        layer_state * ls = find_layer(il);
        if (ls == nullptr) {
            return false;
        }

        ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(src));

        if (!ls->miss_runs.empty()) {
            const uint8_t * k_stage = k_stages[ls->dev].ptr;
            const uint8_t * v_stage = v_stages[ls->dev].ptr;
            const size_t    k_row   = ls->k_gpu->nb[2];
            const size_t    v_row   = ls->v_gpu->nb[2];

            for (const auto & r : ls->miss_runs) {
                ggml_backend_tensor_set_async(backend, ls->k_gpu,
                        k_stage + (size_t) r.stage_off * k_row,
                        (size_t) r.dst_slot * k_row,
                        (size_t) r.count    * k_row);
                ggml_backend_tensor_set_async(backend, ls->v_gpu,
                        v_stage + (size_t) r.stage_off * v_row,
                        (size_t) r.dst_slot * v_row,
                        (size_t) r.count    * v_row);
            }
            ls->miss_runs.clear();
        }

        // Caller (ggml_backend_sched_compute_splits) synchronizes split_backend once after all split inputs are queued.
        return true;
    }
};
