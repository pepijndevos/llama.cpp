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

    int32_t n_slots = 0;
    std::map<int, std::unique_ptr<layer_state>> layers;
    std::unordered_map<ggml_backend_dev_t, stage_buf> k_stages;
    std::unordered_map<ggml_backend_dev_t, stage_buf> v_stages;

    explicit llama_qsa_kv_lru(int32_t slots) : n_slots(slots) {}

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
            ggml_backend_dev_t dev) {
        if (n_slots <= 0 || dev == nullptr) {
            return nullptr;
        }
        auto & ptr = layers[il];
        if (ptr) {
            if (ptr->dev == dev &&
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
