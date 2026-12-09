#include "qsa-kv-cache.cuh"

// VRAM row cache over a K/V cache in pinned host memory that the GPU reads and writes directly (UVA).
// One node per QSA layer and step, no host synchronization:
//   1. write the new K/V rows to the host cache, and to their cache slot if the row is cached
//   2. plan: look up the selected rows, give the misses a slot (clock over the slots not used in this step)
//   3. fill: copy the missed rows from host memory to their slots
//   4. dst: the selected rows mapped to cache slots, -1 for the rows past n_kv
// mode 1 only drops the written rows from the cache (their host rows are written by another node).
//
// srcs: 0 sel_rows I32 [n_res, n_groups] (or NULL in mode 1), 1 k_new, 2 v_new: [row, n_new] of the cache types,
//       3 idxs I64 [n_new], 4 state I32, 5 k_cache [.., n_slots], 6 v_cache [.., n_slots]
// op params (from GGML_INTERNAL_OP_PARAMS): host_k (i64), host_v (i64), n_kv, kv_size, mode, max_req
// state: hdr[8] (tick, hand, n_miss), slot_to_row[n_slots], stamp[n_slots], row_to_slot[kv_size], miss_slot[max_req], miss_row[max_req]

#define QSA_KV_HDR       8
#define QSA_KV_PLAN_NT   1024
#define QSA_KV_FILL_ROWS 8

struct qsa_kv_state {
    int32_t  * hdr;
    int32_t  * slot_to_row;
    uint32_t * stamp;
    int32_t  * row_to_slot;
    int32_t  * miss_slot;
    int32_t  * miss_row;
};

static __device__ __forceinline__ void qsa_copy_row(char * dst, const char * src, const int64_t n, const int lane, const int nlanes) {
    if ((((uintptr_t) dst | (uintptr_t) src | (uintptr_t) n) & 15) == 0) {
        for (int64_t i = lane; i < n/16; i += nlanes) {
            ((int4 *) dst)[i] = ((const int4 *) src)[i];
        }
    } else if ((((uintptr_t) dst | (uintptr_t) src | (uintptr_t) n) & 3) == 0) {
        for (int64_t i = lane; i < n/4; i += nlanes) {
            ((int *) dst)[i] = ((const int *) src)[i];
        }
    } else {
        for (int64_t i = lane; i < n; i += nlanes) {
            dst[i] = src[i];
        }
    }
}

// one block per new row
static __global__ void qsa_kv_write_kernel(
        const char * k_new, const int64_t k_new_nb1, const char * v_new, const int64_t v_new_nb1, const int64_t * idxs,
        char * host_k, char * host_v, char * cache_k, char * cache_v, const int64_t row_k, const int64_t row_v,
        qsa_kv_state st, const int kv_size, const int invalidate) {
    const int64_t row = idxs[blockIdx.x];
    if (row < 0 || row >= kv_size) {
        return;
    }
    const int32_t s = st.row_to_slot[row];
    if (invalidate) {
        if (threadIdx.x == 0 && s >= 0) {
            st.row_to_slot[row] = -1;
            st.slot_to_row[s]   = -1;
            st.stamp[s]         = 0;
        }
        return;
    }
    const char * k_src = k_new + blockIdx.x*k_new_nb1;
    const char * v_src = v_new + blockIdx.x*v_new_nb1;
    qsa_copy_row(host_k + row*row_k, k_src, row_k, threadIdx.x, blockDim.x);
    qsa_copy_row(host_v + row*row_v, v_src, row_v, threadIdx.x, blockDim.x);
    if (s >= 0) {
        qsa_copy_row(cache_k + s*row_k, k_src, row_k, threadIdx.x, blockDim.x);
        qsa_copy_row(cache_v + s*row_v, v_src, row_v, threadIdx.x, blockDim.x);
    }
}

// one block of QSA_KV_PLAN_NT threads
static __global__ void qsa_kv_plan_kernel(
        const int32_t * sel, const int64_t n_res, const int64_t n_groups, const int64_t sel_nb1,
        int32_t * dst, qsa_kv_state st, const int n_slots, const int n_kv) {
    __shared__ uint32_t s_tick;
    __shared__ int      s_hand;
    __shared__ int      s_nmiss;
    __shared__ int      s_nvict;
    __shared__ int      s_nvalid;

    const int tid = threadIdx.x;
    if (tid == 0) {
        s_tick  = (uint32_t) st.hdr[0] + 1;
        if (s_tick == 0) {
            s_tick = 1; // stamp 0 means never used
        }
        st.hdr[0] = (int32_t) s_tick;
        s_hand  = st.hdr[1];
        s_nmiss  = 0;
        s_nvict  = 0;
        s_nvalid = 0;
    }
    __syncthreads();
    const uint32_t tick = s_tick;
    const int64_t  n    = n_res*n_groups;

    // hits get the stamp of this step, each missed row is listed once
    for (int64_t e = tid; e < n; e += blockDim.x) {
        const int32_t row = sel[(e/n_res)*sel_nb1 + e%n_res];
        if (row < 0 || row >= n_kv) {
            continue;
        }
        atomicAdd(&s_nvalid, 1);
        const int32_t s = st.row_to_slot[row];
        if (s >= 0) {
            st.stamp[s] = tick;
        } else if (s == -1) {
            if (atomicCAS(&st.row_to_slot[row], -1, -2) == -1) {
                const int i = atomicAdd(&s_nmiss, 1);
                st.miss_row[i] = row;
            }
        }
    }
    __syncthreads();

    // the clock hand takes the slots that this step does not use
    const int n_miss = s_nmiss;
    int base = s_hand;
    if (n_miss > 0) {
        // second chance: first skip the slots used in the last min_age steps (hdr[3]), then any slot not used in this step
        const uint32_t min_age = (uint32_t) max(st.hdr[3], 1);
        int  scanned = 0;
        bool done    = false;
        while (!done) {
            const int slot = (base + tid) % n_slots;
            const uint32_t age = tick - st.stamp[slot];
            if (age != 0 && (age >= min_age || scanned >= n_slots || st.slot_to_row[slot] < 0)) {
                const int r = atomicAdd(&s_nvict, 1);
                if (r < n_miss) {
                    const int32_t row = st.miss_row[r];
                    const int32_t old = st.slot_to_row[slot];
                    if (old >= 0) {
                        st.row_to_slot[old] = -1;
                    }
                    st.slot_to_row[slot] = row;
                    st.row_to_slot[row]  = slot;
                    st.stamp[slot]       = tick;
                    st.miss_slot[r]      = slot;
                }
            }
            base = (base + blockDim.x) % n_slots;
            scanned += blockDim.x;
            __syncthreads();
            done = s_nvict >= n_miss;
            __syncthreads();
        }
    }
    if (tid == 0) {
        st.hdr[1] = base;
        st.hdr[2] = n_miss;
        // stats for the host: lookups and misses (64-bit counters at hdr[4] and hdr[6])
        atomicAdd((unsigned long long *) (st.hdr + 4), (unsigned long long) s_nvalid);
        atomicAdd((unsigned long long *) (st.hdr + 6), (unsigned long long) n_miss);
    }

    for (int64_t e = tid; e < n; e += blockDim.x) {
        const int32_t row = sel[(e/n_res)*sel_nb1 + e%n_res];
        dst[e] = row < 0 || row >= n_kv ? -1 : st.row_to_slot[row];
    }
}

// one warp per missed row
static __global__ void qsa_kv_fill_kernel(
        const char * host_k, const char * host_v, char * cache_k, char * cache_v, const int64_t row_k, const int64_t row_v,
        qsa_kv_state st) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int r    = blockIdx.x*QSA_KV_FILL_ROWS + threadIdx.x/WARP_SIZE;
    if (r >= st.hdr[2]) {
        return;
    }
    const int64_t row  = st.miss_row[r];
    const int64_t slot = st.miss_slot[r];
    qsa_copy_row(cache_k + slot*row_k, host_k + row*row_k, row_k, lane, WARP_SIZE);
    qsa_copy_row(cache_v + slot*row_v, host_v + row*row_v, row_v, lane, WARP_SIZE);
}

struct qsa_kv_op_params {
    int64_t host_k;
    int64_t host_v;
    int32_t n_kv;
    int32_t kv_size;
    int32_t mode;
    int32_t max_req;
};

bool ggml_cuda_qsa_kv_cache_supported(const ggml_tensor * op) {
    const ggml_tensor * state = op->src[4];
    const ggml_tensor * kc    = op->src[5];
    const ggml_tensor * vc    = op->src[6];
    if (state == nullptr || kc == nullptr || vc == nullptr || state->type != GGML_TYPE_I32 || op->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->src[0] != nullptr && op->src[0]->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->src[3] != nullptr && op->src[3]->type != GGML_TYPE_I64) {
        return false;
    }
    return kc->ne[2] >= QSA_KV_PLAN_NT && ggml_is_contiguous(kc) && ggml_is_contiguous(vc);
}

void ggml_cuda_qsa_kv_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    qsa_kv_op_params p;
    memcpy(&p, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(p));

    const ggml_tensor * sel   = dst->src[0];
    const ggml_tensor * k_new = dst->src[1];
    const ggml_tensor * v_new = dst->src[2];
    const ggml_tensor * idxs  = dst->src[3];
    ggml_tensor       * state = dst->src[4];
    ggml_tensor       * kc    = dst->src[5];
    ggml_tensor       * vc    = dst->src[6];

    const int     n_slots = (int) kc->ne[2];
    const int64_t row_k   = kc->nb[2];
    const int64_t row_v   = vc->nb[2];

    int32_t * base = (int32_t *) state->data;
    qsa_kv_state st;
    st.hdr         = base;
    st.slot_to_row = base + QSA_KV_HDR;
    st.stamp       = (uint32_t *) (st.slot_to_row + n_slots);
    st.row_to_slot = (int32_t *) (st.stamp + n_slots);
    st.miss_slot   = st.row_to_slot + p.kv_size;
    st.miss_row    = st.miss_slot + p.max_req;
    GGML_ASSERT(ggml_nelements(state) >= QSA_KV_HDR + 2*(int64_t) n_slots + p.kv_size + 2*(int64_t) p.max_req);

    char * host_k = (char *) (intptr_t) p.host_k;
    char * host_v = (char *) (intptr_t) p.host_v;

    cudaStream_t stream = ctx.stream();

    if (idxs != nullptr && ggml_nelements(idxs) > 0) {
        const bool inv = p.mode == 1;
        GGML_ASSERT(inv || (k_new != nullptr && v_new != nullptr));
        GGML_ASSERT(inv || (ggml_row_size(k_new->type, k_new->ne[0]) == row_k && ggml_row_size(v_new->type, v_new->ne[0]) == row_v));
        qsa_kv_write_kernel<<<(unsigned) ggml_nelements(idxs), 128, 0, stream>>>(
            inv ? nullptr : (const char *) k_new->data, inv ? 0 : k_new->nb[1],
            inv ? nullptr : (const char *) v_new->data, inv ? 0 : v_new->nb[1],
            (const int64_t *) idxs->data, host_k, host_v, (char *) kc->data, (char *) vc->data, row_k, row_v,
            st, p.kv_size, inv ? 1 : 0);
        CUDA_CHECK(cudaGetLastError());
    }

    if (p.mode == 1 || sel == nullptr) {
        return;
    }

    const int64_t n_res    = sel->ne[0];
    const int64_t n_groups = ggml_nrows(sel);
    GGML_ASSERT(n_res*n_groups <= p.max_req && n_res*n_groups < n_slots);
    GGML_ASSERT(sel->nb[0] == sizeof(int32_t) && ggml_is_contiguous(dst));

    qsa_kv_plan_kernel<<<1, QSA_KV_PLAN_NT, 0, stream>>>(
        (const int32_t *) sel->data, n_res, n_groups, sel->nb[1]/sizeof(int32_t), (int32_t *) dst->data, st, n_slots, p.n_kv);
    CUDA_CHECK(cudaGetLastError());

    const int64_t n_fill_blocks = (n_res*n_groups + QSA_KV_FILL_ROWS - 1)/QSA_KV_FILL_ROWS;
    qsa_kv_fill_kernel<<<(unsigned) n_fill_blocks, QSA_KV_FILL_ROWS*WARP_SIZE, 0, stream>>>(
        host_k, host_v, (char *) kc->data, (char *) vc->data, row_k, row_v, st);
    CUDA_CHECK(cudaGetLastError());
}

// ggml_internal_qsa_kv_gather: the prompt ubatches attend over the union of the selected rows, gathered from the
// device-mapped host K/V into a compact buffer, instead of uploading the whole K/V of the layer
//   mode 0, dst I32 [n_res, n_groups]: the selected rows mapped to their position in the union (-1 past n_kv)
//   mode 1, dst [row, n_u, 2] of the cache type: K (i3 = 0) and V (i3 = 1) of the union, from the host rows
// srcs: 0 sel_rows I32 [n_res, n_groups] (mode 0) or the mode 0 node (mode 1, orders the two), 1 scratch I32:
//       map[kv_size] (-1 when idle), cnt at [kv_size], union rows from [kv_size + 8]
// mode 1 returns the scratch to idle, so the two nodes come in pairs

static __global__ void qsa_gather_mark_kernel(const int32_t * sel, const int64_t n_res, const int64_t n, const int64_t sel_nb1,
        int32_t * map, int32_t * cnt, int32_t * urow, const int n_kv) {
    const int64_t e = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (e >= n) {
        return;
    }
    const int32_t row = sel[(e/n_res)*sel_nb1 + e%n_res];
    if (row < 0 || row >= n_kv) {
        return;
    }
    if (atomicCAS(&map[row], -1, -2) == -1) {
        const int32_t s = atomicAdd(cnt, 1);
        urow[s]  = row;
        map[row] = s;
    }
}

static __global__ void qsa_gather_map_kernel(const int32_t * sel, const int64_t n_res, const int64_t n, const int64_t sel_nb1,
        const int32_t * map, int32_t * dst, const int n_kv) {
    const int64_t e = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (e >= n) {
        return;
    }
    const int32_t row = sel[(e/n_res)*sel_nb1 + e%n_res];
    dst[e] = row < 0 || row >= n_kv ? -1 : map[row];
}

// one warp per union row; row 0 is zeroed when the union is empty, the -1 entries read it
static __global__ void qsa_gather_fill_kernel(const char * host_k, const char * host_v, char * dst_k, char * dst_v, const int64_t row_sz,
        const int32_t * cnt, const int32_t * urow) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int r    = blockIdx.x*QSA_KV_FILL_ROWS + threadIdx.x/WARP_SIZE;
    const int n    = *cnt;
    if (r >= n) {
        if (r == 0) {
            for (int64_t i = lane; i < row_sz; i += WARP_SIZE) {
                dst_k[i] = 0;
                dst_v[i] = 0;
            }
        }
        return;
    }
    const int64_t row = urow[r];
    qsa_copy_row(dst_k + r*row_sz, host_k + row*row_sz, row_sz, lane, WARP_SIZE);
    qsa_copy_row(dst_v + r*row_sz, host_v + row*row_sz, row_sz, lane, WARP_SIZE);
}

static __global__ void qsa_gather_reset_kernel(int32_t * map, const int32_t * cnt, const int32_t * urow, const int64_t n_u) {
    const int64_t r = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (r < n_u && r < *cnt) {
        map[urow[r]] = -1;
    }
}

static __global__ void qsa_gather_clear_kernel(int32_t * cnt) {
    *cnt = 0;
}

bool ggml_cuda_qsa_kv_gather_supported(const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * scr  = op->src[1];
    if (src0 == nullptr || scr == nullptr || src0->type != GGML_TYPE_I32 || scr->type != GGML_TYPE_I32 || !ggml_is_contiguous(scr)) {
        return false;
    }
    return op->type == GGML_TYPE_I32 || ggml_is_contiguous(op);
}

void ggml_cuda_qsa_kv_gather(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    qsa_kv_op_params p;
    memcpy(&p, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(p));

    const ggml_tensor * src0 = dst->src[0];
    int32_t * scr  = (int32_t *) dst->src[1]->data;
    int32_t * map  = scr;
    int32_t * cnt  = scr + p.kv_size;
    int32_t * urow = scr + p.kv_size + 8;
    GGML_ASSERT(ggml_nelements(dst->src[1]) >= 2*(int64_t) p.kv_size + 8);

    cudaStream_t stream = ctx.stream();

    if (p.mode == 0) {
        GGML_ASSERT(src0->nb[0] == sizeof(int32_t) && ggml_is_contiguous(dst));
        const int64_t n_res = src0->ne[0];
        const int64_t n     = n_res*ggml_nrows(src0);
        const int     nb    = (int) ((n + 255)/256);
        qsa_gather_mark_kernel<<<nb, 256, 0, stream>>>((const int32_t *) src0->data, n_res, n, src0->nb[1]/sizeof(int32_t), map, cnt, urow, p.n_kv);
        qsa_gather_map_kernel<<<nb, 256, 0, stream>>>((const int32_t *) src0->data, n_res, n, src0->nb[1]/sizeof(int32_t), map, (int32_t *) dst->data, p.n_kv);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int64_t n_u    = dst->ne[2];
    const int64_t row_sz = dst->nb[2];
    GGML_ASSERT(dst->ne[3] == 2 && dst->nb[3] == n_u*row_sz && n_u <= p.kv_size);
    char * dst_k = (char *) dst->data;
    char * dst_v = dst_k + dst->nb[3];

    qsa_gather_fill_kernel<<<(unsigned) ((n_u + QSA_KV_FILL_ROWS - 1)/QSA_KV_FILL_ROWS), QSA_KV_FILL_ROWS*WARP_SIZE, 0, stream>>>(
        (const char *) (intptr_t) p.host_k, (const char *) (intptr_t) p.host_v, dst_k, dst_v, row_sz, cnt, urow);
    qsa_gather_reset_kernel<<<(unsigned) ((n_u + 255)/256), 256, 0, stream>>>(map, cnt, urow, n_u);
    qsa_gather_clear_kernel<<<1, 1, 0, stream>>>(cnt);
    CUDA_CHECK(cudaGetLastError());
}
