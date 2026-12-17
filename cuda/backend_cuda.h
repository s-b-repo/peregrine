#ifndef COLIBRI_BACKEND_CUDA_H
#define COLIBRI_BACKEND_CUDA_H

#include <stddef.h>
#include <stdint.h>

/* COLI_CUDA_DLLEXPORT marks functions exported from coli_cuda.dll on Windows.
 * Define COLI_CUDA_BUILDING_DLL when compiling the .cu into the DLL (so the
 * functions are __declspec(dllexport)); the host loader does NOT include this
 * header's declarations — it resolves symbols at runtime via GetProcAddress. */
#if defined(_WIN32) && defined(COLI_CUDA_BUILDING_DLL)
#define COLI_CUDA_DLLEXPORT __declspec(dllexport)
#else
#define COLI_CUDA_DLLEXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define COLI_CUDA_MAX_DEVICES 16

/* Opaque, persistent device copy of one resident quantized tensor. */
typedef struct ColiCudaTensor ColiCudaTensor;

/* Opaque captured+instantiated CUDA graph of a device's managed stream. */
typedef struct ColiCudaGraph ColiCudaGraph;

/* Devices are CUDA ordinals, not positions in the input list. */
COLI_CUDA_DLLEXPORT int coli_cuda_init(const int *devices, int count);
COLI_CUDA_DLLEXPORT void coli_cuda_shutdown(void);
/* contexts THIS PROCESS initialized — the set you may address */
COLI_CUDA_DLLEXPORT int coli_cuda_device_count(void);
/* devices the DRIVER reports, before/without init — "does this host have a GPU" */
COLI_CUDA_DLLEXPORT int coli_cuda_probe_device_count(void);
COLI_CUDA_DLLEXPORT int coli_cuda_device_at(int index);
COLI_CUDA_DLLEXPORT int coli_cuda_mem_info(int device, size_t *free_bytes, size_t *total_bytes);
/* device < 0 returns aggregate statistics for all configured devices. */
COLI_CUDA_DLLEXPORT void coli_cuda_stats(int device, size_t *tensor_count, size_t *tensor_bytes);
COLI_CUDA_DLLEXPORT void coli_cuda_group_stats(uint64_t *calls, uint64_t *experts, uint64_t *rows,
                           double *h2d_ms, double *kernel_ms, double *d2h_ms);

/* Upload without executing, so capacity failures happen during model startup. */
COLI_CUDA_DLLEXPORT int coli_cuda_tensor_upload(ColiCudaTensor **tensor,
                            const void *weights, const float *scales,
                            int fmt, int I, int O, int device);

/*
 * y[S,O] = x[S,I] @ W[O,I]^T.
 * fmt matches QT in glm.c: 0=f32, 1=int8, 2=int4, 3=int2.
 * The first successful call uploads W and its row scales; later calls reuse it.
 * Returns 1 on success and 0 when CUDA is not initialized or the format is invalid.
 */
COLI_CUDA_DLLEXPORT int coli_cuda_matmul(ColiCudaTensor **tensor,
                     float *y, const float *x,
                     const void *weights, const float *scales,
                     int fmt, int S, int I, int O, int device);

/* Glm5Next SwiGLU clamp for every device expert path (`swiglu_limit`, 0 = off):
 * gate clamps to `<= limit`, up to `[-limit, limit]`, before SiLU multiply.
 * Process-global, set once before the first dispatch; the reader reports the
 * live value so a caller can verify the clamp it asked for took effect. */
COLI_CUDA_DLLEXPORT void coli_cuda_set_swiglu_limit(float limit);
COLI_CUDA_DLLEXPORT float coli_cuda_swiglu_limit(void);

/* Fused expert pipeline: y = down(silu(gate(x)) * up(x)).  All three tensors
 * must already be resident on one device.  Activations cross PCIe once in
 * each direction instead of once per matrix. */
COLI_CUDA_DLLEXPORT int coli_cuda_expert_mlp(ColiCudaTensor *gate, ColiCudaTensor *up,
                         ColiCudaTensor *down, float *y, const float *x, int S);

/* Prefill-oriented shared expert path.  INT4 weights stay packed in global
 * memory, activations are converted to FP16 per tile, and Tensor Cores
 * accumulate into FP32.  Unlike COLI_CUDA_TC_INT4 this does not quantize the
 * activation to INT4. */
COLI_CUDA_DLLEXPORT int coli_cuda_shared_mlp_w4a16(ColiCudaTensor *gate, ColiCudaTensor *up,
                               ColiCudaTensor *down, float *y,
                               const float *x, int S);

/* The same SwiGLU MLP for a SINGLE activation row (decode), in GEMV form: no
 * WMMA fragments, so it does not pay the 16x row waste that makes the w4a16
 * entry sit an order of magnitude above the device's bandwidth floor at S == 1.
 * Batched shapes should keep using the w4a16 entry, whose fragments are full. */
COLI_CUDA_DLLEXPORT int coli_cuda_dense_mlp_gemv(ColiCudaTensor *gate, ColiCudaTensor *up,
                               ColiCudaTensor *down, float *y, const float *x);

/* One int4 weight against one activation row: y[O] = W[O,I] . x[I]. The
 * single-weight form of the GEMV above — what attention/GDN projections and
 * lm_head need, i.e. the per-token weight bytes the MLP triple does not cover. */
COLI_CUDA_DLLEXPORT int coli_cuda_w4_matvec(ColiCudaTensor *w, float *y, const float *x);

/* Packed group of same-shaped experts. Inputs and outputs contain sum(rows)
 * consecutive [D] rows in call order. */
COLI_CUDA_DLLEXPORT int coli_cuda_expert_group(ColiCudaTensor *const *gates,
                           ColiCudaTensor *const *ups,
                           ColiCudaTensor *const *downs,
                           const int *rows, int count,
                           float *y, const float *x);

/* Same dispatch with an explicit WMMA fragment shape for the W4A16 Tensor Core
 * arm (COLI_CUDA_TC_W4A16). Legal fp16 shapes are 16x16x16, 32x8x16 and 8x32x16;
 * 0/0/0 or anything else means "the 16x16x16 default", which is what
 * coli_cuda_expert_group passes. `WmmaTuner` measures per (D, I, count, rows)
 * shape and selects. Fragment shapes are compile-time in WMMA, so this selects
 * among instantiations rather than parameterizing one.
 *
 * `arm_out` (may be NULL) reports which kernel arm ran: 0 = int4 Tensor Core,
 * 1 = W4A16 Tensor Core (the only one the tile reaches), 2 = packed-W4,
 * 3 = generic. A tuner needs it to know whether its tile was consulted at all. */
COLI_CUDA_DLLEXPORT int coli_cuda_expert_group_tiled(ColiCudaTensor *const *gates,
                           ColiCudaTensor *const *ups,
                           ColiCudaTensor *const *downs,
                           const int *rows, int count,
                           float *y, const float *x,
                           int tile_m, int tile_n, int tile_k,
                           int *arm_out);

/* Same dispatch, with the layer-level gate-weighted reduce fused on the device.
 * `out` is [s_n, D] instead of [sum(rows), D]: output row `s` accumulates the
 * y-rows listed in row_idx[row_ptr[s] .. row_ptr[s+1]], each scaled by rw[].
 * CSR, ascending, no atomics — so the sum order is fixed by the caller's layout
 * and the result is identical run to run. */
COLI_CUDA_DLLEXPORT int coli_cuda_expert_group_reduce(ColiCudaTensor *const *gates,
                           ColiCudaTensor *const *ups,
                           ColiCudaTensor *const *downs,
                           const int *rows, int count,
                           const int *row_ptr, const int *row_idx,
                           const float *rw, int s_n,
                           float *out, const float *x);

/* Decode-only MLA weight-absorption core for one token. kv_b is [H*(Q+V),K]. */
COLI_CUDA_DLLEXPORT int coli_cuda_attention_absorb(ColiCudaTensor *kv_b,float *ctx,const float *q,
                               const float *latent,const float *rope,int H,int Q,
                               int R,int V,int K,int T,float attention_scale);

/* Causal MLA absorption for S contiguous rows from one sequence.  The KV
 * arrays contain T rows ending at the final query; query s attends T-S+s+1
 * rows.  One transfer and one launch replace S host round-trips. */
COLI_CUDA_DLLEXPORT int coli_cuda_attention_absorb_batch(ColiCudaTensor *kv_b,float *ctx,const float *q,
                                     const float *latent,const float *rope,int S,
                                     int H,int Q,int R,int V,int K,int T,
                                     float attention_scale);

/* Same attention batch followed immediately by resident o_proj on the same
 * device.  Only the final [S,D] tensor crosses back to the host. */
COLI_CUDA_DLLEXPORT int coli_cuda_attention_project_batch(ColiCudaTensor *kv_b,ColiCudaTensor *o_proj,
                                      float *out,const float *q,const float *latent,
                                      const float *rope,int S,int H,int Q,int R,
                                      int V,int K,int T,float attention_scale);

COLI_CUDA_DLLEXPORT void coli_cuda_tensor_free(ColiCudaTensor *tensor);
COLI_CUDA_DLLEXPORT size_t coli_cuda_tensor_bytes(const ColiCudaTensor *tensor);
COLI_CUDA_DLLEXPORT int coli_cuda_tensor_device(const ColiCudaTensor *tensor);

/* Replace a resident tensor's contents without reallocating its device slot. */
COLI_CUDA_DLLEXPORT int coli_cuda_tensor_update(ColiCudaTensor *tensor,
                            const void *weights, const float *scales);

/* ---- resident-pipeline primitives (Inc.0): device-pointer entry points ---- */
COLI_CUDA_DLLEXPORT float *coli_cuda_pipe_scratch(int device,int slot,size_t bytes);
COLI_CUDA_DLLEXPORT void *coli_cuda_pipe_alloc(int device,size_t bytes);
COLI_CUDA_DLLEXPORT void coli_cuda_pipe_free(int device,void *p);
COLI_CUDA_DLLEXPORT int coli_cuda_pipe_upload(int device,void *dst,const void *src,size_t bytes);
COLI_CUDA_DLLEXPORT int coli_cuda_pipe_download(int device,const void *src,void *dst,size_t bytes);
/* Async staging twins: queued on the device stream, no sync — capturable
 * into a graph; the caller drains the stream before touching the host side. */
COLI_CUDA_DLLEXPORT int coli_cuda_pipe_upload_async(int device,void *dst,const void *src,size_t bytes);
COLI_CUDA_DLLEXPORT int coli_cuda_pipe_download_async(int device,const void *src,void *dst,size_t bytes);
COLI_CUDA_DLLEXPORT int coli_cuda_pipe_rmsnorm(int device,float *y_dev,const float *x_dev,
                           const float *w_dev,int S,int D,float eps);
COLI_CUDA_DLLEXPORT int coli_cuda_pipe_rope(int device,float *v_dev,const int *pos_dev,int rows,
                        int stride,int offset,int R,int heads,float theta);
COLI_CUDA_DLLEXPORT int coli_cuda_pipe_silu_mul(int device,float *gate_dev,const float *up_dev,size_t n);
COLI_CUDA_DLLEXPORT int coli_cuda_pipe_add(int device,float *x_dev,const float *t_dev,size_t n);
COLI_CUDA_DLLEXPORT int coli_cuda_pipe_rows_add(int device,float *x_dev,const float *partial_dev,
                            const int *rows_dev,int nrows,int D);
COLI_CUDA_DLLEXPORT int coli_cuda_pipe_gemm(ColiCudaTensor *t,float *y_dev,const float *x_dev,int S);
/* Device-resident single-row GEMV (per-row int4): no transfers, no sync. */
COLI_CUDA_DLLEXPORT int coli_cuda_pipe_w4_gemv(ColiCudaTensor *w,float *y_dev,const float *x_dev);
COLI_CUDA_DLLEXPORT int coli_cuda_pipe_rmsnorm_s(int device,float *y_dev,const float *x_dev,
                             const float *w_dev,int S,int D,float eps,
                             int xstride,int ystride);
COLI_CUDA_DLLEXPORT int coli_cuda_pipe_rope_base(int device,float *v_dev,int pos_base,int rows,
                             int stride,int offset,int R,int heads,float theta);
COLI_CUDA_DLLEXPORT int coli_cuda_pipe_copy2d(int device,float *dst,int dpitch,const float *src,
                          int spitch,int width,int height);
COLI_CUDA_DLLEXPORT int coli_cuda_attention_project_batch_dev(ColiCudaTensor *kv_b,ColiCudaTensor *o_proj,
        float *out,const float *q_dev,const float *latent_dev,const float *rope_dev,
        int S,int H,int Q,int R,int V,int K,int T,float scale);
COLI_CUDA_DLLEXPORT int coli_cuda_attention_absorb_batch_dev(ColiCudaTensor *kv_b_shard,float *ctx_dev,
        const float *q_dev,const float *latent_dev,const float *rope_dev,
        int S,int H,int Q,int R,int V,int K,int T,float scale);
COLI_CUDA_DLLEXPORT int coli_cuda_attention_absorb_kvdev(ColiCudaTensor *kv_b,float *ctx,const float *q,
        const float *latent_dev,const float *rope_dev,int H,int Q,int R,int V,int K,int T,
        float scale);
COLI_CUDA_DLLEXPORT int coli_cuda_pipe_peer_copy(int dst_dev,float *dst,int src_dev,
                             const float *src,size_t bytes);
COLI_CUDA_DLLEXPORT int coli_cuda_attention_project_batch_dev_out(ColiCudaTensor *kv_b,ColiCudaTensor *o_proj,
        float *out_dev,const float *q_dev,const float *latent_dev,const float *rope_dev,
        int S,int H,int Q,int R,int V,int K,int T,float scale);
COLI_CUDA_DLLEXPORT int coli_cuda_pipe_sync(int device);

/* CUDA Graphs: capture a device's managed stream between begin/end, then replay
 * the instantiated graph many times to skip per-op launch cost. Ops captured
 * must run on ctx->stream (the pipe_* primitives). */
COLI_CUDA_DLLEXPORT int coli_cuda_graph_begin(int device);
COLI_CUDA_DLLEXPORT int coli_cuda_graph_end(int device, ColiCudaGraph **out);
COLI_CUDA_DLLEXPORT int coli_cuda_graph_launch(ColiCudaGraph *g);
COLI_CUDA_DLLEXPORT void coli_cuda_graph_free(ColiCudaGraph *g);

/* Expert-group graph cache (COLI_CUDA_GRAPH=1): coli_cuda_expert_group captures
 * its launch sequence per shape and replays it. `uncacheable` counts calls that
 * fell through to the eager path with the knob on (the W4A16 arm, profiling, or
 * synchronous staging) — replays at zero with uncacheable high means the knob
 * is enabled and buying nothing. */
COLI_CUDA_DLLEXPORT void coli_cuda_graph_cache_stats(uint64_t *captures, uint64_t *replays,
                                       uint64_t *invalidations, uint64_t *uncacheable);

#ifdef __cplusplus
}
#endif

#endif

