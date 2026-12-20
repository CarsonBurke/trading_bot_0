// Pure-CUDA launcher declarations. No libtorch types cross this boundary: the .cu
// translation unit is compiled by nvcc and knows nothing but pointers, extents and a
// stream, so nvcc never has to parse a libtorch header and the ABI of this file is the
// only thing the C++ bridge and the kernels have to agree on.
//
// Every launcher is CUDA-graph-capturable: it allocates nothing, synchronizes nothing,
// reads no device memory from the host, and takes all of its extents as arguments so the
// grid is fixed at capture time.
#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// `y[i] = relu(x[i])^2` over `count` bf16 elements. Both buffers are dense.
// Returns a cudaError_t as int (0 == cudaSuccess) from the launch only.
int fk_relu_square_forward(const void *input, void *output, int64_t count,
                           void *stream);

// `dx[i] = x[i] > 0 ? 2 * grad[i] * x[i] : 0` over `count` bf16 elements.
int fk_relu_square_backward(const void *input, const void *grad, void *dx,
                            int64_t count, void *stream);

// Packed-`q‖k` rotary. `rows` is batch*length; each row holds `blocks = 2*heads`
// contiguous head blocks of `2*half` elements, the first `half` being the low half of
// the rotary pair and the second the high half. `cosine`/`sine` are `[length, half]`
// bf16 and are indexed by `row % length`.
//
//   out_low  = x_low * cos - x_high * sin
//   out_high = x_high * cos + x_low * sin
//
// with each product rounded to bf16 before the sum, which is what the ATen composition
// this replaces does.
int fk_rope_forward(const void *input, const void *cosine, const void *sine,
                    void *output, int64_t rows, int64_t length, int64_t blocks,
                    int64_t half, int64_t input_row_stride,
                    int64_t output_row_stride, void *stream);

// The transpose of the same rotation:
//   dx_low  = g_low * cos + g_high * sin
//   dx_high = g_high * cos - g_low * sin
int fk_rope_backward(const void *grad, const void *cosine, const void *sine,
                     void *dx, int64_t rows, int64_t length, int64_t blocks,
                     int64_t half, int64_t grad_row_stride,
                     int64_t dx_row_stride, void *stream);

// Fused per-head QK-normalization + the same packed rotary. `width` is `head_dim` as a
// float (ATen's `fH`), `eps` the RMSNorm epsilon, and `rounding` the fp32 contraction
// selector documented at the definition. Each head block of `2*half` elements is one
// gainless, biasless RMS normalization group AND one rotary block, which is why the two
// ops fuse without changing either one's addressing:
//
//   y        = bf16(rstd * x),  rstd = rsqrt(Σ x² / width + eps)
//   out_low  = y_low * cos - y_high * sin
//   out_high = y_high * cos + y_low * sin
//
// The normalized `y` is never written anywhere. `head_dim` must be a multiple of four and
// at most 128: outside that range ATen's own forward switches to a Welford kernel with a
// different summation order and bit-identity is no longer defined.
int fk_qk_norm_rope_forward(const void *input, const void *cosine, const void *sine,
                            void *output, int64_t rows, int64_t length, int64_t blocks,
                            int64_t half, int64_t input_row_stride,
                            int64_t output_row_stride, float width, float eps,
                            int rounding, void *stream);

// The composition's backward in one pass: the transposed rotation recovers the gradient of
// the normalized block, the per-head RMS is RECOMPUTED from `input` (a reduction over
// `head_dim` elements already in flight, so no `rstd` tensor is retained by the forward),
// and the RMSNorm gradient follows:
//
//   gy    = g_low * cos + g_high * sin  (low),  g_high * cos - g_low * sin  (high)
//   stats = Σ (gy * x) * rstd
//   dx    = (width * gy - x * rstd * stats) * (rstd / width)
int fk_qk_norm_rope_backward(const void *grad, const void *input, const void *cosine,
                             const void *sine, void *dx, int64_t rows, int64_t length,
                             int64_t blocks, int64_t half, int64_t grad_row_stride,
                             int64_t input_row_stride, int64_t dx_row_stride, float width,
                             float eps, int rounding, void *stream);

// A 128-bit vectorized bf16 copy: `out[i] = in[i]`. Not used by the model. It exists to
// measure this device's streaming roof with the SAME launch geometry and access width as
// the kernels above, so a percentage against it is an efficiency statement rather than a
// comparison with a differently-shaped kernel.
int fk_stream_copy(const void *input, void *output, int64_t count, void *stream);

// The candle-geometry + Gaussian-NLL element chain in one pass.
//
// `head` is `[tokens, 8, horizon]` bf16 (four candle coordinates then four log scales),
// `targets` `[tokens, 4, horizon]` fp32, `weighted_mask` `[tokens, horizon]` fp32,
// `sigma`/`range` `[tokens]` fp32 already clamped, and `horizon_scale`/`inverse_horizon`
// `[horizon]` fp32. `log_scale_gain` is a one-element fp32 buffer read on the device, never
// on the host, so the launch stays graph-capturable.
//
// The channel count is FOUR and is not a parameter: the geometry is a candle - one close,
// one range and two positions inside it - and there is no meaning to a fifth coordinate.
//
// Outputs, in the layout the reductions consume: `close` is `[tokens, horizon]` fp32 (the
// σ-scaled mean coordinate, which the amplitude prior reduces), and `workspace` is
// `[12, tokens*horizon]` fp32 - rows 0-3 the squared errors, 4-7 the precision weights,
// 8-11 the capped log scales. Each row is contiguous, so the twelve `dot`s that follow are
// ATen's own and their summation trees are untouched.
// Decoupled mode appends row 12, `weighted_mask * inverse_horizon`, shared by the four
// mean-only quadratic dots; rows 0-11 and all geometry arithmetic are unchanged.
//
// `rounding` selects the fp32 forms ATen's own build emitted; see the definition of
// `FK_LOSS_GEOMETRY_ROUNDING` for the fields and for why they are measured, not chosen.
// `targets` is `[tokens, 4, horizon]` fp32 addressed by the three strides below rather
// than assumed dense: the real path builds it with `unfold`, and TensorIterator allocates
// the arithmetic under it in the inputs' own permuted layout, which is channel-innermost.
int fk_loss_geometry_forward(const void *head, const void *targets,
                             const void *weighted_mask, const void *sigma,
                             const void *range, const void *horizon_scale,
                             const void *inverse_horizon, const void *log_scale_gain,
                             void *close, void *workspace, int64_t tokens, int64_t horizon,
                             int64_t target_token_stride, int64_t target_channel_stride,
                             int64_t target_bar_stride, float cap, float ln2,
                             float inverse_ln2, int rounding, int decoupled, void *stream);

// The same chain's transpose in one pass. `grad_terms` is `[8]` fp32 - per channel the
// gradient of `dot(square, weight)·½` then of `dot(log_scale, weighted_mask)·cap`.
// In decoupled mode `grad_terms` is `[12]`: per channel the fixed-precision mean
// quadratic, detached-residual scale quadratic, then the log-scale term. Mean gradients
// never use learned precision; scale gradients retain the original NLL derivative.
// `grad_close` is either `[tokens, horizon]` fp32 or null when nothing consumes the mean
// coordinate. Nothing the forward computed is retained: every intermediate is recomputed
// from `head` and the targets, which is one read of data already resident against twelve
// full-size fp32 tensors the composition kept alive.
//
// `grad_head` is the dense `[tokens, 8, horizon]` bf16 gradient, written once. The
// composition needed a `cat` over eight slices to produce it.
int fk_loss_geometry_backward(const void *head, const void *targets,
                              const void *weighted_mask, const void *sigma,
                              const void *range, const void *horizon_scale,
                              const void *inverse_horizon, const void *log_scale_gain,
                              const void *grad_terms, const void *grad_close,
                              void *grad_head, int64_t tokens, int64_t horizon,
                              int64_t target_token_stride, int64_t target_channel_stride,
                              int64_t target_bar_stride, float cap, float ln2,
                              float inverse_ln2, int rounding, int decoupled, void *stream);

// =========================================================================
// Fused Costate Bellman Target & MLP TD Training Kernels (CUDA + ROCm)
// =========================================================================

// Computes exact impact-aware Bellman targets `(y_psi, y_hold)` for `batch` stock-days
// across `grid` weight points (`grid <= 256`), keeping each row's `psi1`/`hold1` in
// shared memory and running the 24-step bisection for `impact_exact_marginal` in registers.
// When `normalize_psi != 0`, outputs `y_psi / (sigma * psi_unit)` directly.
int fk_costate_bellman_target(const float *psi1, const float *hold1,
                              const float *drift, const uint8_t *next_ok,
                              const float *c1, const float *c32,
                              const float *reward, const float *kappa,
                              const float *borrow, const float *sigma,
                              float *y_psi_out, float *y_hold_out,
                              int64_t batch, int grid, float w_max,
                              float psi_unit, float w_cap, int normalize_psi,
                              void *stream);

// Gathers a minibatch of `(x_norm, y_psi_norm, y_hold)` using `idx_all[*d_step_local * batch ..]`,
// and resets `*loss_out = 0.0f` for the upcoming step.
int fk_gather_costate_batch(const float *x_norm, const float *y_psi_norm,
                            const float *y_hold, const int64_t *idx_all,
                            const int32_t *d_step_local,
                            float *x_b, float *y_psi_b, float *y_hold_b,
                            float *loss_out,
                            int64_t batch, int64_t n_feat, int64_t grid,
                            void *stream);

// Exact GELU (`gelu("none")`) forward & backward over `count` fp32 elements.
int fk_gelu_fwd_fp32(const float *x, float *y, int64_t count, void *stream);
int fk_gelu_bwd_fp32(const float *x, const float *dy, float *dx, int64_t count, void *stream);

// Fused CostateNet head (`softplus`, `cumsum`, `rel`, `hold`) + MSE loss + exact analytical
// backward `d_out [batch, 2 * grid]` in one kernel launch (shared-memory prefix sums).
int fk_costate_head_loss_bwd(const float *out, const float *y_psi_norm,
                             const float *y_hold, float *d_out,
                             float *loss_out, int64_t batch, int grid,
                             void *stream);

// Column sum `out[c] = sum_{b=0..batch-1} mat[b * cols + c]` for bias gradients.
int fk_bias_colsum_fp32(const float *mat, float *out, int64_t batch, int64_t cols,
                        void *stream);

// Single-launch multi-tensor decoupled AdamW update for CostateNet's 6 parameter tensors
// (W0, b0, W1, b1, W2, b2). Reads 1-based step from `*d_adam_step`.
int fk_adamw_multi6_fp32(float *p0, const float *g0, float *m0, float *v0, int64_t n0,
                         float *p1, const float *g1, float *m1, float *v1, int64_t n1,
                         float *p2, const float *g2, float *m2, float *v2, int64_t n2,
                         float *p3, const float *g3, float *m3, float *v3, int64_t n3,
                         float *p4, const float *g4, float *m4, float *v4, int64_t n4,
                         float *p5, const float *g5, float *m5, float *v5, int64_t n5,
                         const int32_t *d_adam_step,
                         float lr, float beta1, float beta2, float eps, float wd,
                         void *stream);

// Increments both device step counters by 1 (1-thread kernel, race-free inside CUDA Graph).
int fk_inc_counters(int32_t *d_step_local, int32_t *d_adam_step, void *stream);

// Gathers `n_rows` feature rows (`dst[r, c] = src[idx[r], c]`) and optionally resets `*loss_out = 0`.
int fk_gather_rows_fp32(const float *src, const int64_t *idx, float *dst,
                        float *loss_out, int64_t n_rows, int64_t n_cols,
                        void *stream);

// Fused target-network monotonic head + shadow-flow subtraction + exact impact-aware Bellman
// target for a round's `n_rows = steps_per_round * batch` sampled indices.
int fk_costate_head_bellman_round(
    const float *tgt_out, const int64_t *idx_flat,
    const float *sigma_next, const float *shadow_long, const float *shadow_short,
    const float *drift, const uint8_t *next_ok, const float *c1, const float *c32,
    const float *reward, const float *kappa, const float *borrow,
    const float *sigma_cur, const float *w_cap_arr,
    float *y_psi_out, float *y_hold_out,
    int64_t n_rows, int grid, float w_max, float psi_unit, void *stream);

// Residual continuation head (`out [batch, grid]` -> monotone C_tilde, no D head) + MSE loss + bwd.
int fk_res_costate_head_loss_bwd(const float *out, const float *y_cont_norm,
                                 float *d_out, float *loss_out,
                                 int64_t batch, int grid, void *stream);

// Residual continuation Bellman target: reconstructs tomorrow's exact analytical
// `psi_nxt(u) = r_nxt - kap_nxt * u + bor_nxt * 1[u<0] + scale_nxt * C_tilde_nxt(u)`
// and computes `y_cont_norm = g * V'_nxt(g * w) / scale_cur`.
int fk_res_costate_head_bellman_round(
    const float *tgt_out, const int64_t *idx_flat,
    const float *r_nxt, const float *kap_nxt, const float *bor_nxt,
    const float *scale_nxt, const float *drift, const uint8_t *next_ok,
    const float *c1_nxt, const float *c32_nxt, const float *scale_cur,
    const float *w_cap_arr, float *y_cont_out,
    int64_t n_rows, int grid, float w_max, void *stream);

// Exact Optimal-Stopping Costate Policy Iteration (OS-CPI) backward path-integration kernel.
// Given frozen target policy smooth costate `bar_psi_cont [T, N, G]` (where full costate is
// `bar_psi_cont(u) + bor * 1[u<0]`), computes exact realized optimal-stopping targets across
// ALL `(t, j, k)` in parallel (1 block per stock `j`, `G` threads per block, O(T) shared-mem scan):
//   y_ret_out[t,j,k]   = sum_{s=t}^{tau-1} beta^{s-t} G_{t->s} ret_res[s,j]
//   y_kcont_out[t,j,k] = beta * g_t * (if hold: imm_cost_{t+1}(g_t w) + y_kcont_{t+1}(g_t w)
//                                      else: exact impact_exact_marginal at tau = t+1)
//   d_hold_out[t,j,k]  = 1 + (if hold: beta * d_hold_{t+1}(g_t w) else 0)
int fk_os_costate_targets(
    const float *bar_psi_cont, const float *ret_res, const float *kap,
    const float *bor, const float *drift, const float *c1, const float *c32,
    const uint8_t *elig, float *y_ret_out, float *y_kcont_out, float *d_hold_out,
    int64_t t_days, int64_t n_stocks, int grid, float w_max, float w_cap,
    float beta, void *stream);

#ifdef __cplusplus
}
#endif
