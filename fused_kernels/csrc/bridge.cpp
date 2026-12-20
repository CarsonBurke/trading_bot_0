// libtorch side of the fused kernels: shape and dtype contract, output allocation,
// current-stream discovery, and the autograd registration.
//
// AUTOGRAD MECHANISM. Each fusion is a `torch::autograd::Function` subclass whose
// `apply` is what the C ABI calls. That is the mechanism libtorch itself uses for ops
// written outside the dispatcher, and it is the only one that works here: the alternative
// (a dispatcher op plus a `derivatives.yaml` entry) needs codegen we do not run, and the
// third option people reach for - composing the forward out of differentiable ATen calls -
// is precisely the cost being removed. `Function::apply` builds a real autograd node, so
// the tensor handed back to Rust carries a `grad_fn` and `Tensor::backward` /
// `Tensor::run_backward` from Rust drive these kernels with no further plumbing.
//
// Soundness: `apply` runs `forward` with grad mode off and records the node itself, so the
// output's version counter, `requires_grad` and graph edges are libtorch's, not ours. The
// backward is first-order only; it is written with raw kernels, so it creates no graph, and
// a second-order call would silently see a zero. That is checked for and rejected rather
// than tolerated - the backbone never takes a second derivative.

#include "kernels.h"

#include <torch/autograd.h>
#include <torch/torch.h>

#ifdef USE_ROCM
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
using cudaError_t = hipError_t;
using cudaEvent_t = hipEvent_t;
#define cudaSuccess hipSuccess
#define cudaGetErrorString hipGetErrorString
#define cudaEventCreate hipEventCreate
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventDestroy hipEventDestroy
namespace at { namespace cuda { using c10::cuda::getCurrentCUDAStream; } }
#else
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

#include <exception>
#include <memory>
#include <unordered_map>
#include <string>
#include <vector>

namespace {

thread_local std::string last_error;

// The `[tokens, ffn]` and `[tokens, 2*d_model]` activations are far too big for anything
// but bf16, and a silent fp32 path would be a performance bug that still passes a
// numerical test, so the dtype is a contract rather than a dispatch.
void check_bf16_cuda(const torch::Tensor &tensor, const char *name) {
    TORCH_CHECK(tensor.defined(), name, " is undefined");
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor, found ",
                tensor.device());
    TORCH_CHECK(tensor.scalar_type() == torch::kBFloat16, name,
                " must be bfloat16, found ", tensor.scalar_type());
}

void check_launch(int status, const char *name) {
    TORCH_CHECK(status == 0, name, " launch failed: ",
                cudaGetErrorString(static_cast<cudaError_t>(status)));
}

void *current_stream(const torch::Tensor &tensor) {
    return static_cast<void *>(
        at::cuda::getCurrentCUDAStream(tensor.device().index()).stream());
}

void reject_double_backward(const torch::autograd::variable_list &grads,
                            const char *name) {
    for (const auto &grad : grads) {
        TORCH_CHECK(!grad.defined() || !grad.requires_grad(), name,
                    " has no second derivative: its backward is a raw kernel and would "
                    "report a zero double-gradient instead of failing");
    }
}

// The backward launch, shared by the autograd node and by the raw entry point the
// microbenchmark times. Timing the kernel through autograd would charge it the objective's
// own reduction and cast, which at the FFN shape is several milliseconds of traffic that
// has nothing to do with this kernel.
torch::Tensor relu_square_backward(const torch::Tensor &input, const torch::Tensor &grad_output) {
    const torch::Tensor grad = grad_output.contiguous();
    check_bf16_cuda(input, "relu_square backward input");
    check_bf16_cuda(grad, "relu_square gradient");
    TORCH_CHECK(input.is_contiguous(), "relu_square backward input must be contiguous");
    TORCH_CHECK(grad.numel() == input.numel(), "relu_square gradient has ", grad.numel(),
                " elements but the input had ", input.numel());
    torch::Tensor dx = at::empty_like(input, at::MemoryFormat::Contiguous);
    check_launch(fk_relu_square_backward(input.const_data_ptr(), grad.const_data_ptr(),
                                         dx.mutable_data_ptr(), input.numel(),
                                         current_stream(input)),
                 "relu_square backward");
    return dx;
}

struct ReluSquare : public torch::autograd::Function<ReluSquare> {
    static torch::Tensor forward(torch::autograd::AutogradContext *ctx,
                                 torch::Tensor input) {
        check_bf16_cuda(input, "relu_square input");
        TORCH_CHECK(input.is_contiguous(), "relu_square input must be contiguous");
        torch::Tensor output = at::empty_like(input, at::MemoryFormat::Contiguous);
        // The INPUT is saved, not `relu(input)`. Both are one [tokens, ffn] bf16 tensor,
        // which is what the ATen composition retains too (`square` saves `relu`'s
        // output), so memory is unchanged - but saving `relu(input)` would force the
        // forward to write a second full-width tensor, +393 MiB of traffic per layer at
        // batch 256, for nothing: `threshold_backward`'s mask `NOT (relu(x) <= 0)` and the
        // factor `relu(x)` are both recoverable from `x` exactly, because that mask equals
        // `NOT (x <= 0)` and `relu(x) == x` wherever it holds.
        ctx->save_for_backward({input});
        check_launch(fk_relu_square_forward(input.const_data_ptr(),
                                           output.mutable_data_ptr(), input.numel(),
                                           current_stream(input)),
                     "relu_square forward");
        return output;
    }

    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list grad_outputs) {
        reject_double_backward(grad_outputs, "relu_square");
        return {relu_square_backward(ctx->get_saved_variables()[0], grad_outputs[0])};
    }
};

// Row addressing shared by the rotary forward and backward: `[batch, length, columns]`
// with the last dimension contiguous and a uniform row stride, which is what a
// `split_with_sizes` view of the packed QKV projection is.
struct RowLayout {
    int64_t rows;
    int64_t length;
    int64_t stride;
};

RowLayout row_layout(const torch::Tensor &tensor, const char *name) {
    TORCH_CHECK(tensor.dim() >= 3, name, " must be [batch, length, ...], found ",
                tensor.dim(), " dimensions");
    const int64_t batch = tensor.size(0);
    const int64_t length = tensor.size(1);
    // Trailing dimensions must be dense so a row is one contiguous run, and the batch
    // stride must be exactly `length` rows so `batch*length` is a single flat row index.
    int64_t dense = 1;
    for (int64_t dimension = tensor.dim() - 1; dimension >= 2; --dimension) {
        TORCH_CHECK(tensor.stride(dimension) == dense, name,
                    " needs dense trailing dimensions; dimension ", dimension,
                    " has stride ", tensor.stride(dimension), " not ", dense);
        dense *= tensor.size(dimension);
    }
    const int64_t stride = tensor.stride(1);
    TORCH_CHECK(stride >= dense, name, " row stride ", stride,
                " is smaller than its ", dense, " columns");
    TORCH_CHECK(batch == 1 || tensor.stride(0) == length * stride, name,
                " batch stride ", tensor.stride(0), " is not ", length, " rows of ",
                stride);
    return {batch * length, length, stride};
}

// The rotary backward launch, shared by the autograd node and by the raw entry point the
// microbenchmark times. `grad_output` is `[batch, length, 2, heads, head_dim]`; the result is
// the dense `[batch, length, 2*heads*head_dim]` gradient of the packed block.
torch::Tensor rope_backward(const torch::Tensor &grad_output, const torch::Tensor &cosine,
                            const torch::Tensor &sine, int64_t heads) {
    const torch::Tensor grad = grad_output.contiguous();
    check_bf16_cuda(grad, "rope gradient");
    check_bf16_cuda(cosine, "rope cosine");
    check_bf16_cuda(sine, "rope sine");
    TORCH_CHECK(heads > 0, "rope needs a positive head count, found ", heads);
    const RowLayout layout = row_layout(grad, "rope gradient");
    const int64_t blocks = 2 * heads;
    const int64_t half = cosine.size(1);
    const int64_t columns = blocks * 2 * half;
    TORCH_CHECK(grad.numel() == layout.rows * columns, "rope gradient has ", grad.numel(),
                " elements but ", heads, " heads of ", 2 * half, " imply ",
                layout.rows * columns);
    torch::Tensor dx = at::empty({grad.size(0), layout.length, columns}, grad.options());
    check_launch(fk_rope_backward(grad.const_data_ptr(), cosine.const_data_ptr(),
                                  sine.const_data_ptr(), dx.mutable_data_ptr(), layout.rows,
                                  layout.length, blocks, half, layout.stride, columns,
                                  current_stream(grad)),
                 "rope backward");
    return dx;
}

struct Rope : public torch::autograd::Function<Rope> {
    static torch::Tensor forward(torch::autograd::AutogradContext *ctx,
                                 torch::Tensor input, torch::Tensor cosine,
                                 torch::Tensor sine, int64_t heads) {
        check_bf16_cuda(input, "rope input");
        check_bf16_cuda(cosine, "rope cosine");
        check_bf16_cuda(sine, "rope sine");
        TORCH_CHECK(input.dim() == 3, "rope input must be [batch, length, 2*d_model]");
        TORCH_CHECK(heads > 0, "rope needs a positive head count, found ", heads);
        const RowLayout layout = row_layout(input, "rope input");
        const int64_t columns = input.size(2);
        const int64_t blocks = 2 * heads;
        TORCH_CHECK(columns % (blocks * 2) == 0, "rope input has ", columns,
                    " columns, not a multiple of ", blocks * 2);
        const int64_t head_dim = columns / blocks;
        const int64_t half = head_dim / 2;
        TORCH_CHECK(head_dim % 2 == 0, "rope needs an even head dimension, found ",
                    head_dim);
        TORCH_CHECK(cosine.dim() == 2 && cosine.size(0) == layout.length &&
                        cosine.size(1) == half,
                    "rope cosine must be [", layout.length, ", ", half, "], found ",
                    cosine.sizes());
        TORCH_CHECK(sine.sizes() == cosine.sizes(),
                    "rope sine and cosine must have the same shape");
        TORCH_CHECK(cosine.is_contiguous() && sine.is_contiguous(),
                    "rope cosine and sine must be contiguous");
        TORCH_CHECK(!cosine.requires_grad() && !sine.requires_grad(),
                    "rope treats the rotation as a constant; cosine and sine must not "
                    "require gradients");

        torch::Tensor output =
            at::empty({input.size(0), layout.length, 2, heads, head_dim},
                      input.options());
        // Nothing about the INPUT is saved: the rotation is orthogonal, so its transpose
        // needs only the rotation itself. `cosine`/`sine` are the model's resident
        // [length, head_dim/2] constants - 24 KiB each at the real geometry - so the
        // backward of this op retains no activation at all.
        ctx->save_for_backward({cosine, sine});
        ctx->saved_data["heads"] = heads;
        ctx->saved_data["columns"] = columns;
        check_launch(fk_rope_forward(input.const_data_ptr(), cosine.const_data_ptr(),
                                     sine.const_data_ptr(), output.mutable_data_ptr(),
                                     layout.rows, layout.length, blocks, half,
                                     layout.stride, columns, current_stream(input)),
                     "rope forward");
        return output;
    }

    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list grad_outputs) {
        reject_double_backward(grad_outputs, "rope");
        const torch::autograd::variable_list saved = ctx->get_saved_variables();
        return {rope_backward(grad_outputs[0], saved[0], saved[1],
                              ctx->saved_data["heads"].toInt()),
                torch::Tensor(), torch::Tensor(), torch::Tensor()};
    }
};

// The RMSNorm epsilon is BAKED IN rather than passed. `_fused_rms_norm` with `eps=None`
// resolves to `finfo(bf16).eps = 7.8e-3`, a 0.4% systematic shrink of every normalized
// activation, and the backbone deliberately passes 1e-6 (`world_model.rs`'s `BAR_NORM_EPS`,
// and the reference's own `train_gpt.py:1079`). A call site that could pass its own epsilon
// is a call site that can silently stop matching the composition it replaced, and this op
// exists for exactly one call site.
constexpr float kNormEps = 1e-6f;

// Geometry shared by the QK-norm rotary's forward and backward: one head block is
// simultaneously the normalization group and the rotary block.
struct HeadGeometry {
    int64_t blocks;
    int64_t head_dim;
    int64_t half;
    int64_t columns;
};

HeadGeometry head_geometry(int64_t columns, int64_t heads, int64_t rotary_half,
                           const char *name) {
    TORCH_CHECK(heads > 0, name, " needs a positive head count, found ", heads);
    const int64_t blocks = 2 * heads;
    TORCH_CHECK(columns % blocks == 0, name, " has ", columns,
                " columns, not a multiple of ", blocks);
    const int64_t head_dim = columns / blocks;
    TORCH_CHECK(head_dim == 2 * rotary_half, name, " has head dimension ", head_dim,
                " but the rotation carries ", rotary_half, " pairs");
    // ATen's own bf16 RMSNorm forward is `vectorized_layer_norm_kernel` only while
    // `head_dim % 4 == 0`; below that it switches to a Welford reduction with a different
    // summation order, and at more than 128 elements its partials stop fitting the first
    // warp of the tree this kernel reproduces. Both would break bit-identity silently, so
    // they are refused loudly.
    TORCH_CHECK(head_dim % 4 == 0 && head_dim <= 128, name, " needs a head dimension that "
                "is a multiple of four and at most 128 for the reduction order to match "
                "ATen's, found ", head_dim);
    return {blocks, head_dim, rotary_half, columns};
}

void check_rotation(const torch::Tensor &cosine, const torch::Tensor &sine, int64_t length,
                    const char *name) {
    check_bf16_cuda(cosine, "qk_norm_rope cosine");
    check_bf16_cuda(sine, "qk_norm_rope sine");
    TORCH_CHECK(cosine.dim() == 2 && cosine.size(0) == length, name,
                " cosine must be [", length, ", head_dim/2], found ", cosine.sizes());
    TORCH_CHECK(sine.sizes() == cosine.sizes(),
                "qk_norm_rope sine and cosine must have the same shape");
    TORCH_CHECK(cosine.is_contiguous() && sine.is_contiguous(),
                "qk_norm_rope cosine and sine must be contiguous");
    TORCH_CHECK(!cosine.requires_grad() && !sine.requires_grad(),
                "qk_norm_rope treats the rotation as a constant; cosine and sine must not "
                "require gradients");
}

// The fused backward launch, shared by the autograd node and by the raw entry point the
// microbenchmark times. `grad_output` is `[batch, length, 2, heads, head_dim]` and `input`
// is the RAW packed block the forward received, possibly a strided view; the result is the
// dense `[batch, length, 2*heads*head_dim]` gradient of that block.
torch::Tensor qk_norm_rope_backward(const torch::Tensor &grad_output,
                                    const torch::Tensor &input,
                                    const torch::Tensor &cosine, const torch::Tensor &sine,
                                    int64_t heads, int rounding) {
    const torch::Tensor grad = grad_output.contiguous();
    check_bf16_cuda(grad, "qk_norm_rope gradient");
    check_bf16_cuda(input, "qk_norm_rope backward input");
    const RowLayout layout = row_layout(input, "qk_norm_rope backward input");
    check_rotation(cosine, sine, layout.length, "qk_norm_rope");
    const HeadGeometry geometry =
        head_geometry(input.size(2), heads, cosine.size(1), "qk_norm_rope gradient");
    TORCH_CHECK(grad.numel() == layout.rows * geometry.columns, "qk_norm_rope gradient has ",
                grad.numel(), " elements but the input block had ",
                layout.rows * geometry.columns);
    torch::Tensor dx =
        at::empty({input.size(0), layout.length, geometry.columns}, input.options());
    check_launch(fk_qk_norm_rope_backward(
                     grad.const_data_ptr(), input.const_data_ptr(),
                     cosine.const_data_ptr(), sine.const_data_ptr(), dx.mutable_data_ptr(),
                     layout.rows, layout.length, geometry.blocks, geometry.half,
                     geometry.columns, layout.stride, geometry.columns,
                     static_cast<float>(geometry.head_dim), kNormEps, rounding,
                     current_stream(input)),
                 "qk_norm_rope backward");
    return dx;
}

struct QkNormRope : public torch::autograd::Function<QkNormRope> {
    static torch::Tensor forward(torch::autograd::AutogradContext *ctx,
                                 torch::Tensor input, torch::Tensor cosine,
                                 torch::Tensor sine, int64_t heads, int64_t rounding) {
        check_bf16_cuda(input, "qk_norm_rope input");
        TORCH_CHECK(input.dim() == 3,
                    "qk_norm_rope input must be [batch, length, 2*d_model]");
        const RowLayout layout = row_layout(input, "qk_norm_rope input");
        check_rotation(cosine, sine, layout.length, "qk_norm_rope");
        const HeadGeometry geometry =
            head_geometry(input.size(2), heads, cosine.size(1), "qk_norm_rope input");

        torch::Tensor output =
            at::empty({input.size(0), layout.length, 2, heads, geometry.head_dim},
                      input.options());
        // The RAW block is saved and `rstd` is NOT. The composition retains an fp32
        // `[tokens, 2*heads]` statistic per layer and, in the forward, a contiguous copy of
        // this very block plus the normalized block itself; here the backward re-derives
        // the statistic from `input`, which it has to stream anyway for the `x*rstd*stats`
        // term, so the recompute is a reduction over `head_dim` values already in registers.
        ctx->save_for_backward({input, cosine, sine});
        ctx->saved_data["heads"] = heads;
        ctx->saved_data["rounding"] = rounding;
        check_launch(fk_qk_norm_rope_forward(
                         input.const_data_ptr(), cosine.const_data_ptr(),
                         sine.const_data_ptr(), output.mutable_data_ptr(), layout.rows,
                         layout.length, geometry.blocks, geometry.half, layout.stride,
                         geometry.columns, static_cast<float>(geometry.head_dim), kNormEps,
                         static_cast<int>(rounding), current_stream(input)),
                     "qk_norm_rope forward");
        return output;
    }

    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list grad_outputs) {
        reject_double_backward(grad_outputs, "qk_norm_rope");
        const torch::autograd::variable_list saved = ctx->get_saved_variables();
        return {qk_norm_rope_backward(grad_outputs[0], saved[0], saved[1], saved[2],
                                      ctx->saved_data["heads"].toInt(),
                                      static_cast<int>(
                                          ctx->saved_data["rounding"].toInt())),
                torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor()};
    }
};

// The four candle channels the geometry is defined on. Not a parameter anywhere: a candle
// has one close, one range and two positions inside it.
constexpr int64_t kLossChannels = 4;

// Dtype and device only, for an operand whose layout the kernel reads from strides.
void check_f32_cuda_strided(const torch::Tensor &tensor, const char *name) {
    TORCH_CHECK(tensor.defined(), name, " is undefined");
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor, found ", tensor.device());
    TORCH_CHECK(tensor.scalar_type() == torch::kFloat, name, " must be float32, found ",
                tensor.scalar_type());
}

// Dtype, device AND density, for the operands the kernels index with plain arithmetic.
void check_f32_cuda(const torch::Tensor &tensor, const char *name) {
    check_f32_cuda_strided(tensor, name);
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

// Everything the fused loss addresses by hand, checked once so the kernels can index with
// plain arithmetic. `tokens` folds rows and origins: the chain is per (origin, bar) and
// never crosses either boundary.
struct LossLayout {
    int64_t tokens;
    int64_t horizon;
    int64_t elements;
    // `targets` is the one operand the real path does NOT hand over dense. It is built with
    // `unfold`, and TensorIterator allocates the arithmetic below it in its inputs' own
    // permuted layout, so what arrives is channel-innermost: sizes
    // `[rows, origins, 4, horizon]`, strides `[origins·4·horizon, 4·horizon, 1, 4]`. The
    // ATen composition accepted that silently because every pointwise op it called is
    // strided; the kernel is told instead of copied, because a `.contiguous()` here would
    // read and write 295 MB per step to gain nothing.
    int64_t target_token_stride;
    int64_t target_channel_stride;
    int64_t target_bar_stride;
};

LossLayout loss_layout(const torch::Tensor &head, const torch::Tensor &targets,
                       const torch::Tensor &weighted_mask, const torch::Tensor &mask,
                       const torch::Tensor &sigma, const torch::Tensor &range,
                       const torch::Tensor &horizon_scale,
                       const torch::Tensor &inverse_horizon,
                       const torch::Tensor &log_scale_gain) {
    check_bf16_cuda(head, "loss_geometry head");
    TORCH_CHECK(head.dim() == 4, "loss_geometry head must be [rows, origins, ",
                2 * kLossChannels, ", horizon], found ", head.sizes());
    TORCH_CHECK(head.size(2) == 2 * kLossChannels, "loss_geometry head has ", head.size(2),
                " channels, not ", 2 * kLossChannels);
    TORCH_CHECK(head.is_contiguous(), "loss_geometry head must be contiguous");
    const int64_t horizon = head.size(3);
    const int64_t tokens = head.size(0) * head.size(1);
    const auto slice = [&](int64_t channels) {
        return std::vector<int64_t>{head.size(0), head.size(1), channels, horizon};
    };
    check_f32_cuda_strided(targets, "loss_geometry targets");
    TORCH_CHECK(targets.sizes() == at::IntArrayRef(slice(kLossChannels)),
                "loss_geometry targets are ", targets.sizes(), ", not ",
                at::IntArrayRef(slice(kLossChannels)));
    // Rows and origins are folded into one token axis, so the kernel needs the row stride
    // to be exactly `origins` token strides. Every layout the model produces satisfies
    // this; a genuinely row-strided target tensor would be a different op.
    TORCH_CHECK(targets.stride(0) == targets.size(1) * targets.stride(1),
                "loss_geometry targets must fold rows and origins into one token axis, "
                "found sizes ",
                targets.sizes(), " with strides ", targets.strides());
    const auto check_mask = [&](const torch::Tensor &tensor, const char *name) {
        check_f32_cuda(tensor, name);
        TORCH_CHECK(tensor.sizes() == at::IntArrayRef(slice(1)), name, " is ",
                    tensor.sizes(), ", not ", at::IntArrayRef(slice(1)));
    };
    check_mask(weighted_mask, "loss_geometry weighted mask");
    check_mask(mask, "loss_geometry mask");
    check_f32_cuda(sigma, "loss_geometry sigma");
    check_f32_cuda(range, "loss_geometry range");
    TORCH_CHECK(sigma.numel() == tokens && range.numel() == tokens,
                "loss_geometry sigma and range must hold ", tokens,
                " per-origin values, found ", sigma.numel(), " and ", range.numel());
    check_f32_cuda(horizon_scale, "loss_geometry horizon scale");
    check_f32_cuda(inverse_horizon, "loss_geometry inverse horizon");
    TORCH_CHECK(horizon_scale.numel() == horizon && inverse_horizon.numel() == horizon,
                "loss_geometry horizon buffers must hold ", horizon, " values, found ",
                horizon_scale.numel(), " and ", inverse_horizon.numel());
    check_f32_cuda(log_scale_gain, "loss_geometry log scale gain");
    TORCH_CHECK(log_scale_gain.numel() == 1, "loss_geometry log scale gain must hold one "
                                             "value so the launch never reads the host");
    return {tokens,
            horizon,
            tokens * horizon,
            targets.stride(1),
            targets.stride(2),
            targets.stride(3)};
}

// The candle geometry, the per-channel precision weight and the squared residuals in ONE
// pass, with the twelve reductions they feed left to ATen.
//
// WHY THE REDUCTIONS STAY. `dot` is cuBLAS's `Sdot`, whose summation tree is neither
// documented nor reproducible; a hand-written reduction over 18.4 M elements would be a
// different tree and the loss value would move. So the fusion is drawn exactly at the
// elementwise/reduction boundary: forty-eight full-size fp32 passes collapse into one, the
// twelve fp32 vectors the `dot`s consume are materialized, and the reduction bits are
// untouched. The forward saves NOTHING for backward beyond its own inputs - the backward
// recomputes the chain - so the twelve vectors are freed the moment forward returns, where
// the composition kept them plus the geometry's own five alive across the whole step.
struct LossGeometryOp : public torch::autograd::Function<LossGeometryOp> {
    static torch::autograd::variable_list
    forward(torch::autograd::AutogradContext *ctx, torch::Tensor head,
            torch::Tensor targets, torch::Tensor weighted_mask, torch::Tensor mask,
            torch::Tensor sigma, torch::Tensor range, torch::Tensor horizon_scale,
            torch::Tensor inverse_horizon, torch::Tensor log_scale_gain, double cap,
            double ln2, int64_t rounding, bool decoupled) {
        const LossLayout layout =
            loss_layout(head, targets, weighted_mask, mask, sigma, range, horizon_scale,
                        inverse_horizon, log_scale_gain);
        torch::Tensor close = at::empty(
            {head.size(0), head.size(1), 1, layout.horizon}, weighted_mask.options());
        const int64_t term_count = (decoupled ? 3 : 2) * kLossChannels;
        torch::Tensor workspace = at::empty(
            {3 * kLossChannels + (decoupled ? 1 : 0), layout.elements},
            weighted_mask.options());
        const float narrow_ln2 = static_cast<float>(ln2);
        check_launch(fk_loss_geometry_forward(
                         head.const_data_ptr(), targets.const_data_ptr(),
                         weighted_mask.const_data_ptr(), sigma.const_data_ptr(),
                         range.const_data_ptr(), horizon_scale.const_data_ptr(),
                         inverse_horizon.const_data_ptr(),
                         log_scale_gain.const_data_ptr(), close.mutable_data_ptr(),
                         workspace.mutable_data_ptr(), layout.tokens, layout.horizon,
                         layout.target_token_stride, layout.target_channel_stride,
                         layout.target_bar_stride,
                         static_cast<float>(cap), narrow_ln2, 1.0f / narrow_ln2,
                         static_cast<int>(rounding), decoupled, current_stream(head)),
                     "loss_geometry forward");
        std::vector<torch::Tensor> terms;
        std::vector<torch::Tensor> squares;
        std::vector<torch::Tensor> nll_terms;
        terms.reserve(term_count);
        if (decoupled) {
            nll_terms.reserve(2 * kLossChannels);
        }
        squares.reserve(kLossChannels);
        const torch::Tensor weighted_flat = weighted_mask.reshape({-1});
        const torch::Tensor mask_flat = mask.reshape({-1});
        for (int64_t channel = 0; channel < kLossChannels; ++channel) {
            const torch::Tensor square = workspace.select(0, channel);
            const torch::Tensor quadratic =
                square.dot(workspace.select(0, kLossChannels + channel)) * 0.5;
            const torch::Tensor logarithmic =
                workspace.select(0, 2 * kLossChannels + channel).dot(weighted_flat) * cap;
            if (decoupled) {
                terms.push_back(square.dot(workspace.select(0, 3 * kLossChannels)) * 0.5);
                nll_terms.push_back(quadratic);
                nll_terms.push_back(logarithmic);
            }
            terms.push_back(quadratic);
            terms.push_back(logarithmic);
            squares.push_back(square.dot(mask_flat));
        }
        // `head` and the targets are already resident and the rest is per-origin or
        // per-horizon, so this retains no full-size fp32 tensor at all.
        ctx->save_for_backward({head, targets, weighted_mask, sigma, range, horizon_scale,
                                inverse_horizon, log_scale_gain});
        ctx->saved_data["cap"] = cap;
        ctx->saved_data["ln2"] = ln2;
        ctx->saved_data["rounding"] = rounding;
        ctx->saved_data["decoupled"] = decoupled;
        // NOT materialized. Autograd's default hands an unused output a freshly ZEROED
        // tensor, and for the mean coordinate that is not a no-op: the kernel would add
        // `+0` to a gradient that is `-0` wherever the origin is invalid, and `-0 + +0` is
        // `+0`. That is a REAL disagreement with the composition, which has no such addend
        // at all when nothing consumes `close`, and it cost this fusion its bit-exactness
        // on 3244 of 4,608,000 mean-coordinate elements until it was found. Undefined is
        // the honest encoding of "no external consumer", and both the check below and the
        // kernel's `nullptr` path already speak it.
        ctx->set_materialize_grads(false);
        torch::Tensor stacked_squares = at::stack(squares);
        // The diagnostic MSE carries no gradient in the composition either - it is inside
        // a `no_grad` there - and saying so here is what stops autograd from demanding a
        // gradient path for it.
        if (decoupled) {
            torch::Tensor stacked_nll = at::stack(nll_terms);
            ctx->mark_non_differentiable({stacked_squares, stacked_nll});
            return {close, at::stack(terms), stacked_squares, stacked_nll};
        }
        ctx->mark_non_differentiable({stacked_squares});
        return {close, at::stack(terms), stacked_squares};
    }

    static torch::autograd::variable_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::variable_list grad_outputs) {
        reject_double_backward(grad_outputs, "loss_geometry");
        const torch::autograd::variable_list saved = ctx->get_saved_variables();
        const torch::Tensor &head = saved[0];
        const double cap = ctx->saved_data["cap"].toDouble();
        const double ln2 = ctx->saved_data["ln2"].toDouble();
        const int64_t rounding = ctx->saved_data["rounding"].toInt();
        const bool decoupled = ctx->saved_data["decoupled"].toBool();
        const int64_t term_count = (decoupled ? 3 : 2) * kLossChannels;
        const int64_t horizon = head.size(3);
        const int64_t tokens = head.size(0) * head.size(1);
        const torch::Tensor grad_close =
            grad_outputs[0].defined() ? grad_outputs[0].contiguous() : torch::Tensor();
        const torch::Tensor grad_terms =
            grad_outputs[1].defined() ? grad_outputs[1].contiguous() : torch::Tensor();
        if (grad_close.defined()) {
            check_f32_cuda(grad_close, "loss_geometry close gradient");
            TORCH_CHECK(grad_close.numel() == tokens * horizon,
                        "loss_geometry close gradient has ", grad_close.numel(),
                        " elements but the mean coordinate had ", tokens * horizon);
        }
        if (grad_terms.defined()) {
            check_f32_cuda(grad_terms, "loss_geometry term gradient");
            TORCH_CHECK(grad_terms.numel() == term_count,
                        "loss_geometry term gradient has ", grad_terms.numel(),
                        " elements, not ", term_count);
        }
        // The SAVED targets, strides and all: the forward retained the caller's tensor
        // rather than a dense copy of it, so the backward reads the same layout.
        const torch::Tensor &targets = saved[1];
        torch::Tensor grad_head = at::empty_like(head, at::MemoryFormat::Contiguous);
        const float narrow_ln2 = static_cast<float>(ln2);
        check_launch(
            fk_loss_geometry_backward(
                head.const_data_ptr(), saved[1].const_data_ptr(),
                saved[2].const_data_ptr(), saved[3].const_data_ptr(),
                saved[4].const_data_ptr(), saved[5].const_data_ptr(),
                saved[6].const_data_ptr(), saved[7].const_data_ptr(),
                grad_terms.defined() ? grad_terms.const_data_ptr() : nullptr,
                grad_close.defined() ? grad_close.const_data_ptr() : nullptr,
                grad_head.mutable_data_ptr(), tokens, horizon, targets.stride(1),
                targets.stride(2), targets.stride(3), static_cast<float>(cap),
                narrow_ln2, 1.0f / narrow_ln2, static_cast<int>(rounding),
                decoupled, current_stream(head)),
            "loss_geometry backward");
        return {grad_head,      torch::Tensor(), torch::Tensor(), torch::Tensor(),
                torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor(),
                torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor(),
                torch::Tensor()};
    }
};

// A CUDA-event timer, exposed because the composed-versus-fused comparison has to be
// measured with events rather than a host clock. The repository's own profiler learned this
// the expensive way: a host-timed mean over ten rounds reported this card's copy peak at
// 630 GB/s while its own kernels measured 1569 GB/s, so every roofline fraction in that
// profile was halved by contention landing in the denominator. Events plus a best-of-N
// reduction fix it. `stop` synchronizes, which is exactly why these are probe-only entry
// points and are never reachable from the model path.
struct Timer {
    cudaEvent_t start;
    cudaEvent_t stop;
};

template <typename Body> void *protect(Body body) {
    last_error.clear();
    try {
        return static_cast<void *>(new torch::Tensor(body()));
    } catch (const std::exception &error) {
        last_error = error.what();
    } catch (...) {
        last_error = "unknown C++ exception";
    }
    return nullptr;
}

const torch::Tensor &borrow(const void *handle) {
    return *static_cast<const torch::Tensor *>(handle);
}

} // namespace

extern "C" {

// Non-null on failure, and cleared by the next call on this thread.
const char *fk_last_error() { return last_error.empty() ? nullptr : last_error.c_str(); }

void *fk_relu_square(const void *input) {
    return protect([&] { return ReluSquare::apply(borrow(input)); });
}

void *fk_rope(const void *input, const void *cosine, const void *sine, int64_t heads) {
    return protect([&] {
        return Rope::apply(borrow(input), borrow(cosine), borrow(sine), heads);
    });
}

void *fk_qk_norm_rope(const void *input, const void *cosine, const void *sine,
                      int64_t heads, int64_t rounding) {
    return protect([&] {
        return QkNormRope::apply(borrow(input), borrow(cosine), borrow(sine), heads,
                                 rounding);
    });
}

// Three coupled outputs, or four decoupled outputs (the fourth is detached true-NLL
// terms). Every output owns a freshly allocated `torch::Tensor` handle. Returns 0 on
// success and leaves `fk_last_error` set otherwise.
int fk_loss_geometry(const void *head, const void *targets, const void *weighted_mask,
                     const void *mask, const void *sigma, const void *range,
                     const void *horizon_scale, const void *inverse_horizon,
                     const void *log_scale_gain, double cap, double ln2, int64_t rounding,
                     int64_t decoupled, void **outputs) {
    last_error.clear();
    try {
        const torch::autograd::variable_list produced = LossGeometryOp::apply(
            borrow(head), borrow(targets), borrow(weighted_mask), borrow(mask),
            borrow(sigma), borrow(range), borrow(horizon_scale), borrow(inverse_horizon),
            borrow(log_scale_gain), cap, ln2, rounding, decoupled != 0);
        const size_t expected = decoupled ? 4 : 3;
        TORCH_CHECK(produced.size() == expected, "the fused loss returned ", produced.size(),
                    " tensors, not ", expected);
        for (size_t index = 0; index < produced.size(); ++index) {
            outputs[index] = static_cast<void *>(new torch::Tensor(produced[index]));
        }
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
    } catch (...) {
        last_error = "unknown C++ exception";
    }
    return -1;
}

// The backward kernels called directly, with no autograd node around them. NOT
// differentiable and not for the model path: they exist so the microbenchmark can time the
// kernel rather than the kernel plus whatever objective the harness needed to reach it.
void *fk_relu_square_backward_raw(const void *input, const void *grad) {
    return protect([&] { return relu_square_backward(borrow(input), borrow(grad)); });
}

void *fk_rope_backward_raw(const void *grad, const void *cosine, const void *sine,
                           int64_t heads) {
    return protect(
        [&] { return rope_backward(borrow(grad), borrow(cosine), borrow(sine), heads); });
}

void *fk_qk_norm_rope_backward_raw(const void *grad, const void *input, const void *cosine,
                                   const void *sine, int64_t heads, int64_t rounding) {
    return protect([&] {
        return qk_norm_rope_backward(borrow(grad), borrow(input), borrow(cosine),
                                     borrow(sine), heads, static_cast<int>(rounding));
    });
}

// A bf16 clone through the vectorized copy kernel: the streaming roof, measured the same
// way as the kernels measured against it.
void *fk_stream_copy_tensor(const void *input) {
    return protect([&] {
        const torch::Tensor &source = borrow(input);
        check_bf16_cuda(source, "stream_copy input");
        TORCH_CHECK(source.is_contiguous(), "stream_copy input must be contiguous");
        torch::Tensor output = at::empty_like(source, at::MemoryFormat::Contiguous);
        check_launch(fk_stream_copy(source.const_data_ptr(), output.mutable_data_ptr(),
                                      source.numel(), current_stream(source)),
                     "stream_copy");
        return output;
    });
}

void *fk_timer_new() {
    last_error.clear();
    auto *timer = new Timer{};
    if (cudaEventCreate(&timer->start) != cudaSuccess ||
        cudaEventCreate(&timer->stop) != cudaSuccess) {
        last_error = "could not create CUDA events";
        delete timer;
        return nullptr;
    }
    return static_cast<void *>(timer);
}

// Records on the stream the kernels launch on, so the interval brackets exactly their work.
int fk_timer_start(void *handle) {
    auto *timer = static_cast<Timer *>(handle);
    return static_cast<int>(
        cudaEventRecord(timer->start, at::cuda::getCurrentCUDAStream().stream()));
}

// Milliseconds since `fk_timer_start`, or a negative value on failure.
double fk_timer_stop(void *handle) {
    auto *timer = static_cast<Timer *>(handle);
    if (cudaEventRecord(timer->stop, at::cuda::getCurrentCUDAStream().stream()) !=
            cudaSuccess ||
        cudaEventSynchronize(timer->stop) != cudaSuccess) {
        return -1.0;
    }
    float milliseconds = 0.0f;
    if (cudaEventElapsedTime(&milliseconds, timer->start, timer->stop) != cudaSuccess) {
        return -1.0;
    }
    return static_cast<double>(milliseconds);
}

void fk_timer_free(void *handle) {
    auto *timer = static_cast<Timer *>(handle);
    if (timer == nullptr) {
        return;
    }
    cudaEventDestroy(timer->start);
    cudaEventDestroy(timer->stop);
    delete timer;
}

// =========================================================================
// Fused Costate Bellman Target & CUDA-Graph MLP Trainer Bridge
// =========================================================================

static void check_fp32_cuda(const torch::Tensor &t, const char *name) {
    TORCH_CHECK(t.defined(), name, " is undefined");
    TORCH_CHECK(t.is_cuda(), name, " must be on CUDA, found ", t.device());
    TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be fp32, found ", t.scalar_type());
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

int fk_costate_bellman_target_tensors(
    const void *psi1_p, const void *hold1_p, const void *drift_p,
    const void *next_ok_p, const void *c1_p, const void *c32_p,
    const void *reward_p, const void *kappa_p, const void *borrow_p,
    const void *sigma_p, double w_max, double psi_unit, double w_cap,
    int64_t normalize_psi, void **outputs) {
    last_error.clear();
    try {
        torch::NoGradGuard no_grad;
        const torch::Tensor psi1 = borrow(psi1_p).contiguous();
        const torch::Tensor hold1 = borrow(hold1_p).contiguous();
        const torch::Tensor drift = borrow(drift_p).contiguous();
        const torch::Tensor next_ok = borrow(next_ok_p).to(torch::kUInt8).contiguous();
        const torch::Tensor c1 = borrow(c1_p).contiguous();
        const torch::Tensor c32 = borrow(c32_p).contiguous();
        const torch::Tensor reward = borrow(reward_p).contiguous();
        const torch::Tensor kappa = borrow(kappa_p).contiguous();
        const torch::Tensor borrow_t = borrow(borrow_p).contiguous();
        const torch::Tensor sigma = borrow(sigma_p).contiguous();

        check_fp32_cuda(psi1, "psi1");
        check_fp32_cuda(hold1, "hold1");
        check_fp32_cuda(drift, "drift");
        check_fp32_cuda(c1, "c1");
        check_fp32_cuda(c32, "c32");
        check_fp32_cuda(reward, "reward");
        check_fp32_cuda(kappa, "kappa");
        check_fp32_cuda(borrow_t, "borrow");
        check_fp32_cuda(sigma, "sigma");
        TORCH_CHECK(next_ok.is_cuda(), "next_ok must be on CUDA");
        TORCH_CHECK(psi1.dim() == 2 && hold1.sizes() == psi1.sizes(),
                    "psi1/hold1 shape mismatch");
        const int64_t batch = psi1.size(0);
        const int64_t grid = psi1.size(1);

        torch::Tensor y_psi = at::empty({batch, grid}, psi1.options());
        torch::Tensor y_hold = at::empty({batch, grid}, psi1.options());
        check_launch(
            fk_costate_bellman_target(
                psi1.const_data_ptr<float>(), hold1.const_data_ptr<float>(),
                drift.const_data_ptr<float>(), next_ok.const_data_ptr<uint8_t>(),
                c1.const_data_ptr<float>(), c32.const_data_ptr<float>(),
                reward.const_data_ptr<float>(), kappa.const_data_ptr<float>(),
                borrow_t.const_data_ptr<float>(), sigma.const_data_ptr<float>(),
                y_psi.mutable_data_ptr<float>(), y_hold.mutable_data_ptr<float>(),
                batch, static_cast<int>(grid), static_cast<float>(w_max),
                static_cast<float>(psi_unit), static_cast<float>(w_cap),
                static_cast<int>(normalize_psi), current_stream(psi1)),
            "costate_bellman_target");
        outputs[0] = static_cast<void *>(new torch::Tensor(y_psi));
        outputs[1] = static_cast<void *>(new torch::Tensor(y_hold));
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
    } catch (...) {
        last_error = "unknown C++ exception";
    }
    return -1;
}

} // extern "C"

namespace {

#ifndef USE_ROCM
// One capture stream per (thread, device) for every CostateTrainer. cuBLAS caches a workspace
// per (handle, stream), so drawing a new pool stream per trainer would allocate one for each of
// the pool's streams; and two threads must never capture on the same stream.
std::unordered_map<c10::DeviceIndex, at::cuda::CUDAStream> &capture_streams() {
    thread_local std::unordered_map<c10::DeviceIndex, at::cuda::CUDAStream> streams;
    return streams;
}

at::cuda::CUDAStream capture_stream(c10::DeviceIndex device) {
    auto &streams = capture_streams();
    auto found = streams.find(device);
    if (found == streams.end()) {
        found = streams.emplace(device, at::cuda::getStreamFromPool(false, device)).first;
    }
    return found->second;
}

#endif

// One CostateNet training session: the scratch buffers, a persistent batch-index buffer and
// (on NVIDIA CUDA) one CUDA graph holding a whole round of `steps_per_round` fused SGD steps.
//
// The graph is captured once, on the first round, and replayed for every later round. Capturing
// a fresh graph per round gave every round its own private mempool, and those pools were never
// reused: device memory grew by ~47 MiB a round until the 300-round head ran out (jobs 43413
// and 43414). The graph bakes in raw data pointers, so every tensor it reads is held here and
// must keep its storage for the trainer's lifetime; the caller refills `y_psi_norm`/`y_hold`
// in place between rounds and hands over each round's indices through `idx_buf`.
struct CostateTrainer {
    torch::Tensor x_norm, y_psi_norm, y_hold, idx_buf;
    torch::Tensor w0, b0, w1, b1, w2, b2;
    torch::Tensor m0, v0, m1, v1, m2, v2, m3, v3, m4, v4, m5, v5;
    torch::Tensor x_b, y_psi_b, y_hold_b, h0_pre, h0, h1_pre, h1, out, d_out, d_h1, d_h1_pre,
        d_h0, d_h0_pre, g_w0, g_b0, g_w1, g_b1, g_w2, g_b2, d_loss, d_step_local, d_adam_step;
    torch::Tensor w0_t, w1_t, w2_t, d_out_t, d_h1_pre_t, d_h0_pre_t;
    int64_t steps_per_round = 0, batch = 0, n_feat = 0, hidden = 0, grid = 0, out_dim = 0;
    float lr = 0, beta1 = 0, beta2 = 0, eps = 0, wd = 0;
#ifndef USE_ROCM
    c10::optional<at::cuda::CUDAStream> cap_stream;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    cudaEvent_t ev_ready = nullptr;
    cudaEvent_t ev_done = nullptr;
#endif

    ~CostateTrainer() {
#ifndef USE_ROCM
        // The graph must go before the tensors whose storage it points at.
        graph.reset();
        if (ev_ready != nullptr) {
            cudaEventDestroy(ev_ready);
        }
        if (ev_done != nullptr) {
            cudaEventDestroy(ev_done);
        }
#endif
    }

    void emit_step(void *stream) {
        auto &x_norm = this->x_norm;
        auto &y_psi_norm = this->y_psi_norm;
        auto &y_hold = this->y_hold;
        auto &idx_all = this->idx_buf;
        const auto batch = this->batch;
        const auto n_feat = this->n_feat;
        const auto hidden = this->hidden;
        const auto grid = this->grid;
        const auto out_dim = this->out_dim;
            check_launch(
                fk_gather_costate_batch(
                    x_norm.const_data_ptr<float>(), y_psi_norm.const_data_ptr<float>(),
                    y_hold.const_data_ptr<float>(), idx_all.const_data_ptr<int64_t>(),
                    d_step_local.const_data_ptr<int32_t>(),
                    x_b.mutable_data_ptr<float>(), y_psi_b.mutable_data_ptr<float>(),
                    y_hold_b.mutable_data_ptr<float>(), d_loss.mutable_data_ptr<float>(),
                    batch, n_feat, grid, stream),
                "gather_costate_batch");

            at::addmm_out(h0_pre, b0, x_b, w0_t);
            check_launch(
                fk_gelu_fwd_fp32(h0_pre.const_data_ptr<float>(),
                                 h0.mutable_data_ptr<float>(), h0.numel(), stream),
                "gelu_fwd_0");

            at::addmm_out(h1_pre, b1, h0, w1_t);
            check_launch(
                fk_gelu_fwd_fp32(h1_pre.const_data_ptr<float>(),
                                 h1.mutable_data_ptr<float>(), h1.numel(), stream),
                "gelu_fwd_1");

            at::addmm_out(out, b2, h1, w2_t);

            check_launch(
                fk_costate_head_loss_bwd(
                    out.const_data_ptr<float>(), y_psi_b.const_data_ptr<float>(),
                    y_hold_b.const_data_ptr<float>(), d_out.mutable_data_ptr<float>(),
                    d_loss.mutable_data_ptr<float>(), batch, static_cast<int>(grid),
                    stream),
                "costate_head_loss_bwd");

            at::mm_out(g_w2, d_out_t, h1);
            check_launch(
                fk_bias_colsum_fp32(d_out.const_data_ptr<float>(),
                                    g_b2.mutable_data_ptr<float>(), batch, out_dim, stream),
                "bias_colsum_2");
            at::mm_out(d_h1, d_out, w2);
            check_launch(
                fk_gelu_bwd_fp32(h1_pre.const_data_ptr<float>(),
                                 d_h1.const_data_ptr<float>(),
                                 d_h1_pre.mutable_data_ptr<float>(), h1.numel(), stream),
                "gelu_bwd_1");

            at::mm_out(g_w1, d_h1_pre_t, h0);
            check_launch(
                fk_bias_colsum_fp32(d_h1_pre.const_data_ptr<float>(),
                                    g_b1.mutable_data_ptr<float>(), batch, hidden, stream),
                "bias_colsum_1");
            at::mm_out(d_h0, d_h1_pre, w1);
            check_launch(
                fk_gelu_bwd_fp32(h0_pre.const_data_ptr<float>(),
                                 d_h0.const_data_ptr<float>(),
                                 d_h0_pre.mutable_data_ptr<float>(), h0.numel(), stream),
                "gelu_bwd_0");

            at::mm_out(g_w0, d_h0_pre_t, x_b);
            check_launch(
                fk_bias_colsum_fp32(d_h0_pre.const_data_ptr<float>(),
                                    g_b0.mutable_data_ptr<float>(), batch, hidden, stream),
                "bias_colsum_0");

            check_launch(
                fk_adamw_multi6_fp32(
                    w0.mutable_data_ptr<float>(), g_w0.const_data_ptr<float>(),
                    m0.mutable_data_ptr<float>(), v0.mutable_data_ptr<float>(), w0.numel(),
                    b0.mutable_data_ptr<float>(), g_b0.const_data_ptr<float>(),
                    m1.mutable_data_ptr<float>(), v1.mutable_data_ptr<float>(), b0.numel(),
                    w1.mutable_data_ptr<float>(), g_w1.const_data_ptr<float>(),
                    m2.mutable_data_ptr<float>(), v2.mutable_data_ptr<float>(), w1.numel(),
                    b1.mutable_data_ptr<float>(), g_b1.const_data_ptr<float>(),
                    m3.mutable_data_ptr<float>(), v3.mutable_data_ptr<float>(), b1.numel(),
                    w2.mutable_data_ptr<float>(), g_w2.const_data_ptr<float>(),
                    m4.mutable_data_ptr<float>(), v4.mutable_data_ptr<float>(), w2.numel(),
                    b2.mutable_data_ptr<float>(), g_b2.const_data_ptr<float>(),
                    m5.mutable_data_ptr<float>(), v5.mutable_data_ptr<float>(), b2.numel(),
                    d_adam_step.const_data_ptr<int32_t>(),
                    static_cast<float>(lr), static_cast<float>(beta1),
                    static_cast<float>(beta2), static_cast<float>(eps),
                    static_cast<float>(wd), stream),
                "adamw_multi6");

            check_launch(
                fk_inc_counters(d_step_local.mutable_data_ptr<int32_t>(),
                                d_adam_step.mutable_data_ptr<int32_t>(), stream),
                "inc_counters");
    }

    void round(const torch::Tensor &idx, int64_t adam_step_start) {
        TORCH_CHECK(idx.sizes() == idx_buf.sizes() && idx.scalar_type() == torch::kInt64 &&
                        idx.device() == idx_buf.device(),
                    "idx must be [steps_per_round, batch] int64 on the trainer's device");
        idx_buf.copy_(idx);
        d_step_local.zero_();
        d_adam_step.fill_(static_cast<int32_t>(adam_step_start));
#ifndef USE_ROCM
        const auto dev_idx = x_norm.device().index();
        // Events belong to the current device, so it must be the trainer's.
        c10::cuda::CUDAGuard device_guard(dev_idx);
        auto caller_stream = at::cuda::getCurrentCUDAStream(dev_idx);
        if (!cap_stream) {
            cap_stream = capture_stream(dev_idx);
            check_launch(static_cast<int>(cudaEventCreateWithFlags(&ev_ready, cudaEventDisableTiming)),
                         "event_create_ready");
            check_launch(static_cast<int>(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming)),
                         "event_create_done");
        }
        check_launch(static_cast<int>(cudaEventRecord(ev_ready, caller_stream.stream())),
                     "event_record_ready");
        check_launch(static_cast<int>(cudaStreamWaitEvent(cap_stream->stream(), ev_ready, 0)),
                     "stream_wait_ready");
        {
            c10::cuda::CUDAStreamGuard guard(*cap_stream);
            void *s_ptr = static_cast<void *>(cap_stream->stream());
            if (!graph) {
                // Warm up cuBLAS handles/workspaces on zeroed scratch (no weight mutation), so
                // capture allocates nothing.
                x_b.zero_();
                h0.zero_();
                h1.zero_();
                d_out.zero_();
                d_h1_pre.zero_();
                d_h0_pre.zero_();
                at::addmm_out(h0_pre, b0, x_b, w0_t);
                at::addmm_out(h1_pre, b1, h0, w1_t);
                at::addmm_out(out, b2, h1, w2_t);
                at::mm_out(g_w2, d_out_t, h1);
                at::mm_out(d_h1, d_out, w2);
                at::mm_out(g_w1, d_h1_pre_t, h0);
                at::mm_out(d_h0, d_h1_pre, w1);
                at::mm_out(g_w0, d_h0_pre_t, x_b);
                auto captured = std::make_unique<at::cuda::CUDAGraph>();
                // Thread-local mode: CUDA work on other threads cannot invalidate this capture.
                captured->capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
                try {
                    for (int64_t step = 0; step < steps_per_round; ++step) {
                        emit_step(s_ptr);
                    }
                    captured->capture_end();
                } catch (...) {
                    // A failed capture leaves the stream capturing. End it, drop the partial
                    // graph, and retire the stream so no later trainer captures into it.
                    cudaGraph_t partial = nullptr;
                    if (cudaStreamEndCapture(cap_stream->stream(), &partial) == cudaSuccess &&
                        partial != nullptr) {
                        cudaGraphDestroy(partial);
                    }
                    (void)cudaGetLastError();
                    // Leaked on purpose: CUDAGraph's destructor assumes a completed capture.
                    (void)captured.release();
                    capture_streams().erase(dev_idx);
                    cap_stream.reset();
                    throw;
                }
                graph = std::move(captured);
            }
            graph->replay();
            check_launch(static_cast<int>(cudaEventRecord(ev_done, cap_stream->stream())),
                         "event_record_done");
        }
        check_launch(static_cast<int>(cudaStreamWaitEvent(caller_stream.stream(), ev_done, 0)),
                     "caller_wait_done");
#else
        void *s_ptr = current_stream(x_norm);
        for (int64_t step = 0; step < steps_per_round; ++step) {
            emit_step(s_ptr);
        }
#endif
    }
};

// Persistent in-graph Bellman + MLP trainer: computes exact target-network Bellman targets ONLY
// for the `R = steps_per_round * batch` sampled rows of each round (11-19x fewer rows than the
// full panel, constant in T), fused into the SAME persistent CUDA graph as the `steps_per_round`
// AdamW updates. Because the target forward runs before any step updates `w0..b2`, it reads
// `w0..b2` directly with zero `vs_tgt` copy, zero eager launches, and optional loss sync.
struct CostateBellmanTrainer {
    static constexpr int64_t kTgtChunkMax = 65536;
    torch::Tensor x_cur_norm, x_nxt_norm;
    torch::Tensor sigma_next, shadow_long, shadow_short, drift, next_ok, c1, c32, reward, kappa,
        borrow, sigma_cur, w_cap;
    torch::Tensor w0, b0, w1, b1, w2, b2;
    torch::Tensor m0, v0, m1, v1, m2, v2, m3, v3, m4, v4, m5, v5;
    torch::Tensor idx_buf;
    // Target-pass scratch (bounded by `tgt_chunk = min(R, 65536)` rows).
    torch::Tensor tgt_x, tgt_h0, tgt_h1, tgt_out;
    // Round targets `[R, grid]` (25 * 2048 * 121 * 4 = 24.8 MiB each, vs 472 MiB full-panel).
    torch::Tensor y_psi_round, y_hold_round;
    // Per-step training scratch `[batch, ...]`.
    torch::Tensor x_b, h0_pre, h0, h1_pre, h1, out, d_out, d_h1, d_h1_pre, d_h0, d_h0_pre;
    torch::Tensor g_w0, g_b0, g_w1, g_b1, g_w2, g_b2, d_loss, d_adam_step;
    torch::Tensor w0_t, w1_t, w2_t, d_out_t, d_h1_pre_t, d_h0_pre_t;
    int64_t steps_per_round = 0, batch = 0, round_rows = 0, tgt_chunk = 0;
    int64_t n_feat = 0, hidden = 0, grid = 0, out_dim = 0;
    float w_max = 0, psi_unit = 0;
    float lr = 0, beta1 = 0, beta2 = 0, eps = 0, wd = 0;
#ifndef USE_ROCM
    c10::optional<at::cuda::CUDAStream> cap_stream;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    cudaEvent_t ev_ready = nullptr;
    cudaEvent_t ev_done = nullptr;
#endif

    ~CostateBellmanTrainer() {
#ifndef USE_ROCM
        if (cap_stream) {
            cudaStreamSynchronize(cap_stream->stream());
        }
        graph.reset();
        if (ev_ready != nullptr) {
            cudaEventDestroy(ev_ready);
        }
        if (ev_done != nullptr) {
            cudaEventDestroy(ev_done);
        }
#endif
    }

    void emit_targets(void *stream) {
        const int64_t *idx_base = idx_buf.const_data_ptr<int64_t>();
        float *yp_base = y_psi_round.mutable_data_ptr<float>();
        float *yh_base = y_hold_round.mutable_data_ptr<float>();
        for (int64_t off = 0; off < round_rows; off += tgt_chunk) {
            const int64_t take = std::min(tgt_chunk, round_rows - off);
            torch::Tensor tx = (take == tgt_chunk) ? tgt_x : tgt_x.narrow(0, 0, take);
            torch::Tensor th0 = (take == tgt_chunk) ? tgt_h0 : tgt_h0.narrow(0, 0, take);
            torch::Tensor th1 = (take == tgt_chunk) ? tgt_h1 : tgt_h1.narrow(0, 0, take);
            torch::Tensor tout = (take == tgt_chunk) ? tgt_out : tgt_out.narrow(0, 0, take);

            check_launch(
                fk_gather_rows_fp32(x_nxt_norm.const_data_ptr<float>(), idx_base + off,
                                    tx.mutable_data_ptr<float>(), nullptr, take, n_feat, stream),
                "bellman_gather_xn");
            at::addmm_out(th0, b0, tx, w0_t);
            check_launch(
                fk_gelu_fwd_fp32(th0.const_data_ptr<float>(), th0.mutable_data_ptr<float>(),
                                 take * hidden, stream),
                "bellman_tgt_gelu0");
            at::addmm_out(th1, b1, th0, w1_t);
            check_launch(
                fk_gelu_fwd_fp32(th1.const_data_ptr<float>(), th1.mutable_data_ptr<float>(),
                                 take * hidden, stream),
                "bellman_tgt_gelu1");
            at::addmm_out(tout, b2, th1, w2_t);
            check_launch(
                fk_costate_head_bellman_round(
                    tout.const_data_ptr<float>(), idx_base + off,
                    sigma_next.const_data_ptr<float>(), shadow_long.const_data_ptr<float>(),
                    shadow_short.const_data_ptr<float>(), drift.const_data_ptr<float>(),
                    next_ok.const_data_ptr<uint8_t>(), c1.const_data_ptr<float>(),
                    c32.const_data_ptr<float>(), reward.const_data_ptr<float>(),
                    kappa.const_data_ptr<float>(), borrow.const_data_ptr<float>(),
                    sigma_cur.const_data_ptr<float>(), w_cap.const_data_ptr<float>(),
                    yp_base + off * grid, yh_base + off * grid, take, static_cast<int>(grid),
                    w_max, psi_unit, stream),
                "costate_head_bellman_round");
        }
    }

    void emit_step(int64_t step, bool record_loss, void *stream) {
        const int64_t *idx_step = idx_buf.const_data_ptr<int64_t>() + step * batch;
        const float *yp_step = y_psi_round.const_data_ptr<float>() + step * batch * grid;
        const float *yh_step = y_hold_round.const_data_ptr<float>() + step * batch * grid;
        float *loss_ptr = record_loss ? d_loss.mutable_data_ptr<float>() : nullptr;

        check_launch(
            fk_gather_rows_fp32(x_cur_norm.const_data_ptr<float>(), idx_step,
                                x_b.mutable_data_ptr<float>(), loss_ptr, batch, n_feat, stream),
            "bellman_gather_xc");
        at::addmm_out(h0_pre, b0, x_b, w0_t);
        check_launch(
            fk_gelu_fwd_fp32(h0_pre.const_data_ptr<float>(), h0.mutable_data_ptr<float>(),
                             h0.numel(), stream),
            "gelu_fwd_0");
        at::addmm_out(h1_pre, b1, h0, w1_t);
        check_launch(
            fk_gelu_fwd_fp32(h1_pre.const_data_ptr<float>(), h1.mutable_data_ptr<float>(),
                             h1.numel(), stream),
            "gelu_fwd_1");
        at::addmm_out(out, b2, h1, w2_t);
        check_launch(
            fk_costate_head_loss_bwd(out.const_data_ptr<float>(), yp_step, yh_step,
                                     d_out.mutable_data_ptr<float>(), loss_ptr, batch,
                                     static_cast<int>(grid), stream),
            "costate_head_loss_bwd");

        at::mm_out(g_w2, d_out_t, h1);
        check_launch(
            fk_bias_colsum_fp32(d_out.const_data_ptr<float>(), g_b2.mutable_data_ptr<float>(),
                                batch, out_dim, stream),
            "bias_colsum_2");
        at::mm_out(d_h1, d_out, w2);
        check_launch(
            fk_gelu_bwd_fp32(h1_pre.const_data_ptr<float>(), d_h1.const_data_ptr<float>(),
                             d_h1_pre.mutable_data_ptr<float>(), h1.numel(), stream),
            "gelu_bwd_1");

        at::mm_out(g_w1, d_h1_pre_t, h0);
        check_launch(
            fk_bias_colsum_fp32(d_h1_pre.const_data_ptr<float>(), g_b1.mutable_data_ptr<float>(),
                                batch, hidden, stream),
            "bias_colsum_1");
        at::mm_out(d_h0, d_h1_pre, w1);
        check_launch(
            fk_gelu_bwd_fp32(h0_pre.const_data_ptr<float>(), d_h0.const_data_ptr<float>(),
                             d_h0_pre.mutable_data_ptr<float>(), h0.numel(), stream),
            "gelu_bwd_0");

        at::mm_out(g_w0, d_h0_pre_t, x_b);
        check_launch(
            fk_bias_colsum_fp32(d_h0_pre.const_data_ptr<float>(), g_b0.mutable_data_ptr<float>(),
                                batch, hidden, stream),
            "bias_colsum_0");

        check_launch(
            fk_adamw_multi6_fp32(
                w0.mutable_data_ptr<float>(), g_w0.const_data_ptr<float>(),
                m0.mutable_data_ptr<float>(), v0.mutable_data_ptr<float>(), w0.numel(),
                b0.mutable_data_ptr<float>(), g_b0.const_data_ptr<float>(),
                m1.mutable_data_ptr<float>(), v1.mutable_data_ptr<float>(), b0.numel(),
                w1.mutable_data_ptr<float>(), g_w1.const_data_ptr<float>(),
                m2.mutable_data_ptr<float>(), v2.mutable_data_ptr<float>(), w1.numel(),
                b1.mutable_data_ptr<float>(), g_b1.const_data_ptr<float>(),
                m3.mutable_data_ptr<float>(), v3.mutable_data_ptr<float>(), b1.numel(),
                w2.mutable_data_ptr<float>(), g_w2.const_data_ptr<float>(),
                m4.mutable_data_ptr<float>(), v4.mutable_data_ptr<float>(), w2.numel(),
                b2.mutable_data_ptr<float>(), g_b2.const_data_ptr<float>(),
                m5.mutable_data_ptr<float>(), v5.mutable_data_ptr<float>(), b2.numel(),
                d_adam_step.const_data_ptr<int32_t>(), lr, beta1, beta2, eps, wd, stream),
            "adamw_multi6");
        check_launch(fk_inc_counters(nullptr, d_adam_step.mutable_data_ptr<int32_t>(), stream),
                     "inc_counters");
    }

    void round(const torch::Tensor &idx, int64_t adam_step_start) {
        TORCH_CHECK(idx.sizes() == idx_buf.sizes() && idx.scalar_type() == torch::kInt64 &&
                        idx.device() == idx_buf.device(),
                    "idx must be [steps_per_round, batch] int64 on the trainer's device");
        idx_buf.copy_(idx);
        d_adam_step.fill_(static_cast<int32_t>(adam_step_start));
#ifndef USE_ROCM
        const auto dev_idx = x_cur_norm.device().index();
        // Events belong to the current device, so it must be the trainer's.
        c10::cuda::CUDAGuard device_guard(dev_idx);
        auto caller_stream = at::cuda::getCurrentCUDAStream(dev_idx);
        if (!cap_stream) {
            cap_stream = capture_stream(dev_idx);
            check_launch(static_cast<int>(cudaEventCreateWithFlags(&ev_ready, cudaEventDisableTiming)),
                         "event_create_ready");
            check_launch(static_cast<int>(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming)),
                         "event_create_done");
        }
        check_launch(static_cast<int>(cudaEventRecord(ev_ready, caller_stream.stream())),
                     "event_record_ready");
        check_launch(static_cast<int>(cudaStreamWaitEvent(cap_stream->stream(), ev_ready, 0)),
                     "stream_wait_ready");
        {
            c10::cuda::CUDAStreamGuard guard(*cap_stream);
            void *s_ptr = static_cast<void *>(cap_stream->stream());
            if (!graph) {
                // Warm up cuBLAS workspaces for both target-pass and step-pass shapes before capture.
                tgt_x.zero_();
                tgt_h0.zero_();
                tgt_h1.zero_();
                x_b.zero_();
                h0.zero_();
                h1.zero_();
                d_out.zero_();
                d_h1_pre.zero_();
                d_h0_pre.zero_();
                for (int64_t off = 0; off < round_rows; off += tgt_chunk) {
                    const int64_t take = std::min(tgt_chunk, round_rows - off);
                    torch::Tensor tx = (take == tgt_chunk) ? tgt_x : tgt_x.narrow(0, 0, take);
                    torch::Tensor th0 = (take == tgt_chunk) ? tgt_h0 : tgt_h0.narrow(0, 0, take);
                    torch::Tensor th1 = (take == tgt_chunk) ? tgt_h1 : tgt_h1.narrow(0, 0, take);
                    torch::Tensor tout = (take == tgt_chunk) ? tgt_out : tgt_out.narrow(0, 0, take);
                    at::addmm_out(th0, b0, tx, w0_t);
                    at::addmm_out(th1, b1, th0, w1_t);
                    at::addmm_out(tout, b2, th1, w2_t);
                }
                at::addmm_out(h0_pre, b0, x_b, w0_t);
                at::addmm_out(h1_pre, b1, h0, w1_t);
                at::addmm_out(out, b2, h1, w2_t);
                at::mm_out(g_w2, d_out_t, h1);
                at::mm_out(d_h1, d_out, w2);
                at::mm_out(g_w1, d_h1_pre_t, h0);
                at::mm_out(d_h0, d_h1_pre, w1);
                at::mm_out(g_w0, d_h0_pre_t, x_b);

                auto captured = std::make_unique<at::cuda::CUDAGraph>();
                // Thread-local mode: CUDA work on other threads cannot invalidate this capture.
                captured->capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
                try {
                    emit_targets(s_ptr);
                    for (int64_t step = 0; step < steps_per_round; ++step) {
                        emit_step(step, step + 1 == steps_per_round, s_ptr);
                    }
                    captured->capture_end();
                } catch (...) {
                    cudaGraph_t partial = nullptr;
                    if (cudaStreamEndCapture(cap_stream->stream(), &partial) == cudaSuccess &&
                        partial != nullptr) {
                        cudaGraphDestroy(partial);
                    }
                    (void)cudaGetLastError();
                    // Leaked on purpose: CUDAGraph's destructor assumes a completed capture.
                    (void)captured.release();
                    capture_streams().erase(dev_idx);
                    cap_stream.reset();
                    throw;
                }
                graph = std::move(captured);
            }
            graph->replay();
            check_launch(static_cast<int>(cudaEventRecord(ev_done, cap_stream->stream())),
                         "event_record_done");
        }
        check_launch(static_cast<int>(cudaStreamWaitEvent(caller_stream.stream(), ev_done, 0)),
                     "caller_wait_done");
#else
        void *s_ptr = current_stream(x_cur_norm);
        emit_targets(s_ptr);
        for (int64_t step = 0; step < steps_per_round; ++step) {
            emit_step(step, step + 1 == steps_per_round, s_ptr);
        }
#endif
    }
};

// Persistent in-graph Residual Continuation Costate Bellman + MLP trainer:
// predicts ONLY the smooth bounded continuation C_tilde(x, w) (out_dim = grid, NO D head),
// reconstructing tomorrow's exact analytical `r_nxt - kap_nxt * w + bor_nxt * 1[w<0]` inside
// the Bellman kernel with exact sharp borrow kink and exact O(1) cost-scale normalization.
struct ResCostateBellmanTrainer {
    static constexpr int64_t kTgtChunkMax = 65536;
    torch::Tensor x_cur_norm, x_nxt_norm;
    torch::Tensor r_nxt, kap_nxt, bor_nxt, scale_nxt, drift, next_ok, c1_nxt, c32_nxt,
        scale_cur, w_cap;
    torch::Tensor w0, b0, w1, b1, w2, b2;
    torch::Tensor m0, v0, m1, v1, m2, v2, m3, v3, m4, v4, m5, v5;
    torch::Tensor idx_buf;
    torch::Tensor tgt_x, tgt_h0, tgt_h1, tgt_out;
    torch::Tensor y_cont_round;
    torch::Tensor x_b, h0_pre, h0, h1_pre, h1, out, d_out, d_h1, d_h1_pre, d_h0, d_h0_pre;
    torch::Tensor g_w0, g_b0, g_w1, g_b1, g_w2, g_b2, d_loss, d_adam_step;
    torch::Tensor w0_t, w1_t, w2_t, d_out_t, d_h1_pre_t, d_h0_pre_t;
    int64_t steps_per_round = 0, batch = 0, round_rows = 0, tgt_chunk = 0;
    int64_t n_feat = 0, hidden = 0, grid = 0;
    float w_max = 0;
    float lr = 0, beta1 = 0, beta2 = 0, eps = 0, wd = 0;
#ifndef USE_ROCM
    c10::optional<at::cuda::CUDAStream> cap_stream;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    cudaEvent_t ev_ready = nullptr;
    cudaEvent_t ev_done = nullptr;
#endif

    ~ResCostateBellmanTrainer() {
#ifndef USE_ROCM
        if (cap_stream) {
            cudaStreamSynchronize(cap_stream->stream());
        }
        graph.reset();
        if (ev_ready != nullptr) {
            cudaEventDestroy(ev_ready);
        }
        if (ev_done != nullptr) {
            cudaEventDestroy(ev_done);
        }
#endif
    }

    void emit_targets(void *stream) {
        const int64_t *idx_base = idx_buf.const_data_ptr<int64_t>();
        float *yc_base = y_cont_round.mutable_data_ptr<float>();
        for (int64_t off = 0; off < round_rows; off += tgt_chunk) {
            const int64_t take = std::min(tgt_chunk, round_rows - off);
            torch::Tensor tx = (take == tgt_chunk) ? tgt_x : tgt_x.narrow(0, 0, take);
            torch::Tensor th0 = (take == tgt_chunk) ? tgt_h0 : tgt_h0.narrow(0, 0, take);
            torch::Tensor th1 = (take == tgt_chunk) ? tgt_h1 : tgt_h1.narrow(0, 0, take);
            torch::Tensor tout = (take == tgt_chunk) ? tgt_out : tgt_out.narrow(0, 0, take);

            check_launch(
                fk_gather_rows_fp32(x_nxt_norm.const_data_ptr<float>(), idx_base + off,
                                    tx.mutable_data_ptr<float>(), nullptr, take, n_feat, stream),
                "res_bellman_gather_xn");
            at::addmm_out(th0, b0, tx, w0_t);
            check_launch(
                fk_gelu_fwd_fp32(th0.const_data_ptr<float>(), th0.mutable_data_ptr<float>(),
                                 take * hidden, stream),
                "res_bellman_tgt_gelu0");
            at::addmm_out(th1, b1, th0, w1_t);
            check_launch(
                fk_gelu_fwd_fp32(th1.const_data_ptr<float>(), th1.mutable_data_ptr<float>(),
                                 take * hidden, stream),
                "res_bellman_tgt_gelu1");
            at::addmm_out(tout, b2, th1, w2_t);
            check_launch(
                fk_res_costate_head_bellman_round(
                    tout.const_data_ptr<float>(), idx_base + off,
                    r_nxt.const_data_ptr<float>(), kap_nxt.const_data_ptr<float>(),
                    bor_nxt.const_data_ptr<float>(), scale_nxt.const_data_ptr<float>(),
                    drift.const_data_ptr<float>(), next_ok.const_data_ptr<uint8_t>(),
                    c1_nxt.const_data_ptr<float>(), c32_nxt.const_data_ptr<float>(),
                    scale_cur.const_data_ptr<float>(), w_cap.const_data_ptr<float>(),
                    yc_base + off * grid, take, static_cast<int>(grid), w_max, stream),
                "res_costate_head_bellman_round");
        }
    }

    void emit_step(int64_t step, bool record_loss, void *stream) {
        const int64_t *idx_step = idx_buf.const_data_ptr<int64_t>() + step * batch;
        const float *yc_step = y_cont_round.const_data_ptr<float>() + step * batch * grid;
        float *loss_ptr = record_loss ? d_loss.mutable_data_ptr<float>() : nullptr;

        check_launch(
            fk_gather_rows_fp32(x_cur_norm.const_data_ptr<float>(), idx_step,
                                x_b.mutable_data_ptr<float>(), loss_ptr, batch, n_feat, stream),
            "res_bellman_gather_xc");
        at::addmm_out(h0_pre, b0, x_b, w0_t);
        check_launch(
            fk_gelu_fwd_fp32(h0_pre.const_data_ptr<float>(), h0.mutable_data_ptr<float>(),
                             h0.numel(), stream),
            "res_gelu_fwd_0");
        at::addmm_out(h1_pre, b1, h0, w1_t);
        check_launch(
            fk_gelu_fwd_fp32(h1_pre.const_data_ptr<float>(), h1.mutable_data_ptr<float>(),
                             h1.numel(), stream),
            "res_gelu_fwd_1");
        at::addmm_out(out, b2, h1, w2_t);
        check_launch(
            fk_res_costate_head_loss_bwd(out.const_data_ptr<float>(), yc_step,
                                         d_out.mutable_data_ptr<float>(), loss_ptr, batch,
                                         static_cast<int>(grid), stream),
            "res_costate_head_loss_bwd");

        at::mm_out(g_w2, d_out_t, h1);
        check_launch(
            fk_bias_colsum_fp32(d_out.const_data_ptr<float>(), g_b2.mutable_data_ptr<float>(),
                                batch, grid, stream),
            "res_bias_colsum_2");
        at::mm_out(d_h1, d_out, w2);
        check_launch(
            fk_gelu_bwd_fp32(h1_pre.const_data_ptr<float>(), d_h1.const_data_ptr<float>(),
                             d_h1_pre.mutable_data_ptr<float>(), h1.numel(), stream),
            "res_gelu_bwd_1");

        at::mm_out(g_w1, d_h1_pre_t, h0);
        check_launch(
            fk_bias_colsum_fp32(d_h1_pre.const_data_ptr<float>(), g_b1.mutable_data_ptr<float>(),
                                batch, hidden, stream),
            "res_bias_colsum_1");
        at::mm_out(d_h0, d_h1_pre, w1);
        check_launch(
            fk_gelu_bwd_fp32(h0_pre.const_data_ptr<float>(), d_h0.const_data_ptr<float>(),
                             d_h0_pre.mutable_data_ptr<float>(), h0.numel(), stream),
            "res_gelu_bwd_0");

        at::mm_out(g_w0, d_h0_pre_t, x_b);
        check_launch(
            fk_bias_colsum_fp32(d_h0_pre.const_data_ptr<float>(), g_b0.mutable_data_ptr<float>(),
                                batch, hidden, stream),
            "res_bias_colsum_0");

        check_launch(
            fk_adamw_multi6_fp32(
                w0.mutable_data_ptr<float>(), g_w0.const_data_ptr<float>(),
                m0.mutable_data_ptr<float>(), v0.mutable_data_ptr<float>(), w0.numel(),
                b0.mutable_data_ptr<float>(), g_b0.const_data_ptr<float>(),
                m1.mutable_data_ptr<float>(), v1.mutable_data_ptr<float>(), b0.numel(),
                w1.mutable_data_ptr<float>(), g_w1.const_data_ptr<float>(),
                m2.mutable_data_ptr<float>(), v2.mutable_data_ptr<float>(), w1.numel(),
                b1.mutable_data_ptr<float>(), g_b1.const_data_ptr<float>(),
                m3.mutable_data_ptr<float>(), v3.mutable_data_ptr<float>(), b1.numel(),
                w2.mutable_data_ptr<float>(), g_w2.const_data_ptr<float>(),
                m4.mutable_data_ptr<float>(), v4.mutable_data_ptr<float>(), w2.numel(),
                b2.mutable_data_ptr<float>(), g_b2.const_data_ptr<float>(),
                m5.mutable_data_ptr<float>(), v5.mutable_data_ptr<float>(), b2.numel(),
                d_adam_step.const_data_ptr<int32_t>(), lr, beta1, beta2, eps, wd, stream),
            "res_adamw_multi6");
        check_launch(fk_inc_counters(nullptr, d_adam_step.mutable_data_ptr<int32_t>(), stream),
                     "res_inc_counters");
    }

    void round(const torch::Tensor &idx, int64_t adam_step_start) {
        TORCH_CHECK(idx.sizes() == idx_buf.sizes() && idx.scalar_type() == torch::kInt64 &&
                        idx.device() == idx_buf.device(),
                    "idx must be [steps_per_round, batch] int64 on the trainer's device");
        idx_buf.copy_(idx);
        d_adam_step.fill_(static_cast<int32_t>(adam_step_start));
#ifndef USE_ROCM
        const auto dev_idx = x_cur_norm.device().index();
        c10::cuda::CUDAGuard device_guard(dev_idx);
        auto caller_stream = at::cuda::getCurrentCUDAStream(dev_idx);
        if (!cap_stream) {
            cap_stream = capture_stream(dev_idx);
            check_launch(static_cast<int>(cudaEventCreateWithFlags(&ev_ready, cudaEventDisableTiming)),
                         "res_event_create_ready");
            check_launch(static_cast<int>(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming)),
                         "res_event_create_done");
        }
        check_launch(static_cast<int>(cudaEventRecord(ev_ready, caller_stream.stream())),
                     "res_event_record_ready");
        check_launch(static_cast<int>(cudaStreamWaitEvent(cap_stream->stream(), ev_ready, 0)),
                     "res_stream_wait_ready");
        {
            c10::cuda::CUDAStreamGuard guard(*cap_stream);
            void *s_ptr = static_cast<void *>(cap_stream->stream());
            if (!graph) {
                tgt_x.zero_();
                tgt_h0.zero_();
                tgt_h1.zero_();
                x_b.zero_();
                h0.zero_();
                h1.zero_();
                d_out.zero_();
                d_h1_pre.zero_();
                d_h0_pre.zero_();
                for (int64_t off = 0; off < round_rows; off += tgt_chunk) {
                    const int64_t take = std::min(tgt_chunk, round_rows - off);
                    torch::Tensor tx = (take == tgt_chunk) ? tgt_x : tgt_x.narrow(0, 0, take);
                    torch::Tensor th0 = (take == tgt_chunk) ? tgt_h0 : tgt_h0.narrow(0, 0, take);
                    torch::Tensor th1 = (take == tgt_chunk) ? tgt_h1 : tgt_h1.narrow(0, 0, take);
                    torch::Tensor tout = (take == tgt_chunk) ? tgt_out : tgt_out.narrow(0, 0, take);
                    at::addmm_out(th0, b0, tx, w0_t);
                    at::addmm_out(th1, b1, th0, w1_t);
                    at::addmm_out(tout, b2, th1, w2_t);
                }
                at::addmm_out(h0_pre, b0, x_b, w0_t);
                at::addmm_out(h1_pre, b1, h0, w1_t);
                at::addmm_out(out, b2, h1, w2_t);
                at::mm_out(g_w2, d_out_t, h1);
                at::mm_out(d_h1, d_out, w2);
                at::mm_out(g_w1, d_h1_pre_t, h0);
                at::mm_out(d_h0, d_h1_pre, w1);
                at::mm_out(g_w0, d_h0_pre_t, x_b);

                auto captured = std::make_unique<at::cuda::CUDAGraph>();
                captured->capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
                try {
                    emit_targets(s_ptr);
                    for (int64_t step = 0; step < steps_per_round; ++step) {
                        emit_step(step, step + 1 == steps_per_round, s_ptr);
                    }
                    captured->capture_end();
                } catch (...) {
                    cudaGraph_t partial = nullptr;
                    if (cudaStreamEndCapture(cap_stream->stream(), &partial) == cudaSuccess &&
                        partial != nullptr) {
                        cudaGraphDestroy(partial);
                    }
                    (void)cudaGetLastError();
                    (void)captured.release();
                    capture_streams().erase(dev_idx);
                    cap_stream.reset();
                    throw;
                }
                graph = std::move(captured);
            }
            graph->replay();
            check_launch(static_cast<int>(cudaEventRecord(ev_done, cap_stream->stream())),
                         "res_event_record_done");
        }
        check_launch(static_cast<int>(cudaStreamWaitEvent(caller_stream.stream(), ev_done, 0)),
                     "res_caller_wait_done");
#else
        void *s_ptr = current_stream(x_cur_norm);
        emit_targets(s_ptr);
        for (int64_t step = 0; step < steps_per_round; ++step) {
            emit_step(step, step + 1 == steps_per_round, s_ptr);
        }
#endif
    }
};

} // namespace

extern "C" {

// Caching-allocator bytes on `device` after returning every cached block to the driver: what
// is still allocated, and what is still reserved (live blocks plus pools that cannot be freed).
// CUDA only; the graph pools it exists to audit are a CUDA-graph feature.
int fk_cuda_settled_memory_cpp(int64_t device, int64_t *allocated_out, int64_t *reserved_out) {
    last_error.clear();
    try {
#ifdef USE_ROCM
        TORCH_CHECK(false, "fk_cuda_settled_memory is CUDA-only");
#else
        const auto index = static_cast<c10::DeviceIndex>(device);
        c10::cuda::CUDAGuard guard(index);
        TORCH_CHECK(cudaDeviceSynchronize() == cudaSuccess, "device synchronize failed");
        c10::cuda::CUDACachingAllocator::emptyCache();
        const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(index);
        const auto all = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
        *allocated_out = stats.allocated_bytes[all].current;
        *reserved_out = stats.reserved_bytes[all].current;
        return 0;
#endif
    } catch (const std::exception &error) {
        last_error = error.what();
    } catch (...) {
        last_error = "unknown C++ exception";
    }
    return -1;
}

int fk_costate_trainer_new_cpp(
    const void *x_norm_p, const void *y_psi_norm_p, const void *y_hold_p,
    const void *w0_p, const void *b0_p,
    const void *w1_p, const void *b1_p,
    const void *w2_p, const void *b2_p,
    const void *m0_p, const void *v0_p,
    const void *m1_p, const void *v1_p,
    const void *m2_p, const void *v2_p,
    const void *m3_p, const void *v3_p,
    const void *m4_p, const void *v4_p,
    const void *m5_p, const void *v5_p,
    int64_t steps_per_round, int64_t batch,
    double lr, double beta1, double beta2, double eps, double wd, void **trainer_out) {
    last_error.clear();
    try {
        torch::NoGradGuard no_grad;
        auto t = std::make_unique<CostateTrainer>();
        t->x_norm = borrow(x_norm_p);
        t->y_psi_norm = borrow(y_psi_norm_p);
        t->y_hold = borrow(y_hold_p);
        t->w0 = borrow(w0_p);
        t->b0 = borrow(b0_p);
        t->w1 = borrow(w1_p);
        t->b1 = borrow(b1_p);
        t->w2 = borrow(w2_p);
        t->b2 = borrow(b2_p);
        t->m0 = borrow(m0_p);
        t->v0 = borrow(v0_p);
        t->m1 = borrow(m1_p);
        t->v1 = borrow(v1_p);
        t->m2 = borrow(m2_p);
        t->v2 = borrow(v2_p);
        t->m3 = borrow(m3_p);
        t->v3 = borrow(v3_p);
        t->m4 = borrow(m4_p);
        t->v4 = borrow(v4_p);
        t->m5 = borrow(m5_p);
        t->v5 = borrow(v5_p);

        // The graph reads these through raw pointers, so a silent `.contiguous()` copy would
        // detach it from the caller's later in-place writes.
        for (const auto &[tensor, name] :
             {std::pair{&t->x_norm, "x_norm"}, {&t->y_psi_norm, "y_psi_norm"},
              {&t->y_hold, "y_hold"}, {&t->w0, "w0"}, {&t->b0, "b0"}, {&t->w1, "w1"},
              {&t->b1, "b1"}, {&t->w2, "w2"}, {&t->b2, "b2"}, {&t->m0, "m0"},
              {&t->v0, "v0"}, {&t->m1, "m1"}, {&t->v1, "v1"}, {&t->m2, "m2"},
              {&t->v2, "v2"}, {&t->m3, "m3"}, {&t->v3, "v3"}, {&t->m4, "m4"},
              {&t->v4, "v4"}, {&t->m5, "m5"}, {&t->v5, "v5"}}) {
            check_fp32_cuda(*tensor, name);
            TORCH_CHECK(tensor->is_contiguous(), name, " must be contiguous");
        }
        TORCH_CHECK(steps_per_round > 0 && batch > 0, "steps_per_round and batch must be positive");

        t->steps_per_round = steps_per_round;
        t->batch = batch;
        t->n_feat = t->x_norm.size(1);
        t->hidden = t->w0.size(0);
        t->grid = t->y_psi_norm.size(1);
        t->out_dim = 2 * t->grid;
        TORCH_CHECK(t->w0.size(1) == t->n_feat && t->w1.size(0) == t->hidden &&
                        t->w1.size(1) == t->hidden && t->w2.size(0) == t->out_dim &&
                        t->w2.size(1) == t->hidden,
                    "CostateNet parameter shape mismatch");
        TORCH_CHECK(t->y_hold.sizes() == t->y_psi_norm.sizes() &&
                        t->y_psi_norm.size(0) == t->x_norm.size(0),
                    "x_norm, y_psi_norm and y_hold must share their row count");

        const auto opts_f = t->x_norm.options();
        const auto opts_i32 = opts_f.dtype(torch::kInt32);
        const auto b = batch, h = t->hidden;
        t->idx_buf = at::zeros({steps_per_round, batch}, opts_f.dtype(torch::kInt64));
        t->x_b = at::empty({b, t->n_feat}, opts_f);
        t->y_psi_b = at::empty({b, t->grid}, opts_f);
        t->y_hold_b = at::empty({b, t->grid}, opts_f);
        t->h0_pre = at::empty({b, h}, opts_f);
        t->h0 = at::empty({b, h}, opts_f);
        t->h1_pre = at::empty({b, h}, opts_f);
        t->h1 = at::empty({b, h}, opts_f);
        t->out = at::empty({b, t->out_dim}, opts_f);
        t->d_out = at::empty({b, t->out_dim}, opts_f);
        t->d_h1 = at::empty({b, h}, opts_f);
        t->d_h1_pre = at::empty({b, h}, opts_f);
        t->d_h0 = at::empty({b, h}, opts_f);
        t->d_h0_pre = at::empty({b, h}, opts_f);
        t->g_w0 = at::empty_like(t->w0);
        t->g_b0 = at::empty_like(t->b0);
        t->g_w1 = at::empty_like(t->w1);
        t->g_b1 = at::empty_like(t->b1);
        t->g_w2 = at::empty_like(t->w2);
        t->g_b2 = at::empty_like(t->b2);
        t->d_loss = at::zeros({1}, opts_f);
        t->d_step_local = at::zeros({1}, opts_i32);
        t->d_adam_step = at::zeros({1}, opts_i32);
        t->w0_t = t->w0.t();
        t->w1_t = t->w1.t();
        t->w2_t = t->w2.t();
        t->d_out_t = t->d_out.t();
        t->d_h1_pre_t = t->d_h1_pre.t();
        t->d_h0_pre_t = t->d_h0_pre.t();
        t->lr = static_cast<float>(lr);
        t->beta1 = static_cast<float>(beta1);
        t->beta2 = static_cast<float>(beta2);
        t->eps = static_cast<float>(eps);
        t->wd = static_cast<float>(wd);
        *trainer_out = static_cast<void *>(t.release());
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
    } catch (...) {
        last_error = "unknown C++ exception";
    }
    return -1;
}

// Runs one round: `idx` ([steps_per_round, batch] int64) selects each step's rows; Adam's step
// counter starts at `adam_step_start`. Writes the round's final-step MSE to `final_loss_out`.
int fk_costate_trainer_round_cpp(void *trainer, const void *idx_p, int64_t adam_step_start,
                                 double *final_loss_out) {
    last_error.clear();
    try {
        torch::NoGradGuard no_grad;
        auto *t = static_cast<CostateTrainer *>(trainer);
        t->round(borrow(idx_p), adam_step_start);
        if (final_loss_out != nullptr) {
            *final_loss_out = static_cast<double>(t->d_loss.item<float>());
        }
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
    } catch (...) {
        last_error = "unknown C++ exception";
    }
    return -1;
}

void fk_costate_trainer_free_cpp(void *trainer) {
    delete static_cast<CostateTrainer *>(trainer);
}

int fk_costate_bellman_trainer_new_cpp(
    const void *x_cur_norm_p, const void *x_nxt_norm_p,
    const void *sigma_next_p, const void *shadow_long_p, const void *shadow_short_p,
    const void *drift_p, const void *next_ok_p, const void *c1_p, const void *c32_p,
    const void *reward_p, const void *kappa_p, const void *borrow_p,
    const void *sigma_cur_p, const void *w_cap_p,
    const void *w0_p, const void *b0_p,
    const void *w1_p, const void *b1_p,
    const void *w2_p, const void *b2_p,
    const void *m0_p, const void *v0_p,
    const void *m1_p, const void *v1_p,
    const void *m2_p, const void *v2_p,
    const void *m3_p, const void *v3_p,
    const void *m4_p, const void *v4_p,
    const void *m5_p, const void *v5_p,
    int64_t grid, double w_max, double psi_unit,
    int64_t steps_per_round, int64_t batch,
    double lr, double beta1, double beta2, double eps, double wd, void **trainer_out) {
    last_error.clear();
    try {
        torch::NoGradGuard no_grad;
        auto t = std::make_unique<CostateBellmanTrainer>();
        t->x_cur_norm = borrow(x_cur_norm_p);
        t->x_nxt_norm = borrow(x_nxt_norm_p);
        t->sigma_next = borrow(sigma_next_p);
        t->shadow_long = borrow(shadow_long_p);
        t->shadow_short = borrow(shadow_short_p);
        t->drift = borrow(drift_p);
        t->next_ok = borrow(next_ok_p).to(torch::kUInt8).contiguous();
        t->c1 = borrow(c1_p);
        t->c32 = borrow(c32_p);
        t->reward = borrow(reward_p);
        t->kappa = borrow(kappa_p);
        t->borrow = borrow(borrow_p);
        t->sigma_cur = borrow(sigma_cur_p);
        t->w_cap = borrow(w_cap_p);
        t->w0 = borrow(w0_p);
        t->b0 = borrow(b0_p);
        t->w1 = borrow(w1_p);
        t->b1 = borrow(b1_p);
        t->w2 = borrow(w2_p);
        t->b2 = borrow(b2_p);
        t->m0 = borrow(m0_p);
        t->v0 = borrow(v0_p);
        t->m1 = borrow(m1_p);
        t->v1 = borrow(v1_p);
        t->m2 = borrow(m2_p);
        t->v2 = borrow(v2_p);
        t->m3 = borrow(m3_p);
        t->v3 = borrow(v3_p);
        t->m4 = borrow(m4_p);
        t->v4 = borrow(v4_p);
        t->m5 = borrow(m5_p);
        t->v5 = borrow(v5_p);

        for (const auto &[tensor, name] :
             {std::pair{&t->x_cur_norm, "x_cur_norm"}, {&t->x_nxt_norm, "x_nxt_norm"},
              {&t->sigma_next, "sigma_next"}, {&t->shadow_long, "shadow_long"},
              {&t->shadow_short, "shadow_short"}, {&t->drift, "drift"},
              {&t->c1, "c1"}, {&t->c32, "c32"}, {&t->reward, "reward"},
              {&t->kappa, "kappa"}, {&t->borrow, "borrow"}, {&t->sigma_cur, "sigma_cur"},
              {&t->w_cap, "w_cap"},
              {&t->w0, "w0"}, {&t->b0, "b0"}, {&t->w1, "w1"},
              {&t->b1, "b1"}, {&t->w2, "w2"}, {&t->b2, "b2"}, {&t->m0, "m0"},
              {&t->v0, "v0"}, {&t->m1, "m1"}, {&t->v1, "v1"}, {&t->m2, "m2"},
              {&t->v2, "v2"}, {&t->m3, "m3"}, {&t->v3, "v3"}, {&t->m4, "m4"},
              {&t->v4, "v4"}, {&t->m5, "m5"}, {&t->v5, "v5"}}) {
            check_fp32_cuda(*tensor, name);
        }
        TORCH_CHECK(t->next_ok.is_cuda() && t->next_ok.is_contiguous(), "next_ok must be contiguous CUDA");
        TORCH_CHECK(steps_per_round > 0 && batch > 0 && grid >= 2,
                    "steps_per_round, batch and grid must be positive");
        const int64_t total_m = t->x_cur_norm.size(0);
        TORCH_CHECK(t->x_nxt_norm.sizes() == t->x_cur_norm.sizes(),
                    "x_cur_norm and x_nxt_norm shape mismatch");
        for (const auto *v : {&t->sigma_next, &t->shadow_long, &t->shadow_short, &t->drift,
                              &t->next_ok, &t->c1, &t->c32, &t->reward, &t->kappa, &t->borrow,
                              &t->sigma_cur, &t->w_cap}) {
            TORCH_CHECK(v->dim() == 1 && v->size(0) == total_m,
                        "panel vector length must equal x_cur_norm rows");
        }

        t->steps_per_round = steps_per_round;
        t->batch = batch;
        t->round_rows = steps_per_round * batch;
        t->tgt_chunk = std::min(t->round_rows, CostateBellmanTrainer::kTgtChunkMax);
        t->n_feat = t->x_cur_norm.size(1);
        t->hidden = t->w0.size(0);
        t->grid = grid;
        t->out_dim = 2 * grid;
        t->w_max = static_cast<float>(w_max);
        t->psi_unit = static_cast<float>(psi_unit);
        TORCH_CHECK(t->w0.size(1) == t->n_feat && t->w1.size(0) == t->hidden &&
                        t->w1.size(1) == t->hidden && t->w2.size(0) == t->out_dim &&
                        t->w2.size(1) == t->hidden,
                    "CostateNet parameter shape mismatch");

        const auto opts_f = t->x_cur_norm.options();
        const auto opts_i32 = opts_f.dtype(torch::kInt32);
        const auto b = batch, h = t->hidden, tc = t->tgt_chunk, rr = t->round_rows;
        t->idx_buf = at::zeros({steps_per_round, batch}, opts_f.dtype(torch::kInt64));
        t->tgt_x = at::empty({tc, t->n_feat}, opts_f);
        t->tgt_h0 = at::empty({tc, h}, opts_f);
        t->tgt_h1 = at::empty({tc, h}, opts_f);
        t->tgt_out = at::empty({tc, t->out_dim}, opts_f);
        t->y_psi_round = at::empty({rr, grid}, opts_f);
        t->y_hold_round = at::empty({rr, grid}, opts_f);

        t->x_b = at::empty({b, t->n_feat}, opts_f);
        t->h0_pre = at::empty({b, h}, opts_f);
        t->h0 = at::empty({b, h}, opts_f);
        t->h1_pre = at::empty({b, h}, opts_f);
        t->h1 = at::empty({b, h}, opts_f);
        t->out = at::empty({b, t->out_dim}, opts_f);
        t->d_out = at::empty({b, t->out_dim}, opts_f);
        t->d_h1 = at::empty({b, h}, opts_f);
        t->d_h1_pre = at::empty({b, h}, opts_f);
        t->d_h0 = at::empty({b, h}, opts_f);
        t->d_h0_pre = at::empty({b, h}, opts_f);
        t->g_w0 = at::empty_like(t->w0);
        t->g_b0 = at::empty_like(t->b0);
        t->g_w1 = at::empty_like(t->w1);
        t->g_b1 = at::empty_like(t->b1);
        t->g_w2 = at::empty_like(t->w2);
        t->g_b2 = at::empty_like(t->b2);
        t->d_loss = at::zeros({1}, opts_f);
        t->d_adam_step = at::zeros({1}, opts_i32);
        t->w0_t = t->w0.t();
        t->w1_t = t->w1.t();
        t->w2_t = t->w2.t();
        t->d_out_t = t->d_out.t();
        t->d_h1_pre_t = t->d_h1_pre.t();
        t->d_h0_pre_t = t->d_h0_pre.t();
        t->lr = static_cast<float>(lr);
        t->beta1 = static_cast<float>(beta1);
        t->beta2 = static_cast<float>(beta2);
        t->eps = static_cast<float>(eps);
        t->wd = static_cast<float>(wd);
        *trainer_out = static_cast<void *>(t.release());
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
    } catch (...) {
        last_error = "unknown C++ exception";
    }
    return -1;
}

int fk_costate_bellman_trainer_round_cpp(void *trainer, const void *idx_p,
                                         int64_t adam_step_start, int64_t sync_loss,
                                         double *final_loss_out) {
    last_error.clear();
    try {
        torch::NoGradGuard no_grad;
        auto *t = static_cast<CostateBellmanTrainer *>(trainer);
        t->round(borrow(idx_p), adam_step_start);
        if (sync_loss != 0 && final_loss_out != nullptr) {
            *final_loss_out = static_cast<double>(t->d_loss.item<float>());
        }
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
    } catch (...) {
        last_error = "unknown C++ exception";
    }
    return -1;
}

void fk_costate_bellman_trainer_free_cpp(void *trainer) {
    delete static_cast<CostateBellmanTrainer *>(trainer);
}

int fk_res_costate_bellman_trainer_new_cpp(
    const void *x_cur_norm_p, const void *x_nxt_norm_p,
    const void *r_nxt_p, const void *kap_nxt_p, const void *bor_nxt_p,
    const void *scale_nxt_p, const void *drift_p, const void *next_ok_p,
    const void *c1_nxt_p, const void *c32_nxt_p, const void *scale_cur_p,
    const void *w_cap_p,
    const void *w0_p, const void *b0_p,
    const void *w1_p, const void *b1_p,
    const void *w2_p, const void *b2_p,
    const void *m0_p, const void *v0_p,
    const void *m1_p, const void *v1_p,
    const void *m2_p, const void *v2_p,
    const void *m3_p, const void *v3_p,
    const void *m4_p, const void *v4_p,
    const void *m5_p, const void *v5_p,
    int64_t grid, double w_max,
    int64_t steps_per_round, int64_t batch,
    double lr, double beta1, double beta2, double eps, double wd, void **trainer_out) {
    last_error.clear();
    try {
        torch::NoGradGuard no_grad;
        auto t = std::make_unique<ResCostateBellmanTrainer>();
        t->x_cur_norm = borrow(x_cur_norm_p);
        t->x_nxt_norm = borrow(x_nxt_norm_p);
        t->r_nxt = borrow(r_nxt_p);
        t->kap_nxt = borrow(kap_nxt_p);
        t->bor_nxt = borrow(bor_nxt_p);
        t->scale_nxt = borrow(scale_nxt_p);
        t->drift = borrow(drift_p);
        t->next_ok = borrow(next_ok_p);
        t->c1_nxt = borrow(c1_nxt_p);
        t->c32_nxt = borrow(c32_nxt_p);
        t->scale_cur = borrow(scale_cur_p);
        t->w_cap = borrow(w_cap_p);
        t->w0 = borrow(w0_p); t->b0 = borrow(b0_p);
        t->w1 = borrow(w1_p); t->b1 = borrow(b1_p);
        t->w2 = borrow(w2_p); t->b2 = borrow(b2_p);
        t->m0 = borrow(m0_p); t->v0 = borrow(v0_p);
        t->m1 = borrow(m1_p); t->v1 = borrow(v1_p);
        t->m2 = borrow(m2_p); t->v2 = borrow(v2_p);
        t->m3 = borrow(m3_p); t->v3 = borrow(v3_p);
        t->m4 = borrow(m4_p); t->v4 = borrow(v4_p);
        t->m5 = borrow(m5_p); t->v5 = borrow(v5_p);
        for (const auto &[tensor, name] :
             {std::pair{&t->x_cur_norm, "x_cur_norm"}, {&t->x_nxt_norm, "x_nxt_norm"},
              {&t->r_nxt, "r_nxt"}, {&t->kap_nxt, "kap_nxt"}, {&t->bor_nxt, "bor_nxt"},
              {&t->scale_nxt, "scale_nxt"}, {&t->drift, "drift"},
              {&t->c1_nxt, "c1_nxt"}, {&t->c32_nxt, "c32_nxt"},
              {&t->scale_cur, "scale_cur"}, {&t->w_cap, "w_cap"},
              {&t->w0, "w0"}, {&t->b0, "b0"}, {&t->w1, "w1"},
              {&t->b1, "b1"}, {&t->w2, "w2"}, {&t->b2, "b2"}, {&t->m0, "m0"},
              {&t->v0, "v0"}, {&t->m1, "m1"}, {&t->v1, "v1"}, {&t->m2, "m2"},
              {&t->v2, "v2"}, {&t->m3, "m3"}, {&t->v3, "v3"}, {&t->m4, "m4"},
              {&t->v4, "v4"}, {&t->m5, "m5"}, {&t->v5, "v5"}}) {
            check_fp32_cuda(*tensor, name);
        }
        TORCH_CHECK(t->next_ok.is_cuda() && t->next_ok.is_contiguous(), "next_ok must be contiguous CUDA");
        TORCH_CHECK(steps_per_round > 0 && batch > 0 && grid >= 3 && (grid & 1) == 1,
                    "steps_per_round, batch must be positive and grid odd >= 3");
        const int64_t total_m = t->x_cur_norm.size(0);
        TORCH_CHECK(t->x_nxt_norm.sizes() == t->x_cur_norm.sizes(), "x shape mismatch");
        for (const auto *v : {&t->r_nxt, &t->kap_nxt, &t->bor_nxt, &t->scale_nxt, &t->drift,
                              &t->next_ok, &t->c1_nxt, &t->c32_nxt, &t->scale_cur, &t->w_cap}) {
            TORCH_CHECK(v->dim() == 1 && v->size(0) == total_m, "panel vector length mismatch");
        }
        t->steps_per_round = steps_per_round;
        t->batch = batch;
        t->round_rows = steps_per_round * batch;
        t->tgt_chunk = std::min(t->round_rows, ResCostateBellmanTrainer::kTgtChunkMax);
        t->n_feat = t->x_cur_norm.size(1);
        t->hidden = t->w0.size(0);
        t->grid = grid;
        t->w_max = static_cast<float>(w_max);
        TORCH_CHECK(t->w0.size(1) == t->n_feat && t->w1.size(0) == t->hidden &&
                        t->w1.size(1) == t->hidden && t->w2.size(0) == t->grid &&
                        t->w2.size(1) == t->hidden,
                    "ResCostateNet parameter shape mismatch");

        const auto opts_f = t->x_cur_norm.options();
        const auto opts_i32 = opts_f.dtype(torch::kInt32);
        const auto b = batch, h = t->hidden, tc = t->tgt_chunk, rr = t->round_rows;
        t->idx_buf = at::zeros({steps_per_round, batch}, opts_f.dtype(torch::kInt64));
        t->tgt_x = at::empty({tc, t->n_feat}, opts_f);
        t->tgt_h0 = at::empty({tc, h}, opts_f);
        t->tgt_h1 = at::empty({tc, h}, opts_f);
        t->tgt_out = at::empty({tc, grid}, opts_f);
        t->y_cont_round = at::empty({rr, grid}, opts_f);

        t->x_b = at::empty({b, t->n_feat}, opts_f);
        t->h0_pre = at::empty({b, h}, opts_f);
        t->h0 = at::empty({b, h}, opts_f);
        t->h1_pre = at::empty({b, h}, opts_f);
        t->h1 = at::empty({b, h}, opts_f);
        t->out = at::empty({b, grid}, opts_f);
        t->d_out = at::empty({b, grid}, opts_f);
        t->d_h1 = at::empty({b, h}, opts_f);
        t->d_h1_pre = at::empty({b, h}, opts_f);
        t->d_h0 = at::empty({b, h}, opts_f);
        t->d_h0_pre = at::empty({b, h}, opts_f);
        t->g_w0 = at::empty_like(t->w0);
        t->g_b0 = at::empty_like(t->b0);
        t->g_w1 = at::empty_like(t->w1);
        t->g_b1 = at::empty_like(t->b1);
        t->g_w2 = at::empty_like(t->w2);
        t->g_b2 = at::empty_like(t->b2);
        t->d_loss = at::zeros({1}, opts_f);
        t->d_adam_step = at::zeros({1}, opts_i32);
        t->w0_t = t->w0.t();
        t->w1_t = t->w1.t();
        t->w2_t = t->w2.t();
        t->d_out_t = t->d_out.t();
        t->d_h1_pre_t = t->d_h1_pre.t();
        t->d_h0_pre_t = t->d_h0_pre.t();
        t->lr = static_cast<float>(lr);
        t->beta1 = static_cast<float>(beta1);
        t->beta2 = static_cast<float>(beta2);
        t->eps = static_cast<float>(eps);
        t->wd = static_cast<float>(wd);
        *trainer_out = static_cast<void *>(t.release());
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
    } catch (...) {
        last_error = "unknown C++ exception";
    }
    return -1;
}

int fk_res_costate_bellman_trainer_round_cpp(void *trainer, const void *idx_p,
                                             int64_t adam_step_start, int64_t sync_loss,
                                             double *final_loss_out) {
    last_error.clear();
    try {
        torch::NoGradGuard no_grad;
        auto *t = static_cast<ResCostateBellmanTrainer *>(trainer);
        t->round(borrow(idx_p), adam_step_start);
        if (sync_loss != 0 && final_loss_out != nullptr) {
            *final_loss_out = static_cast<double>(t->d_loss.item<float>());
        }
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
    } catch (...) {
        last_error = "unknown C++ exception";
    }
    return -1;
}

void fk_res_costate_bellman_trainer_free_cpp(void *trainer) {
    delete static_cast<ResCostateBellmanTrainer *>(trainer);
}

int fk_os_costate_targets_tensors(
    const void *bar_psi_cont_p, const void *ret_res_p, const void *kap_p,
    const void *bor_p, const void *drift_p, const void *c1_p, const void *c32_p,
    const void *elig_p, double w_max, double w_cap, double beta, void **outputs) {
    last_error.clear();
    try {
        torch::NoGradGuard no_grad;
        const torch::Tensor bar_psi_cont = borrow(bar_psi_cont_p).contiguous();
        const torch::Tensor ret_res = borrow(ret_res_p).contiguous();
        const torch::Tensor kap = borrow(kap_p).contiguous();
        const torch::Tensor bor = borrow(bor_p).contiguous();
        const torch::Tensor drift = borrow(drift_p).contiguous();
        const torch::Tensor c1 = borrow(c1_p).contiguous();
        const torch::Tensor c32 = borrow(c32_p).contiguous();
        const torch::Tensor elig = borrow(elig_p).to(torch::kUInt8).contiguous();

        check_fp32_cuda(bar_psi_cont, "bar_psi_cont");
        check_fp32_cuda(ret_res, "ret_res");
        check_fp32_cuda(kap, "kap");
        check_fp32_cuda(bor, "bor");
        check_fp32_cuda(drift, "drift");
        check_fp32_cuda(c1, "c1");
        check_fp32_cuda(c32, "c32");
        TORCH_CHECK(elig.is_cuda(), "elig must be on CUDA");
        TORCH_CHECK(bar_psi_cont.dim() == 3, "bar_psi_cont must be [T, N, G]");
        const int64_t t_days = bar_psi_cont.size(0);
        const int64_t n_stocks = bar_psi_cont.size(1);
        const int64_t grid = bar_psi_cont.size(2);
        auto check_tn = [&](const torch::Tensor &t, const char *name) {
            TORCH_CHECK(t.dim() == 2 && t.size(0) == t_days && t.size(1) == n_stocks,
                        name, " must have shape [T, N]");
        };
        check_tn(ret_res, "ret_res");
        check_tn(kap, "kap");
        check_tn(bor, "bor");
        check_tn(drift, "drift");
        check_tn(c1, "c1");
        check_tn(c32, "c32");
        check_tn(elig, "elig");

        c10::cuda::CUDAGuard device_guard(bar_psi_cont.device());
        torch::Tensor y_ret = at::empty({t_days, n_stocks, grid}, bar_psi_cont.options());
        torch::Tensor y_kcont = at::empty({t_days, n_stocks, grid}, bar_psi_cont.options());
        torch::Tensor d_hold = at::empty({t_days, n_stocks, grid}, bar_psi_cont.options());

        check_launch(
            fk_os_costate_targets(
                bar_psi_cont.const_data_ptr<float>(), ret_res.const_data_ptr<float>(),
                kap.const_data_ptr<float>(), bor.const_data_ptr<float>(),
                drift.const_data_ptr<float>(), c1.const_data_ptr<float>(),
                c32.const_data_ptr<float>(), elig.const_data_ptr<uint8_t>(),
                y_ret.mutable_data_ptr<float>(), y_kcont.mutable_data_ptr<float>(),
                d_hold.mutable_data_ptr<float>(), t_days, n_stocks, static_cast<int>(grid),
                static_cast<float>(w_max), static_cast<float>(w_cap), static_cast<float>(beta),
                current_stream(bar_psi_cont)),
            "os_costate_targets");

        outputs[0] = static_cast<void *>(new torch::Tensor(std::move(y_ret)));
        outputs[1] = static_cast<void *>(new torch::Tensor(std::move(y_kcont)));
        outputs[2] = static_cast<void *>(new torch::Tensor(std::move(d_hold)));
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
    } catch (...) {
        last_error = "unknown C++ exception";
    }
    return -1;
}
}
