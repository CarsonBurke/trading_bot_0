//! Span-JEPA objective for the Level-1 `Bar5mNet` 5-minute encoder (`--l1-objective`).
//!
//! Port of the LeJEPA + span recipe (parameter-golf `latent_jepa`, trading-bot `lewm_span.rs`)
//! to causal forecasting:
//!
//! * **Context encoder** = the unchanged causal `Bar5mNet` trunk. The context latent at bar `t`,
//!   `h_t`, depends only on bars `<= t`; it is what the NTP/MTP heads (and through them L2) read.
//! * **Span encoder `D`** = separate weights: one bidirectional pre-norm block over the *raw* bars
//!   `t+1 .. t+K` (calendar channels removed and pad keys masked, so time of day is not handed to the
//!   target; rolling features restart at the span start, so no context bar enters it), learned
//!   positions, masked mean over the `K` real bars, LeWM projector `Linear -> BatchNorm -> GELU ->
//!   Linear`. The volume channels still carry the intraday U-shape, exactly as NTP's `w_vol` target does.
//! * **Predictor** = `MLP(z_ctx(h_t) + len_emb[K])` with the LeWM projector on `h_t`. Deviation from
//!   the prior span code: that predictor also read the *future endpoint* latent `e_{t+K}`. Here the
//!   context encoder is causal, so `h_{t+K}` contains the whole span (a direct shortcut), and at
//!   inference there is no future endpoint anyway; the predictor therefore forecasts the span
//!   summary from the context alone.
//! * **Loss** (prior recipe weights): `0.5 * MSE(pred, z_span) + 2.0 * SIGReg(z_span)
//!   + 0.09 * SIGReg(z_ctx)`. Both sides attached; no stop-gradient and no EMA teacher (LeJEPA:
//!   SIGReg alone prevents collapse).
//! * `K` is drawn uniformly per anchor from `{1, 4, 16, 64, end-of-day}`; anchors are uniform over the
//!   78 context positions; every target bar is `< max_g_excl`, so the walk-forward purge holds.
//!
//! L2 consumes eight scalars computed from the NTP/MTP/vol heads, not raw trunk latents. Under
//! `span-jepa` the heads are therefore trained as an online probe on `h.detach()` (they can not
//! shape the trunk) with their own gradient-clipping group, then refit on the frozen final trunk
//! (`refit_probe`, `--l1-probe-steps`) so they do not lag it; under `both` they train jointly.

use super::*;
use crate::torch::lejepa::sigreg::sigreg_loss;

/// Level-1 pretraining objective.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum L1Objective {
    /// Next-token + multi-token prediction (champion path, bit-identical).
    Ntp,
    /// Span-JEPA trains the trunk; NTP/MTP heads are a detached online probe.
    SpanJepa,
    /// NTP/MTP loss plus `--jepa-weight` x span-JEPA loss, both shaping the trunk.
    Both,
}

/// Span-length categories; `0` encodes "to the end of the anchor's trading day".
pub const SPAN_KS: [usize; 5] = [1, 4, 16, 64, 0];
const N_SPAN_K: i64 = SPAN_KS.len() as i64;
/// Longest possible span: 64 bars, or end of day from the first bar (77 bars).
pub const L_SPAN: usize = BARS_PER_DAY_5M;
/// Span-encoder input: obs `0..8`, `spy_r`, `spy_s`, and the three rolling 4-bar features
/// recomputed inside the span. Calendar channels (`sin`, `cos`, open flag) are excluded.
pub const N_SPAN_IN: usize = 13;
const PROJ_HIDDEN: i64 = 512;
const SPAN_MSE_W: f64 = 0.5;
const SPAN_SIGREG_W: f64 = 2.0;
const CTX_SIGREG_W: f64 = 0.09;
const SPAN_DRAW_SEED: u64 = 0x5EA5_5A3F_0000_0001;

/// Names of the `Bar5mNet` NTP/MTP/vol head parameters (everything else in `Bar5mNet` is trunk).
fn is_head_var(name: &str) -> bool {
    name.starts_with("ntp_head") || name.starts_with("mtp_fc1_") || name.starts_with("mtp_head_") || name.starts_with("mtp_vol")
}

fn is_trunk_var(name: &str) -> bool {
    !is_head_var(name) && !name.starts_with("span_jepa")
}

/// Fill `k` raw bars `g_first .. g_first + k` into `out` (`[L_SPAN, N_SPAN_IN]`, rows `>= k` zeroed).
/// Mirrors `extract_5m_window`'s missing-bar encoding and its end-bar validity requirement, but the
/// rolling features restart at `g_first` so no bar `< g_first` can influence the target.
pub(super) fn extract_span(cache: &Pit5mCache, j: usize, g_first: usize, k: usize, out: &mut [f32]) -> bool {
    debug_assert!(k >= 1 && k <= L_SPAN && out.len() == L_SPAN * N_SPAN_IN);
    let g_last = g_first + k - 1;
    let Some(end_bi) = cache.bar_idx(j, g_last) else {
        return false;
    };
    if cache.valid_mask[end_bi] == 0 || cache.close_px[end_bi] <= 0.0 {
        return false;
    }
    out.fill(0.0);
    let mut r4 = [0.0f32; 4];
    let mut s4 = [0.0f32; 4];
    let mut w4 = [0.0f32; 4];
    for i in 0..k {
        let g = g_first + i;
        let dst = i * N_SPAN_IN;
        if let Some(bi) = cache.bar_idx(j, g) {
            let src = bi * N_BAR_OBS;
            for c in 0..N_BAR_OBS {
                out[dst + c] = bf16_to_f32(cache.obs_bf16[src + c]);
            }
        } else {
            out[dst + 5] = -4.0;
            out[dst + 7] = -4.0;
        }
        out[dst + 8] = cache.spy_r[g];
        out[dst + 9] = cache.spy_s[g];
        r4[i & 3] = out[dst + 1];
        s4[i & 3] = out[dst + 2];
        w4[i & 3] = out[dst + 5];
        let n = (i + 1).min(4);
        let nf = n as f32;
        out[dst + 10] = (r4.iter().take(n).sum::<f32>() / nf.sqrt()).clamp(-6.0, 6.0);
        out[dst + 11] = (s4.iter().take(n).sum::<f32>() / nf - 1.0).clamp(-4.0, 6.0);
        out[dst + 12] = (w4.iter().take(n).sum::<f32>() / nf).clamp(-6.0, 6.0);
    }
    true
}

/// Span length for category `kc` at anchor bar `g_a` (`0` = no bar left in the day).
#[inline]
fn span_len(kc: usize, g_a: usize) -> usize {
    match SPAN_KS[kc] {
        0 => BARS_PER_DAY_5M - 1 - g_a % BARS_PER_DAY_5M,
        k => k,
    }
}

pub(super) struct SpanBatch {
    x: Tensor,       // [S, L_SPAN, N_SPAN_IN]
    len: Tensor,     // [S] i64, real bars per span
    kcat: Tensor,    // [S] i64, index into SPAN_KS
    ctx_row: Tensor, // [S] i64, flat `b * L_5M_CTX + t` into the context latents
}

/// Draw `anchors` (anchor, K) pairs per context row. `ends[b] = (j, g_end)` is row `b`'s window end.
/// Every target bar is `< max_g_excl`. Uses its own RNG stream, so the NTP sampler is untouched.
pub(super) fn sample_spans(
    cache: &Pit5mCache,
    ends: &[(usize, usize)],
    max_g_excl: usize,
    anchors: usize,
    seed: u64,
    dev: Device,
) -> Option<SpanBatch> {
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed ^ SPAN_DRAW_SEED);
    let cap = ends.len() * anchors;
    let mut x = vec![0.0f32; cap * L_SPAN * N_SPAN_IN];
    let (mut len, mut kcat, mut ctx_row) = (Vec::with_capacity(cap), Vec::with_capacity(cap), Vec::with_capacity(cap));
    for (b, &(j, g_end)) in ends.iter().enumerate() {
        let g_start = g_end + 1 - L_5M_CTX;
        for _ in 0..anchors {
            let kc = rng.random_range(0..SPAN_KS.len());
            for _try in 0..8 {
                let t = rng.random_range(0..L_5M_CTX);
                let g_a = g_start + t;
                let k = span_len(kc, g_a);
                if k == 0 || g_a + k >= max_g_excl {
                    continue;
                }
                let s = len.len();
                if !extract_span(cache, j, g_a + 1, k, &mut x[s * L_SPAN * N_SPAN_IN..(s + 1) * L_SPAN * N_SPAN_IN]) {
                    continue;
                }
                len.push(k as i64);
                kcat.push(kc as i64);
                ctx_row.push((b * L_5M_CTX + t) as i64);
                break;
            }
        }
    }
    let s = len.len();
    if s < 8 {
        return None;
    }
    Some(SpanBatch {
        x: Tensor::from_slice(&x[..s * L_SPAN * N_SPAN_IN])
            .reshape([s as i64, L_SPAN as i64, N_SPAN_IN as i64])
            .to_device(dev),
        len: Tensor::from_slice(&len).to_device(dev),
        kcat: Tensor::from_slice(&kcat).to_device(dev),
        ctx_row: Tensor::from_slice(&ctx_row).to_device(dev),
    })
}

/// LeWM projector: `Linear -> BatchNorm1d -> GELU -> Linear` (FP32).
struct Projector {
    fc1: nn::Linear,
    bn: nn::BatchNorm,
    fc2: nn::Linear,
}

impl Projector {
    fn new(p: &nn::Path, d_in: i64, z: i64) -> Self {
        Self {
            fc1: nn::linear(p / "fc1", d_in, PROJ_HIDDEN, Default::default()),
            bn: nn::batch_norm1d(p / "bn", PROJ_HIDDEN, Default::default()),
            fc2: nn::linear(p / "fc2", PROJ_HIDDEN, z, Default::default()),
        }
    }
    fn forward(&self, x: &Tensor, train: bool) -> Tensor {
        let h = x.to_kind(Kind::Float).apply(&self.fc1).apply_t(&self.bn, train).gelu("none");
        h.apply(&self.fc2)
    }
}

/// Bidirectional pre-norm block for the span encoder (learned positions, no RoPE, no causal mask).
struct SpanBlock {
    n1: RmsNorm,
    qkv: nn::Linear,
    o: nn::Linear,
    n2: RmsNorm,
    ffn: SwiGlu,
    n_heads: i64,
    d_head: i64,
    drop: f64,
}

impl SpanBlock {
    fn new(p: &nn::Path, d: i64, n_heads: i64, drop: f64) -> Self {
        let cfg = nn::LinearConfig { bias: false, ..Default::default() };
        Self {
            n1: RmsNorm::new(&(p / "n1"), d),
            qkv: nn::linear(p / "qkv", d, 3 * d, cfg),
            o: nn::linear(p / "o", d, d, cfg),
            n2: RmsNorm::new(&(p / "n2"), d),
            ffn: SwiGlu::new(&(p / "ffn"), d, 4 * d, drop),
            n_heads,
            d_head: d / n_heads,
            drop,
        }
    }
    /// `keys` (`[S, 1, 1, L]` bool): which slots may be attended (the span's real bars).
    fn forward(&self, x: &Tensor, keys: &Tensor, train: bool) -> Tensor {
        let sz = x.size();
        let (b, l, d) = (sz[0], sz[1], sz[2]);
        let qkv = linear_cast(&self.n1.forward(x), &self.qkv).reshape([b, l, 3, self.n_heads, self.d_head]);
        let q = qkv.select(2, 0).permute([0, 2, 1, 3]);
        let k = qkv.select(2, 1).permute([0, 2, 1, 3]);
        let v = qkv.select(2, 2).permute([0, 2, 1, 3]);
        let ctx = Tensor::scaled_dot_product_attention::<&Tensor>(
            &q, &k, &v, Some(keys), if train { self.drop } else { 0.0 }, false, None, false,
        )
        .permute([0, 2, 1, 3])
        .reshape([b, l, d]);
        let x1 = x + linear_cast(&ctx, &self.o).dropout(self.drop, train);
        &x1 + self.ffn.forward(&self.n2.forward(&x1), train).dropout(self.drop, train)
    }
}

#[derive(Default)]
struct Accum {
    mse: f64,
    sig_span: f64,
    sig_ctx: f64,
    n: usize,
}

pub struct SpanJepa {
    objective: L1Objective,
    weight: f64,
    anchors: usize,
    span_in: nn::Linear,
    span_pos: Tensor, // [L_SPAN, D]
    span_pad: Tensor, // [D]
    span_block: SpanBlock,
    span_norm: RmsNorm,
    proj_span: Projector,
    proj_ctx: Projector,
    len_emb: Tensor, // [N_SPAN_K, Z]
    pred1: nn::Linear,
    pred_norm: nn::LayerNorm,
    pred2: nn::Linear,
    acc: std::cell::RefCell<Accum>,
}

impl SpanJepa {
    /// Build under `p` (use `vs1.root() / "span_jepa"`, created after `Bar5mNet` so its init is unchanged).
    pub fn new(p: &nn::Path, objective: L1Objective, weight: f64, anchors: usize, d: i64, n_heads: i64, drop: f64) -> Self {
        assert!(objective != L1Objective::Ntp, "SpanJepa is only built for span objectives");
        let z = d;
        Self {
            objective,
            weight,
            anchors,
            span_in: nn::linear(p / "span_in", N_SPAN_IN as i64, d, Default::default()),
            span_pos: p.var("span_pos", &[L_SPAN as i64, d], nn::Init::Randn { mean: 0.0, stdev: 0.02 }),
            span_pad: p.var("span_pad", &[d], nn::Init::Randn { mean: 0.0, stdev: 0.02 }),
            span_block: SpanBlock::new(&(p / "span_blk"), d, n_heads, drop),
            span_norm: RmsNorm::new(&(p / "span_norm"), d),
            proj_span: Projector::new(&(p / "proj_span"), d, z),
            proj_ctx: Projector::new(&(p / "proj_ctx"), d, z),
            len_emb: p.var("len_emb", &[N_SPAN_K, z], nn::Init::Randn { mean: 0.0, stdev: 1.0 }),
            pred1: nn::linear(p / "pred1", z, PROJ_HIDDEN, Default::default()),
            pred_norm: nn::layer_norm(p / "pred_norm", vec![PROJ_HIDDEN], Default::default()),
            pred2: nn::linear(p / "pred2", PROJ_HIDDEN, z, Default::default()),
            acc: Default::default(),
        }
    }

    /// Span summaries `[S, D]` (FP32): masked mean over the real bars of each span.
    fn encode_span(&self, x: &Tensor, len: &Tensor, train: bool) -> Tensor {
        let comp_kind = if x.device().is_cuda() { Kind::BFloat16 } else { Kind::Float };
        let l = x.size()[1];
        let real = Tensor::arange(l, (Kind::Int64, x.device())).unsqueeze(0).lt_tensor(&len.unsqueeze(1)); // [S, L]
        let tok = linear_cast(&x.to_kind(comp_kind), &self.span_in);
        let pad = self.span_pad.to_kind(comp_kind).view([1, 1, -1]);
        let tok = tok.where_self(&real.unsqueeze(-1), &pad) + self.span_pos.to_kind(comp_kind).unsqueeze(0);
        let keys = real.view([real.size()[0], 1, 1, l]);
        let h = self.span_norm.forward(&self.span_block.forward(&tok, &keys, train)).to_kind(Kind::Float);
        let m = real.to_kind(Kind::Float).unsqueeze(-1);
        (h * &m).sum_dim_intlist([1i64].as_slice(), false, Kind::Float) / m.sum_dim_intlist([1i64].as_slice(), false, Kind::Float)
    }

    /// Predict each span's projected summary from the projected causal context latent.
    fn predict(&self, z_ctx: &Tensor, kcat: &Tensor) -> Tensor {
        let x = z_ctx + self.len_emb.index_select(0, kcat);
        x.apply(&self.pred1).apply(&self.pred_norm).gelu("none").apply(&self.pred2)
    }

    /// Context-side projected latents at the span anchors, `[S, Z]`.
    fn context_embedding(&self, h: &Tensor, ctx_row: &Tensor, train: bool) -> Tensor {
        let d = h.size()[2];
        self.proj_ctx.forward(&h.reshape([-1, d]).index_select(0, ctx_row), train)
    }

    /// Span-JEPA loss on context latents `h` (`[B, L_5M_CTX, D]`); returns `(loss, mse, sigreg_span, sigreg_ctx)`.
    pub(super) fn jepa_loss(&self, h: &Tensor, sb: &SpanBatch, train: bool) -> (Tensor, f64, f64, f64) {
        let z_ctx = self.context_embedding(h, &sb.ctx_row, train);
        let pred = self.predict(&z_ctx, &sb.kcat);
        let z_span = self.proj_span.forward(&self.encode_span(&sb.x, &sb.len, train), train);
        let mse = (&pred - &z_span).square().mean(Kind::Float);
        let sig_span = sigreg_loss(&z_span.unsqueeze(0));
        let sig_ctx = sigreg_loss(&z_ctx.unsqueeze(0));
        let loss = &mse * SPAN_MSE_W + &sig_span * SPAN_SIGREG_W + &sig_ctx * CTX_SIGREG_W;
        let f = |t: &Tensor| f64::try_from(t).unwrap_or(f64::NAN);
        (loss, f(&mse), f(&sig_span), f(&sig_ctx))
    }

    /// One L1 training loss for `span-jepa` / `both`; returns `(loss, ntp_nll, mtp_nll)` like `bar5m_loss`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn train_loss(
        &self,
        net: &Bar5mNet,
        vs: &nn::VarStore,
        batch: &Bar5mBatch,
        cache: &Pit5mCache,
        max_g_excl: usize,
        seed: u64,
        step: usize,
        steps: usize,
    ) -> (Tensor, f64, f64) {
        let h = net.encode(&batch.x, true);
        let probe_in = match self.objective {
            L1Objective::SpanJepa => h.detach(),
            _ => h.shallow_clone(),
        };
        let (l_sup, nv, mv) = bar5m_loss(&net.heads(&probe_in, true), &batch.y_ntp, &batch.y_mtp, &batch.y_rv, &batch.m_rv);
        let Some(sb) = sample_spans(cache, &batch.ends, max_g_excl, self.anchors, seed, h.device()) else {
            return (l_sup, nv, mv);
        };
        let (l_j, mse, ss, sc) = self.jepa_loss(&h, &sb, true);
        let l_j = l_j * self.weight;
        let log_now = step == 1 || step % 400 == 0 || step == steps;
        let grad_msg = if log_now {
            // Trunk gradient norm of each objective, to show the relative pull of the two losses.
            let trunk: Vec<Tensor> = vs
                .variables()
                .into_iter()
                .filter(|(n, _)| is_trunk_var(n))
                .map(|(_, t)| t)
                .collect();
            let gnorm = |l: &Tensor| -> f64 {
                let gs = Tensor::run_backward(&[l], &trunk, true, false);
                gs.iter().map(|g| f64::try_from(g.square().sum(Kind::Float)).unwrap_or(0.0)).sum::<f64>().sqrt()
            };
            let sup = if self.objective == L1Objective::Both { format!("{:.3}", gnorm(&l_sup)) } else { "0 (detached)".into() };
            format!(" | trunk |grad| sup={sup} jepa={:.3}", gnorm(&l_j))
        } else {
            String::new()
        };
        {
            let mut a = self.acc.borrow_mut();
            a.mse += mse;
            a.sig_span += ss;
            a.sig_ctx += sc;
            a.n += 1;
            if log_now {
                let n = a.n.max(1) as f64;
                println!(
                    "    [L1 {:?} step {:4}/{}] spanMSE={:.4} SIGReg(span)={:.3} SIGReg(ctx)={:.3} spans/step={}{}",
                    self.objective, step, steps, a.mse / n, a.sig_span / n, a.sig_ctx / n, sb.len.size()[0], grad_msg
                );
                *a = Accum::default();
            }
        }
        (l_sup + l_j, nv, mv)
    }

    /// Refit the NTP/MTP/vol heads on the frozen final trunk (`span-jepa` only): the online probe
    /// chased a moving representation, and L2 reads these heads. Fresh AdamW over the head tensors
    /// only (so no trunk tensor can move, not even through weight decay), warmup + cosine, same
    /// `bar5m_loss` and sampler as L1 training, separate seed stream.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn refit_probe(
        &self,
        net: &Bar5mNet,
        vs: &nn::VarStore,
        cache: &Pit5mCache,
        corpus: &PitDailyCorpus,
        supports: &Bar5mSupports,
        pairs: &[(usize, usize)],
        max_g_excl: usize,
        batch_size: usize,
        steps: usize,
        lr: f64,
        wd: f64,
        seed: u64,
        dev: Device,
    ) -> Result<()> {
        if self.objective != L1Objective::SpanJepa || steps == 0 {
            return Ok(());
        }
        let heads: Vec<Tensor> = vs.variables().into_iter().filter(|(n, _)| is_head_var(n)).map(|(_, t)| t).collect();
        let mut opt = tch::COptimizer::adamw(lr, 0.9, 0.95, wd, 1e-8, false)?;
        for t in &heads {
            opt.add_parameters(t, 0)?;
        }
        let t0 = Instant::now();
        let (mut a_ntp, mut a_mtp, mut a_c) = (0.0, 0.0, 0usize);
        for step in 1..=steps {
            let p = step as f64 / steps as f64;
            let warm = (step as f64 / 40.0).min(1.0);
            opt.set_learning_rate(lr * warm * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos())))?;
            opt.zero_grad()?;
            let batch = sample_bar5m_batch(
                cache, corpus, supports, pairs, max_g_excl, batch_size,
                seed ^ 0x9E37_79B9_7F4A_7C15 ^ (step as u64).wrapping_mul(0x2545_F491_4F6C_DD1D), dev,
            );
            let h = tch::no_grad(|| net.encode(&batch.x, false));
            let (loss, nv, mv) = bar5m_loss(&net.heads(&h, true), &batch.y_ntp, &batch.y_mtp, &batch.y_rv, &batch.m_rv);
            loss.backward();
            tch::no_grad(|| {
                let norm = heads.iter().map(|t| f64::try_from(t.grad().square().sum(Kind::Float)).unwrap_or(0.0)).sum::<f64>().sqrt();
                if norm > 1.0 {
                    for t in &heads {
                        let _ = t.grad().g_mul_scalar_(1.0 / (norm + 1e-6));
                    }
                }
            });
            opt.step()?;
            a_ntp += nv;
            a_mtp += mv;
            a_c += 1;
            if step % 200 == 0 || step == steps {
                println!(
                    "    [L1 probe refit {:4}/{} ({:4.1}s)] ntpNLL={:.3} mtpNLL={:.3}",
                    step, steps, t0.elapsed().as_secs_f64(), a_ntp / a_c as f64, a_mtp / a_c as f64
                );
                (a_ntp, a_mtp, a_c) = (0.0, 0.0, 0);
            }
        }
        Ok(())
    }

    /// Gradient clipping at `max` global norm. Under `span-jepa` the detached probe heads form their own
    /// group so probe gradients never rescale the representation update (and vice versa).
    pub(super) fn clip(&self, vs: &nn::VarStore, max: f64) {
        let groups: Vec<Vec<Tensor>> = match self.objective {
            L1Objective::SpanJepa => {
                let (heads, rest): (Vec<_>, Vec<_>) =
                    vs.variables().into_iter().filter(|(_, t)| t.requires_grad()).partition(|(n, _)| is_head_var(n));
                vec![heads.into_iter().map(|x| x.1).collect(), rest.into_iter().map(|x| x.1).collect()]
            }
            _ => vec![vs.trainable_variables()],
        };
        tch::no_grad(|| {
            for g in groups {
                let grads: Vec<Tensor> = g.iter().map(|t| t.grad()).filter(|t| t.defined()).collect();
                if grads.is_empty() {
                    continue;
                }
                let norm = grads.iter().map(|t| f64::try_from(t.square().sum(Kind::Float)).unwrap_or(0.0)).sum::<f64>().sqrt();
                let coef = max / (norm + 1e-6);
                if coef < 1.0 {
                    for mut t in grads {
                        let _ = t.g_mul_scalar_(coef);
                    }
                }
            }
        });
    }
}

// =================================================================================================
// Matched-comparison diagnostic: per-day cross-sectional IC of L2 horizon means vs realized targets.
// =================================================================================================

/// Write per-eval-day Pearson and rank IC of `mu_z[h]` vs realized `y_macro_z[h]` (rows with >= 20
/// names and a complete horizon window `< max_day`), for paired accuracy tests across runs.
pub(super) fn write_daily_ic_csv(
    path: &Path,
    panel: &MacroPanel,
    corpus: &PitDailyCorpus,
    tbl: &DailyTokenTable,
    max_day: usize,
) -> Result<()> {
    let n = corpus.n_stocks;
    let mut f = BufWriter::new(File::create(path)?);
    write!(f, "day,ts_ms")?;
    for name in MTP_DAY_NAMES {
        write!(f, ",n_{name},ic_{name},ric_{name}")?;
    }
    writeln!(f)?;
    for (di, &d) in panel.days.iter().enumerate() {
        let (st, en) = panel.day_ranges[di];
        write!(f, "{d},{}", corpus.day_ts_ms[d])?;
        for hi in 0..N_MTP_DAY {
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            if d + MTP_DAY_HORIZONS[hi] < max_day {
                for pi in st..en {
                    let y = tbl.y_macro_z[(d * n + panel.stock_j[pi]) * N_MTP_DAY + hi];
                    if y.is_finite() {
                        xs.push(f64::from(panel.mu_z[pi][hi]));
                        ys.push(f64::from(y));
                    }
                }
            }
            match (xs.len() >= 20).then(|| (pearson(&xs, &ys), pearson(&ranks(&xs), &ranks(&ys)))) {
                Some((Some(ic), Some(ric))) => write!(f, ",{},{ic:.6},{ric:.6}", xs.len())?,
                _ => write!(f, ",{},,", xs.len())?,
            }
        }
        writeln!(f)?;
    }
    Ok(())
}

/// `None` when either side has no cross-sectional variance (the audit skips such days too).
fn pearson(x: &[f64], y: &[f64]) -> Option<f64> {
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (a, b) in x.iter().zip(y) {
        sxy += (a - mx) * (b - my);
        sxx += (a - mx) * (a - mx);
        syy += (b - my) * (b - my);
    }
    (sxx > 1e-12 && syy > 1e-12).then(|| sxy / (sxx * syy).sqrt())
}

/// Average ranks (ties share the mean rank).
fn ranks(x: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let mut r = vec![0.0; x.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut k = i;
        while k + 1 < idx.len() && x[idx[k + 1]] == x[idx[i]] {
            k += 1;
        }
        let avg = (i + k) as f64 / 2.0;
        for &p in &idx[i..=k] {
            r[p] = avg;
        }
        i = k + 1;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cache(n_days: usize) -> Pit5mCache {
        let g = n_days * BARS_PER_DAY_5M;
        let mut obs = vec![0u16; g * N_BAR_OBS];
        for (i, o) in obs.iter_mut().enumerate() {
            *o = f32_to_bf16(((i % 97) as f32 - 48.0) / 40.0);
        }
        Pit5mCache {
            n_days,
            n_stocks: 1,
            spy_r: (0..g).map(|i| (i as f32 * 0.37).sin()).collect(),
            spy_s: (0..g).map(|i| (i as f32 * 0.11).cos()).collect(),
            spy_open: vec![100.0; g],
            spy_close: vec![100.0; g],
            day_block: (0..n_days as u32).collect(),
            n_blocks: n_days,
            obs_bf16: obs,
            open_px: vec![10.0; g],
            close_px: vec![10.0; g],
            valid_mask: vec![1; g],
        }
    }

    /// The context latent consumed by L2 (and the JEPA context embedding/prediction) at bar `t` must be
    /// invariant to every bar after `t`, with an exactly zero input gradient on future bars.
    #[test]
    fn span_jepa_context_is_strictly_causal_and_targets_respect_purge() {
        let _guard = crate::torch::test_rng::exclusive();
        tch::manual_seed(7);
        let dev = Device::Cpu;
        let vs = nn::VarStore::new(dev);
        let net = Bar5mNet::new(&vs.root(), 32, 2, 2, 0.0);
        let sj = SpanJepa::new(&(vs.root() / "span_jepa"), L1Objective::Both, 1.0, 4, 32, 2, 0.0);

        let b = 3i64;
        let l = L_5M_CTX as i64;
        let x = Tensor::randn([b, l, N_MODEL_IN as i64], (Kind::Float, dev)).set_requires_grad(true);
        let anchor = 40i64;
        let ctx_row = Tensor::from_slice(&[anchor, l + anchor, 2 * l + anchor]);
        let kcat = Tensor::from_slice(&[0i64, 2, 4]);

        // Eval-mode (BatchNorm running stats) so rows do not interact through batch statistics.
        let z = sj.context_embedding(&net.encode(&x, false), &ctx_row, false);
        let pred = sj.predict(&z, &kcat);
        pred.sum(Kind::Float).backward();
        let g = x.grad();
        let fut: f64 = g.narrow(1, anchor + 1, l - anchor - 1).abs().max().try_into().unwrap();
        let past: f64 = g.narrow(1, 0, anchor + 1).abs().max().try_into().unwrap();
        assert!(fut == 0.0, "future bars reached the context embedding: grad {fut}");
        assert!(past > 0.0, "context embedding must depend on past bars");

        let x_mut = Tensor::cat(&[x.narrow(1, 0, anchor + 1), &x.narrow(1, anchor + 1, l - anchor - 1) + 25.0], 1).detach();
        let z_mut = sj.context_embedding(&net.encode(&x_mut, false), &ctx_row, false);
        let diff: f64 = (&z - &z_mut).abs().max().try_into().unwrap();
        assert!(diff < 1e-5, "context embedding leaked future bars: {diff}");
        // L2 reads `forward_day_token` (heads on the last bar); `heads(encode)` must equal `forward`.
        let o = net.forward(&x.detach(), false);
        let o2 = net.heads(&net.encode(&x.detach(), false), false);
        let par: f64 = (&o.mtp_logits - &o2.mtp_logits).abs().max().try_into().unwrap();
        assert!(par < 1e-6, "encode/heads split diverged from forward: {par}");

        // Span targets: only bars after the anchor, rolling features restart, and the purge holds.
        let cache = tiny_cache(6);
        let n_g = 6 * BARS_PER_DAY_5M;
        let max_g = 5 * BARS_PER_DAY_5M;
        let ends = vec![(0usize, 3 * BARS_PER_DAY_5M + 70), (0usize, 4 * BARS_PER_DAY_5M + 60)];
        let sb = sample_spans(&cache, &ends, max_g, 64, 11, dev).expect("spans");
        let lens: Vec<i64> = Vec::try_from(&sb.len).unwrap();
        let rows: Vec<i64> = Vec::try_from(&sb.ctx_row).unwrap();
        let kc: Vec<i64> = Vec::try_from(&sb.kcat).unwrap();
        for ((&k, &r), &c) in lens.iter().zip(&rows).zip(&kc) {
            let (bi, t) = (r as usize / L_5M_CTX, r as usize % L_5M_CTX);
            let g_a = ends[bi].1 + 1 - L_5M_CTX + t;
            assert!(g_a + (k as usize) < max_g, "span target crosses the purge boundary");
            if SPAN_KS[c as usize] == 0 {
                assert_eq!((g_a + k as usize) % BARS_PER_DAY_5M, BARS_PER_DAY_5M - 1, "EOD span must end at the close");
            } else {
                assert_eq!(k as usize, SPAN_KS[c as usize]);
            }
        }
        let mut a = vec![0.0f32; L_SPAN * N_SPAN_IN];
        let mut cache2 = tiny_cache(6);
        let g_first = 2 * BARS_PER_DAY_5M + 10;
        assert!(extract_span(&cache, 0, g_first, 16, &mut a));
        // Corrupt every bar before the span: the span features must not move.
        for gi in 0..g_first {
            for c in 0..N_BAR_OBS {
                cache2.obs_bf16[gi * N_BAR_OBS + c] = f32_to_bf16(9.0);
            }
        }
        let mut b2 = vec![0.0f32; L_SPAN * N_SPAN_IN];
        assert!(extract_span(&cache2, 0, g_first, 16, &mut b2));
        assert_eq!(a, b2, "span target depends on bars before the span");
        assert!(a[16 * N_SPAN_IN..].iter().all(|&v| v == 0.0), "rows past K must be empty");
        // A span ending past the stream has no end bar and is rejected.
        assert!(!extract_span(&cache, 0, n_g - 2, 4, &mut b2));
    }

    #[test]
    fn span_jepa_loss_trains_trunk_and_detached_probe_does_not() {
        let _guard = crate::torch::test_rng::exclusive();
        tch::manual_seed(9);
        let dev = Device::Cpu;
        let vs = nn::VarStore::new(dev);
        let net = Bar5mNet::new(&vs.root(), 32, 2, 2, 0.0);
        let sj = SpanJepa::new(&(vs.root() / "span_jepa"), L1Objective::SpanJepa, 1.0, 4, 32, 2, 0.0);
        let cache = tiny_cache(6);
        let ends: Vec<(usize, usize)> = (0..6).map(|i| (0usize, 3 * BARS_PER_DAY_5M + 10 * i)).collect();
        let sb = sample_spans(&cache, &ends, 5 * BARS_PER_DAY_5M, 4, 3, dev).unwrap();
        let x = Tensor::randn([6, L_5M_CTX as i64, N_MODEL_IN as i64], (Kind::Float, dev));
        let h = net.encode(&x, true);
        let (loss, mse, ss, sc) = sj.jepa_loss(&h, &sb, true);
        assert!(mse.is_finite() && ss.is_finite() && sc.is_finite());
        let grad_norm = |pick: &dyn Fn(&str) -> bool| -> f64 {
            vs.variables()
                .iter()
                .filter(|(n, _)| pick(n))
                .map(|(_, t)| {
                    let g = t.grad();
                    if g.defined() { f64::try_from(g.norm()).unwrap() } else { 0.0 }
                })
                .sum()
        };
        // Pad slots are neither attended nor pooled: changing the pad vector leaves summaries unchanged.
        let e0 = sj.encode_span(&sb.x, &sb.len, false);
        tch::no_grad(|| {
            let _ = sj.span_pad.shallow_clone().fill_(3.0);
        });
        let e1 = sj.encode_span(&sb.x, &sb.len, false);
        let pad_diff: f64 = (&e0 - &e1).abs().max().try_into().unwrap();
        assert!(pad_diff < 1e-5, "span summary depends on pad slots: {pad_diff}");
        // Detached probe: trains the heads, never the trunk.
        net.heads(&h.detach(), true).ntp_logits.square().mean(Kind::Float).backward();
        assert!(grad_norm(&|n| n.starts_with("ntp_head")) > 0.0, "probe head must train");
        assert_eq!(grad_norm(&|n| is_trunk_var(n)), 0.0, "detached probe leaked into the trunk");
        // JEPA loss: trains the trunk and the span modules.
        loss.backward();
        assert!(grad_norm(&|n| n.starts_with("blk_")) > 0.0, "trunk got no JEPA gradient");
        assert!(grad_norm(&|n| n.starts_with("span_jepa.span_blk")) > 0.0, "span encoder got no gradient");
    }
}
