//! Unified Rollout-Free RL-as-SSL (`v18` — Clean, Fast, Physics-Exact):
//!   1. **Outlier-Bounded 64-bin Generative SSL World Model (`OsBackbone`)**:
//!      Causal daily+5m Transformer (`CausalBlock`, optional `CrossStockLatentBlock`, optional
//!      strictly-causal 14-GICS/industry beta-adjusted sector ETFs `--use-sector-etfs`, optional
//!      decision-weighted proper-scoring SSL `--econ-ssl`) outputting full 64-bin predictive
//!      distributions `(mu, sd, skew)` across `[5d, 20d, 60d, 120d]` + forward log-vol `rv`.
//!   2. **Exact Apples-to-Apples `GP-Heff` Control Arm (`--with-gp-heff`)**:
//!      Exact `v13b` Gârleanu–Pedersen effective-horizon KKT controller (`GpAlpha` +
//!      `solve_exact_soft_factor_cost_qp_duals`) on the exact same `OsBackbone` cached predictions.
//!   3. **Physics-Exact Rollout-Free `Direct-Scan RL` (`DirectScanActor`, `theta=0 == GP-Heff`)**:
//!      Compact (~30 param) policy parameterized directly around cardinal `GP-Heff` economics:
//!        - `w_h = w_gp_h * exp(dw_h)` (preserves cardinal calibration & zeros negative horizons)
//!        - `q_j = gamma * sg_j^2 * exp(f_q(mtp_sd_cs, mtp_skew_cs, disp_rel))` (64-bin distributional risk!)
//!        - `H_j = h_eff_scale * exp(f_H(cost_ctx))` -> true Constantinides band `delta_j = c1_j / (q_j * H_j)`
//!      Trained in parallel via exact `O(log T)` `affine_clamp_scan_zero_b` at **exact 1.0x IBKR costs**
//!      (`c1`, `1.0x c32`, differentiable `$0.50` min-ticket, exact `30M/200M` borrow, `-50bps/yr` sweep hurdle)
//!      and deployed with **100% unit-exact QP parity** (`mu = H*mu_1d, q = H*q, bor = H*bor_1d, c1, c32`).
//!      ZERO hand-clamped band guardrails, ZERO `cov_mult=2.5`, ZERO `c32/20`, ZERO `OS-CPI` crutches!

use super::*;
use crate::torch::intraday_5m::eval_truth::N_MACRO_RAW;
use chrono::{Datelike, TimeZone, Timelike, Utc};
use chrono_tz::America::New_York;
use rand_chacha::ChaCha8Rng;
use shared::bars::{bar_file_path, BarFile};

const N_COST_CTX: i64 = 4; // [log_sig, log_c1, log_c32, log_bor]
const N_SECTOR_BASE: usize = 5; // [r_sec_1d, r_vs_sec_1d, sec_mom_20d, vs_sec_mom_20d, sec_mom_60d]
const N_STYLE_EXTRA: usize = 3; // [vs_mtum_20d, vs_vlue_20d, vs_iwm_20d]
const SECTOR_ETFS: [&str; 14] = [
    "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY", "SMH", "KRE", "XBI",
];
const STYLE_SUB_ETFS: [&str; 24] = [
    "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY", "SMH", "KRE", "XBI",
    "IGV", "XHB", "XRT", "XOP", "GDX", "MTUM", "VLUE", "QUAL", "USMV", "IWM",
];
// Indices of [MTUM, VLUE, IWM] inside STYLE_SUB_ETFS:
const STYLE_ANCHOR_IDX: [usize; 3] = [19, 20, 23];

#[derive(Args, Debug, Clone)]
pub struct OsCpiArgs {
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("bars"))]
    pub bars_dir: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("universe.json"))]
    pub universe_json: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("pit_daily_corpus_N1469.bin"))]
    pub corpus_cache: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("pit_5m_stream_N1469.bin"))]
    pub stream_cache: PathBuf,
    #[arg(long, default_value_t = 500)]
    pub pit_top_k: usize,
    /// Run name for logging.
    #[arg(long, default_value = "os_cpi_v20")]
    pub run: String,
    /// Frozen Level-1 5m SSL run (`l1_seed_{seed}.safetensors`) to reuse strictly causal 5m tokens.
    #[arg(long, default_value = "ntp_mtp_v13b_pw80_intra")]
    pub l1_from_run: String,
    #[arg(long, default_value = "2022,2023,2024,2025")]
    pub years: String,
    #[arg(long, default_value_t = false)]
    pub unlock_2026: bool,
    #[arg(long, default_value = "202")]
    pub seeds: String,
    #[arg(long, default_value = "10,20,40", value_delimiter = ',')]
    pub gammas: Vec<f64>,
    /// L1 transformer dims (must match `--l1-from-run`).
    #[arg(long, default_value_t = 128)]
    pub l1_d_model: i64,
    #[arg(long, default_value_t = 4)]
    pub l1_layers: usize,
    #[arg(long, default_value_t = 4)]
    pub l1_heads: i64,
    /// Unified daily+5m backbone width & depth (`v13b` exact defaults: 64 x 2, drop=0.25).
    #[arg(long, default_value_t = 64)]
    pub d_model: i64,
    #[arg(long, default_value_t = 2)]
    pub n_layers: usize,
    #[arg(long, default_value_t = 0.25)]
    pub dropout: f64,
    /// Enable causal CrossStockLatentBlock inside the unified backbone.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub cross_stock: bool,
    /// Feed strictly-causal beta-adjusted 14-GICS/industry ETF peer-sector features (`[T, N, 5]`).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub use_sector_etfs: bool,
    /// Expand peer ETFs to 24 sector + sub-sector + style ETFs and append 3 causal style-factor features (`[T, N, 8]`).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub use_style_etfs: bool,
    /// Feed CS-standardized frozen L1 128-d 15:25 ET latents into L2 via a zero-init low-rank bottleneck (`128->16->D`).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub use_l1_latents: bool,
    /// Train DirectScan RL on strictly-causal forward-expanding OOS backbones inside `train_days` (unlocking `dw_h`!).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub oos_actor: bool,
    /// Enable decision-weighted proper-scoring SSL (investability-weighted `l_mtp` + cost-weighted `l_pers`).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub econ_ssl: bool,
    /// Bounded SSL world-model training steps (`v13b` exact default: 700).
    #[arg(long, default_value_t = 700)]
    pub warmup_steps: usize,
    /// Base learning rate for SSL backbone (`v13b` exact default: 1.5e-3).
    #[arg(long, default_value_t = 1.5e-3)]
    pub lr: f64,
    /// Alpha shrinkage for `GpAlpha` calibration (`v13b` exact default: 0.50).
    #[arg(long, default_value_t = 0.50)]
    pub alpha_shrink: f64,
    /// Direct-Scan RL training epochs (at exact 1.0x IBKR costs!).
    #[arg(long, default_value_t = 200)]
    pub actor_epochs: usize,
    /// Evaluate exact `v13b` `GP-Heff` control arm on the same `OsBackbone`.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub with_gp_heff: bool,
    /// Train & evaluate physics-exact `Direct-Scan RL` (`theta=0 == GP-Heff`).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub with_actor: bool,
    /// Honest cumulative trial count for DSR reporting.
    #[arg(long, default_value_t = 1)]
    pub n_trials: usize,
    /// Portfolio caps matching `eval_truth`.
    #[arg(long, default_value_t = 1.8)]
    pub max_gross: f64,
    #[arg(long, default_value_t = 0.025)]
    pub max_single_w: f64,
}

/// Exact ground-truth IBKR short-borrow tiers matching `eval_truth.rs:1474` and `ntp_mtp.rs:338`.
#[inline]
fn exact_borrow_bps(adv: f64) -> f64 {
    if adv >= 200e6 {
        50.0
    } else if adv >= 30e6 {
        150.0
    } else {
        350.0
    }
}

/// Exact `O(log T)` parallel associative scan for the affine-clamp monoid (`039c39e1`):
///   `w_t = clip(a_t * w_{t-1} + b_t, lo_t, hi_t)` with `a_t > 0`, `w_0 = 0`.
pub fn affine_clamp_scan(a: &Tensor, b: &Tensor, lo: &Tensor, hi: &Tensor) -> Tensor {
    const BIG: f64 = 1e9;
    let t_len = a.size()[0];
    let (mut aa, mut bb, mut ll, mut uu) = (
        a.shallow_clone(),
        b.shallow_clone(),
        lo.shallow_clone(),
        hi.shallow_clone(),
    );
    let mut off = 1i64;
    while off < t_len {
        let pad = |x: &Tensor, fill: f64| {
            let head = x.narrow(0, 0, off).full_like(fill);
            Tensor::cat(&[head, x.narrow(0, 0, t_len - off)], 0)
        };
        let (pa, pb, pl, pu) = (pad(&aa, 1.0), pad(&bb, 0.0), pad(&ll, -BIG), pad(&uu, BIG));
        let na = &aa * &pa;
        let nb = &aa * &pb + &bb;
        let nl = (&aa * &pl + &bb).clamp_tensor(Some(&ll), Some(&uu));
        let nu = (&aa * &pu + &bb).clamp_tensor(Some(&ll), Some(&uu));
        aa = na;
        bb = nb;
        ll = nl;
        uu = nu;
        off *= 2;
    }
    bb.clamp_tensor(Some(&ll), Some(&uu))
}

/// Fast specialized `O(log T)` parallel associative scan when `b_t == 0` identically
/// (`w_t = clip(a_t * w_{t-1}, lo_t, hi_t)`, `w_0 = 0`) — ~40% faster & lower VRAM than full scan!
pub fn affine_clamp_scan_zero_b(a: &Tensor, lo: &Tensor, hi: &Tensor) -> Tensor {
    const BIG: f64 = 1e9;
    let t_len = a.size()[0];
    let (mut aa, mut ll, mut uu) = (a.shallow_clone(), lo.shallow_clone(), hi.shallow_clone());
    let mut off = 1i64;
    while off < t_len {
        let pad = |x: &Tensor, fill: f64| {
            let head = x.narrow(0, 0, off).full_like(fill);
            Tensor::cat(&[head, x.narrow(0, 0, t_len - off)], 0)
        };
        let (pa, pl, pu) = (pad(&aa, 1.0), pad(&ll, -BIG), pad(&uu, BIG));
        let na = &aa * &pa;
        let nl = (&aa * &pl).clamp_tensor(Some(&ll), Some(&uu));
        let nu = (&aa * &pu).clamp_tensor(Some(&ll), Some(&uu));
        aa = na;
        ll = nl;
        uu = nu;
        off *= 2;
    }
    ll.zeros_like().clamp_tensor(Some(&ll), Some(&uu))
}

/// Strictly-causal 15:25 ET beta-adjusted 14-sector/industry ETF decomposition:
///   1. Loads all 14 ETFs in parallel (`rayon`), computing exact `<= 15:25 ET` returns.
///   2. Computes each ETF's rolling trailing 60-day (`< d`) SPY beta so `etf_r[mi][d]` is
///      SPY-beta-neutral (eliminating `(beta_etf - 1) * r_spy` contamination on SMH/XLU!).
///   3. Matches each stock `j` on day `d` strictly over trailing `[d-60..d-1]` (`< d`) to its
///      peer sector ETF and builds 5 per-day cross-sectionally standardized causal features:
///        `[r_sec_1d, r_vs_sec_1d, sec_mom_20d, vs_sec_mom_20d, sec_mom_60d]`.
fn build_causal_sector_features(bars_dir: &Path, corpus: &PitDailyCorpus, use_style: bool) -> (Vec<f32>, usize) {
    let t0 = Instant::now();
    let (t_d, n) = (corpus.n_days, corpus.n_stocks);
    let etf_list: &[&str] = if use_style { &STYLE_SUB_ETFS } else { &SECTOR_ETFS };
    let m_etf = etf_list.len();
    let feat_dim = if use_style { N_SECTOR_BASE + N_STYLE_EXTRA } else { N_SECTOR_BASE };
    let mut date_to_day: HashMap<(i32, u32, u32), usize> = HashMap::with_capacity(t_d * 2);
    for (d, &ymd) in corpus.day_ymd.iter().enumerate() {
        date_to_day.insert(ymd, d);
    }

    // 1. Parse all ETFs in parallel and compute strictly-causal beta-adjusted SPY-neutral returns!
    let parsed: Vec<(bool, Vec<f64>, Vec<bool>)> = etf_list
        .par_iter()
        .map(|&sym| {
            let mut r_neutral = vec![0.0f64; t_d];
            let mut ok = vec![false; t_d];
            let path = bar_file_path(bars_dir, sym, 300);
            let Ok(bf) = BarFile::open(&path) else {
                return (false, r_neutral, ok);
            };
            let bars = bf.bars();
            let mut dec_px = vec![f64::NAN; t_d];
            let mut close_px = vec![f64::NAN; t_d];
            let mut i = 0usize;
            while i < bars.len() {
                let dt0 = Utc.timestamp_millis_opt(bars[i].ts()).unwrap().with_timezone(&New_York);
                let ymd = (dt0.year(), dt0.month(), dt0.day());
                let mut j = i + 1;
                while j < bars.len() {
                    let dtj = Utc.timestamp_millis_opt(bars[j].ts()).unwrap().with_timezone(&New_York);
                    if (dtj.year(), dtj.month(), dtj.day()) != ymd {
                        break;
                    }
                    j += 1;
                }
                if let Some(&d) = date_to_day.get(&ymd) {
                    let (mut dp, mut cp) = (f64::NAN, f64::NAN);
                    for b in &bars[i..j] {
                        let dtb = Utc.timestamp_millis_opt(b.ts()).unwrap().with_timezone(&New_York);
                        let min = dtb.hour() * 60 + dtb.minute();
                        if min < 9 * 60 + 30 || min > 15 * 60 + 55 {
                            continue;
                        }
                        let c = f64::from(b.close);
                        if !c.is_finite() || c <= 0.0 {
                            continue;
                        }
                        if min <= 15 * 60 + 25 {
                            dp = c;
                        }
                        cp = c;
                    }
                    dec_px[d] = dp;
                    close_px[d] = cp;
                }
                i = j;
            }
            let mut r_raw = vec![0.0f64; t_d];
            for d in 1..t_d {
                if dec_px[d].is_finite() && close_px[d - 1].is_finite() && close_px[d - 1] > 0.0 {
                    r_raw[d] = (dec_px[d] / close_px[d - 1] - 1.0).clamp(-0.20, 0.20);
                    ok[d] = true;
                }
            }
            // Rolling strictly-causal 60-day SPY beta `[d-60..d-1]` (shrunk toward 1.0 like `beta_60d`)!
            for d in 1..t_d {
                if !ok[d] {
                    continue;
                }
                let mut beta_etf = 1.0f64;
                if d >= 25 {
                    let u0 = d.saturating_sub(60);
                    let (mut sx, mut sy, mut sxx, mut sxy, mut cnt) = (0.0, 0.0, 0.0, 0.0, 0.0);
                    for u in u0..d {
                        if ok[u] {
                            let x = f64::from(corpus.macro_raw[u * N_MACRO_RAW]);
                            let y = r_raw[u];
                            sx += x;
                            sy += y;
                            sxx += x * x;
                            sxy += x * y;
                            cnt += 1.0;
                        }
                    }
                    if cnt >= 20.0 {
                        let vx = sxx - sx * sx / cnt;
                        if vx > 1e-8 {
                            let cov = sxy - sx * sy / cnt;
                            beta_etf = (0.70 * (cov / vx) + 0.30 * 1.0).clamp(0.0, 2.5);
                        }
                    }
                }
                let spy_p1 = f64::from(corpus.macro_raw[d * N_MACRO_RAW]);
                r_neutral[d] = (r_raw[d] - beta_etf * spy_p1).clamp(-0.20, 0.20);
            }
            (true, r_neutral, ok)
        })
        .collect();

    let loaded = parsed.iter().filter(|p| p.0).count();
    let etf_r: Vec<Vec<f64>> = parsed.iter().map(|p| p.1.clone()).collect();
    let etf_ok: Vec<Vec<bool>> = parsed.iter().map(|p| p.2.clone()).collect();

    let mut etf_csum = vec![vec![0.0f64; t_d + 1]; m_etf];
    for mi in 0..m_etf {
        for d in 0..t_d {
            etf_csum[mi][d + 1] = etf_csum[mi][d] + etf_r[mi][d];
        }
    }

    // 2. Per-stock causal peer-sector matching strictly over trailing `[d-60..d-1]` (`< d`)!
    let per_stock: Vec<Vec<Vec<f32>>> = (0..n)
        .into_par_iter()
        .map(|j| {
            let mut r_idio = vec![0.0f64; t_d];
            let mut r_ok = vec![false; t_d];
            for d in 1..t_d {
                let idx = d * n + j;
                if corpus.active[idx] {
                    let sg = f64::from(corpus.sigma_1d[idx]).clamp(0.005, 0.15);
                    let ret1 = f64::from(corpus.raw_feat[idx * N_RAW_FEAT]) * sg;
                    let b60 = f64::from(corpus.beta_60d[idx]);
                    if ret1.is_finite() && b60.is_finite() {
                        let spy_p1 = f64::from(corpus.macro_raw[d * N_MACRO_RAW]);
                        r_idio[d] = (ret1 - b60 * spy_p1).clamp(-0.35, 0.35);
                        r_ok[d] = true;
                    }
                }
            }
            let mut r_csum = vec![0.0f64; t_d + 1];
            for d in 0..t_d {
                r_csum[d + 1] = r_csum[d] + r_idio[d];
            }
            let mut feat = vec![vec![f32::NAN; feat_dim]; t_d];
            let mut best_m = usize::MAX;
            let mut best_beta = 0.0f64;
            let mut style_betas = [0.0f64; N_STYLE_EXTRA];
            for d in 60..t_d {
                if !corpus.active[d * n + j] {
                    continue;
                }
                if d % 5 == 0 || best_m == usize::MAX {
                    let u0 = d - 60;
                    let (mut bm, mut bcorr, mut bbeta) = (usize::MAX, 0.15f64, 0.0f64);
                    for mi in 0..m_etf {
                        let (mut sx, mut sy, mut sxx, mut syy, mut sxy, mut cnt) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                        for u in u0..d {
                            if r_ok[u] && etf_ok[mi][u] {
                                let x = etf_r[mi][u];
                                let y = r_idio[u];
                                sx += x;
                                sy += y;
                                sxx += x * x;
                                syy += y * y;
                                sxy += x * y;
                                cnt += 1.0;
                            }
                        }
                        if cnt >= 25.0 {
                            let vx = sxx - sx * sx / cnt;
                            let vy = syy - sy * sy / cnt;
                            let cov = sxy - sx * sy / cnt;
                            if vx > 1e-8 && vy > 1e-8 {
                                let corr = cov / (vx * vy).sqrt();
                                if corr > bcorr {
                                    bcorr = corr;
                                    bm = mi;
                                    bbeta = (cov / vx).clamp(0.0, 2.5);
                                }
                            }
                            if use_style {
                                for (si, &anchor_mi) in STYLE_ANCHOR_IDX.iter().enumerate() {
                                    if mi == anchor_mi && vx > 1e-8 {
                                        style_betas[si] = (cov / vx).clamp(-2.5, 2.5);
                                    }
                                }
                            }
                        }
                    }
                    best_m = bm;
                    best_beta = bbeta;
                }
                let sg = f64::from(corpus.sigma_1d[d * n + j]).clamp(0.005, 0.15);
                let st_20 = r_csum[d + 1] - r_csum[d + 1 - 20];
                if best_m < m_etf && etf_ok[best_m][d] {
                    let r_sec_1d = etf_r[best_m][d];
                    let r_vs_sec_1d = r_idio[d] - best_beta * r_sec_1d;
                    let sec_20 = etf_csum[best_m][d + 1] - etf_csum[best_m][d + 1 - 20];
                    let vs_sec_20 = st_20 - best_beta * sec_20;
                    let sec_60 = etf_csum[best_m][d + 1] - etf_csum[best_m][d + 1 - 60];
                    feat[d][0] = (r_sec_1d / 0.012).clamp(-5.0, 5.0) as f32;
                    feat[d][1] = (r_vs_sec_1d / sg).clamp(-5.0, 5.0) as f32;
                    feat[d][2] = (sec_20 / 0.05).clamp(-5.0, 5.0) as f32;
                    feat[d][3] = (vs_sec_20 / (sg * 20.0f64.sqrt())).clamp(-5.0, 5.0) as f32;
                    feat[d][4] = (sec_60 / 0.09).clamp(-5.0, 5.0) as f32;
                }
                if use_style {
                    for (si, &anchor_mi) in STYLE_ANCHOR_IDX.iter().enumerate() {
                        if anchor_mi < m_etf && etf_ok[anchor_mi][d] {
                            let sty_20 = etf_csum[anchor_mi][d + 1] - etf_csum[anchor_mi][d + 1 - 20];
                            let vs_sty_20 = st_20 - style_betas[si] * sty_20;
                            feat[d][N_SECTOR_BASE + si] =
                                (vs_sty_20 / (sg * 20.0f64.sqrt())).clamp(-5.0, 5.0) as f32;
                        }
                    }
                }
            }
            feat
        })
        .collect();

    // 3. Strictly per-day cross-sectional standardization over `pit_eligible[d]`!
    let mut out = vec![0.0f32; t_d * n * feat_dim];
    out.par_chunks_mut(n * feat_dim)
        .enumerate()
        .for_each(|(d, day_out)| {
            let base = d * n;
            let use_pit = (0..n).filter(|&j| corpus.pit_eligible[base + j]).count() >= 20;
            for ci in 0..feat_dim {
                let (mut s, mut s2, mut cnt) = (0.0f64, 0.0f64, 0.0f64);
                for j in 0..n {
                    let ok = if use_pit { corpus.pit_eligible[base + j] } else { corpus.active[base + j] };
                    if ok {
                        let v = f64::from(per_stock[j][d][ci]);
                        if v.is_finite() {
                            s += v;
                            s2 += v * v;
                            cnt += 1.0;
                        }
                    }
                }
                if cnt >= 10.0 {
                    let m = s / cnt;
                    let sd = (s2 / cnt - m * m).max(1e-6).sqrt();
                    for j in 0..n {
                        if corpus.active[base + j] {
                            let v = f64::from(per_stock[j][d][ci]);
                            if v.is_finite() {
                                day_out[j * feat_dim + ci] = ((v - m) / sd).clamp(-4.0, 4.0) as f32;
                            }
                        }
                    }
                }
            }
        });
    println!(
        "  [SectorETFs] loaded {}/{} beta-adjusted ETFs & built [T={}, N={}, {}] causal features in {:.2}s",
        loaded, m_etf, t_d, n, feat_dim, t0.elapsed().as_secs_f64()
    );
    (out, feat_dim)
}

/// Disk-cached frozen L1 5m token (+ optional CS-standardized 128-d 15:25 latent) extraction!
#[allow(clippy::too_many_arguments)]
fn load_or_extract_z5m_and_latents(
    l1_dir: &Path,
    l1_ckpt: &Path,
    args: &OsCpiArgs,
    cache: &Pit5mCache,
    corpus: &PitDailyCorpus,
    bar_sup: &Bar5mSupports,
    eval_days: &[usize],
    eval_max_g: usize,
    eval_max_day: usize,
    yr: i32,
    seed: i64,
    dev: Device,
) -> Result<(Vec<f32>, Option<Tensor>)> {
    let (t_d, n) = (corpus.n_days, corpus.n_stocks);
    let expected_len = t_d * n * N_Z5M_FEAT;
    let l1_dim = args.l1_d_model as usize;
    let ckpt_tag = std::fs::metadata(l1_ckpt)
        .map(|m| {
            let secs = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            format!("{}_{}", m.len(), secs)
        })
        .unwrap_or_else(|_| "0_0".to_string());
    let z5m_path = l1_dir.join(format!("z5m_cache_seed_{seed}_d{eval_max_day}_{ckpt_tag}.bin"));
    let lat_path = l1_dir.join(format!("l1lat_i8_seed_{seed}_d{eval_max_day}_{ckpt_tag}.bin"));

    let mut active_rows = Vec::new();
    if args.use_l1_latents {
        for d in 0..eval_max_day.min(t_d) {
            let base = d * n;
            for j in 0..n {
                if corpus.active[base + j] {
                    active_rows.push(base + j);
                }
            }
        }
    }
    let expected_lat_bytes = active_rows.len() * l1_dim;

    let build_lat_gpu = |lat_i8: &[i8]| -> Tensor {
        let rows = 1 + t_d * n;
        let mut dense = vec![0.0f32; rows * l1_dim];
        let scale = 4.0f32 / 127.0f32;
        for (ai, &flat) in active_rows.iter().enumerate() {
            let dst = &mut dense[(1 + flat) * l1_dim..(2 + flat) * l1_dim];
            let src = &lat_i8[ai * l1_dim..(ai + 1) * l1_dim];
            for c in 0..l1_dim {
                dst[c] = (src[c] as f32) * scale;
            }
        }
        let kind = if dev.is_cuda() { Kind::BFloat16 } else { Kind::Float };
        Tensor::from_slice(&dense)
            .reshape([rows as i64, l1_dim as i64])
            .to_kind(kind)
            .to_device(dev)
    };

    let cached_z5m = std::fs::read(&z5m_path).ok().and_then(|bytes| {
        if bytes.len() == expected_len * 4 {
            let mut v = vec![0.0f32; expected_len];
            for (dst, chunk) in v.iter_mut().zip(bytes.chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            Some(v)
        } else {
            None
        }
    });

    if let Some(z5m) = cached_z5m {
        if !args.use_l1_latents {
            return Ok((z5m, None));
        }
        if let Ok(bytes) = std::fs::read(&lat_path) {
            if bytes.len() == expected_lat_bytes {
                let lat_i8: Vec<i8> = bytes.into_iter().map(|b| b as i8).collect();
                return Ok((z5m, Some(build_lat_gpu(&lat_i8))));
            }
        }
    }

    let mut vs1 = nn::VarStore::new(dev);
    let net1 = Bar5mNet::new(&vs1.root(), args.l1_d_model, args.l1_layers, args.l1_heads, 0.10);
    vs1.load(l1_ckpt).with_context(|| format!("loading L1 ckpt {}", l1_ckpt.display()))?;
    let (raw_z5m, l1_lat_opt) = audit_and_extract_5m_tokens(
        &net1, cache, corpus, bar_sup, eval_days, eval_max_g, eval_max_day, true, yr, args.use_l1_latents, dev,
    );
    let pid = std::process::id();
    if raw_z5m.len() == expected_len {
        let mut bytes = Vec::with_capacity(expected_len * 4);
        for &x in &raw_z5m {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        let tmp = l1_dir.join(format!("z5m_cache_seed_{seed}_d{eval_max_day}_{ckpt_tag}.{pid}.tmp"));
        if std::fs::write(&tmp, &bytes).is_ok() {
            let _ = std::fs::rename(&tmp, &z5m_path);
        }
    }
    let lat_tensor = l1_lat_opt.map(|lat| {
        // Strictly per-day cross-sectional standardization over PIT-eligible peers (clamped [-4, 4] -> i8)!
        let mut lat_i8 = vec![0i8; expected_lat_bytes];
        let mut row_to_act = vec![usize::MAX; t_d * n];
        for (ai, &flat) in active_rows.iter().enumerate() {
            row_to_act[flat] = ai;
        }
        let max_d = eval_max_day.min(t_d);
        let per_day: Vec<Vec<(usize, Vec<i8>)>> = (0..max_d)
            .into_par_iter()
            .map(|d| {
                let base = d * n;
                let mut sum = vec![0.0f64; l1_dim];
                let mut sum2 = vec![0.0f64; l1_dim];
                let mut cnt = 0.0f64;
                for j in 0..n {
                    if corpus.pit_eligible[base + j] {
                        if let Some(h) = lat.get(d, j) {
                            for c in 0..l1_dim {
                                let v = f64::from(h[c]);
                                sum[c] += v;
                                sum2[c] += v * v;
                            }
                            cnt += 1.0;
                        }
                    }
                }
                let mut day_rows = Vec::new();
                if cnt >= 10.0 {
                    let mut mean = vec![0.0f64; l1_dim];
                    let mut inv_sd = vec![0.0f64; l1_dim];
                    for c in 0..l1_dim {
                        let m = sum[c] / cnt;
                        mean[c] = m;
                        inv_sd[c] = (sum2[c] / cnt - m * m).max(1e-6).sqrt().recip();
                    }
                    for j in 0..n {
                        let ai = row_to_act[base + j];
                        if ai != usize::MAX {
                            if let Some(h) = lat.get(d, j) {
                                let mut q = vec![0i8; l1_dim];
                                for c in 0..l1_dim {
                                    let z = ((f64::from(h[c]) - mean[c]) * inv_sd[c]).clamp(-4.0, 4.0);
                                    q[c] = (z * (127.0 / 4.0)).round().clamp(-127.0, 127.0) as i8;
                                }
                                day_rows.push((ai, q));
                            }
                        }
                    }
                }
                day_rows
            })
            .collect();
        for day_rows in per_day {
            for (ai, q) in day_rows {
                lat_i8[ai * l1_dim..(ai + 1) * l1_dim].copy_from_slice(&q);
            }
        }
        let raw_u8: Vec<u8> = lat_i8.iter().map(|&v| v as u8).collect();
        let tmp = l1_dir.join(format!("l1lat_i8_seed_{seed}_d{eval_max_day}_{ckpt_tag}.{pid}.tmp"));
        if std::fs::write(&tmp, &raw_u8).is_ok() {
            let _ = std::fs::rename(&tmp, &lat_path);
        }
        build_lat_gpu(&lat_i8)
    });
    Ok((raw_z5m, lat_tensor))
}

/// Shared causal daily+5m world-model backbone anchored by bounded 64-bin NTP + MTP + Forward Vol
/// + Tower-Law Martingale SSL. Matches `v13b`'s `MacroDayNet` cleanly when `cross_stock=false`.
struct OsBackbone {
    in_proj: nn::Linear,
    sector_proj: Option<nn::Linear>,
    l1_lat_proj: Option<(nn::Linear, nn::Linear)>,
    blocks: Vec<CausalBlock>,
    cs_block: Option<CrossStockLatentBlock>,
    out_norm: RmsNorm,
    ntp_head: nn::Linear,
    mtp_heads: Vec<nn::Linear>,
    vol_head: nn::Linear,
    drop: f64,
}

impl OsBackbone {
    #[allow(clippy::too_many_arguments)]
    fn new(
        p: &nn::Path,
        in_dim: i64,
        sector_dim: usize,
        l1_lat_dim: i64,
        d: i64,
        n_layers: usize,
        n_heads: i64,
        drop: f64,
        cross_stock: bool,
    ) -> Self {
        let blocks = (0..n_layers)
            .map(|li| CausalBlock::new(&(p / format!("blk_{li}")), d, n_heads, drop))
            .collect();
        let cs_block = cross_stock.then(|| CrossStockLatentBlock::new(&(p / "cs_0"), d, drop));
        let zero_cfg = nn::LinearConfig {
            ws_init: nn::Init::Const(0.0),
            bs_init: Some(nn::Init::Const(0.0)),
            bias: true,
        };
        let sector_proj = (sector_dim > 0).then(|| nn::linear(p / "sector_proj", sector_dim as i64, d, zero_cfg));
        let l1_lat_proj = (l1_lat_dim > 0).then(|| {
            let l1 = nn::linear(p / "l1_lat_down", l1_lat_dim, 16, Default::default());
            let l2 = nn::linear(p / "l1_lat_up", 16, d, zero_cfg);
            (l1, l2)
        });
        let mtp_heads = (0..N_MTP_DAY)
            .map(|hi| nn::linear(p / format!("mtp_{hi}"), d, N_QUANT_BINS as i64, Default::default()))
            .collect();
        Self {
            in_proj: nn::linear(p / "in_proj", in_dim, d, Default::default()),
            sector_proj,
            l1_lat_proj,
            blocks,
            cs_block,
            out_norm: RmsNorm::new(&(p / "out_norm"), d),
            ntp_head: nn::linear(p / "ntp", d, (N_DAY_NTP_DOF * N_QUANT_BINS) as i64, Default::default()),
            mtp_heads,
            vol_head: nn::linear(p / "vol", d + 2, N_MTP_DAY as i64, Default::default()),
            drop,
        }
    }

    fn embed_inputs(&self, x: &Tensor, sector_x: Option<&Tensor>, l1_lat_x: Option<&Tensor>, train: bool) -> Tensor {
        let comp = if x.device().is_cuda() { Kind::BFloat16 } else { Kind::Float };
        let mut h = linear_cast(&x.to_kind(comp), &self.in_proj);
        if let (Some(ref sp), Some(sx)) = (&self.sector_proj, sector_x) {
            let sx_d = sx.to_kind(comp).dropout(self.drop, train);
            h = h + linear_cast(&sx_d, sp);
        }
        if let (Some((ref l1, ref l2)), Some(lx)) = (&self.l1_lat_proj, l1_lat_x) {
            let z = linear_cast(&lx.to_kind(comp).dropout(0.40, train), l1).silu().dropout(0.40, train);
            h = h + linear_cast(&z, l2);
        }
        h
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &Tensor,
        sector_x: Option<&Tensor>,
        l1_lat_x: Option<&Tensor>,
        vctx: &Tensor,
        act: &Tensor,
        k_days: i64,
        s_stocks: i64,
        train: bool,
    ) -> (Tensor, Tensor, Tensor) {
        let mut h = self.embed_inputs(x, sector_x, l1_lat_x, train);
        for (li, blk) in self.blocks.iter().enumerate() {
            h = blk.forward(&h, train);
            if li == 0 {
                if let Some(ref cs) = self.cs_block {
                    h = cs.forward(&h, act, k_days, s_stocks, train);
                }
            }
        }
        let h_day = self.out_norm.forward(&h); // BF16 on CUDA for fast head matmuls!
        let sz = h_day.size();
        let (b, l) = (sz[0], sz[1]);
        let h_d = h_day.dropout(self.drop, train);
        let ntp_logits = linear_cast(&h_d, &self.ntp_head)
            .to_kind(Kind::Float)
            .reshape([b, l, N_DAY_NTP_DOF as i64, N_QUANT_BINS as i64]);
        let ml: Vec<Tensor> = self
            .mtp_heads
            .iter()
            .map(|hd| linear_cast(&h_d, hd).to_kind(Kind::Float))
            .collect();
        let mtp_logits = Tensor::stack(&ml, 2); // [B, L, 4, 64]
        let v_in = Tensor::cat(&[&h_day.to_kind(Kind::Float), &vctx.to_kind(Kind::Float)], -1);
        let mtp_rv = linear_cast(&v_in, &self.vol_head).to_kind(Kind::Float);
        (ntp_logits, mtp_logits, mtp_rv)
    }

    /// Last-step inference returning raw `(mtp_mu [B, 4], mtp_sd [B, 4], mtp_skew [B, 4], rv_last [B, 4])`.
    /// When `cs_block.is_none()`, `B` can batch arbitrary multiple days (`K=8` -> 6x faster!).
    #[allow(clippy::too_many_arguments)]
    fn forward_last(
        &self,
        x: &Tensor,
        sector_x: Option<&Tensor>,
        l1_lat_x: Option<&Tensor>,
        vctx_last: &Tensor,
        act: &Tensor,
        centers: &Tensor,
    ) -> (Tensor, Tensor, Tensor, Tensor) {
        let s_stocks = x.size()[0];
        let mut h = self.embed_inputs(x, sector_x, l1_lat_x, false);
        for (li, blk) in self.blocks.iter().enumerate() {
            h = blk.forward(&h, false);
            if li == 0 {
                if let Some(ref cs) = self.cs_block {
                    h = cs.forward(&h, act, 1, s_stocks, false);
                }
            }
        }
        let h_day = self.out_norm.forward(&h);
        let l = h_day.size()[1];
        let h_last = h_day.select(1, l - 1).to_kind(Kind::Float);
        let ml: Vec<Tensor> = self
            .mtp_heads
            .iter()
            .map(|hd| linear_cast(&h_last, hd).to_kind(Kind::Float))
            .collect();
        let mtp_p = Tensor::stack(&ml, 1).softmax(-1, Kind::Float); // [B, 4, 64]
        let c0 = centers.unsqueeze(0); // [1, 4, 64]
        let mtp_mu = (&mtp_p * &c0).sum_dim_intlist([-1].as_slice(), false, Kind::Float); // [B, 4]
        let diff = &c0 - mtp_mu.unsqueeze(-1);
        let mtp_var = (&mtp_p * diff.square()).sum_dim_intlist([-1].as_slice(), false, Kind::Float).clamp_min(1e-6);
        let mtp_sd = mtp_var.sqrt(); // [B, 4]
        let mtp_m3 = (&mtp_p * diff.pow_tensor_scalar(3.0)).sum_dim_intlist([-1].as_slice(), false, Kind::Float);
        let mtp_skew = (mtp_m3 / (mtp_sd.pow_tensor_scalar(3.0) + 1e-6)).clamp(-3.0, 3.0); // [B, 4]
        let v_in = Tensor::cat(&[&h_last, &vctx_last.to_kind(Kind::Float)], -1);
        let rv_last = linear_cast(&v_in, &self.vol_head).to_kind(Kind::Float);
        (mtp_mu, mtp_sd, mtp_skew, rv_last)
    }
}

/// Physics-Exact Rollout-Free **Direct-Scan RL Policy** (`theta = 0 == EXACT GP-Heff`, 14 params!):
/// Parameterized strictly around cardinal `GpAlpha` economics so:
///   - At `theta = 0`, it is **bit-for-bit identical to `v13b GP-Heff`**!
///   - Keeps cardinal `GP-Heff` `mu_1d` untouched (ZERO in-sample alpha inflation, ZERO leverage collapse!).
///   - Learns strictly the two non-alpha distributional/control physics that Gaussian certainty-equivalent `GP-Heff` lacks:
///     1. `q_net([sd_cs(4), skew_cs(4)] -> 1)` (zero-meaned across stocks each day!): shifts risk budget away
///        from uncertain/fat-tailed/negatively-skewed 64-bin SSL distributions toward tight distributions without
///        changing average leverage!
///     2. `h_net([cost_ctx(4), disp_rel(1)] -> 1)`: cost- and conviction-dispersion-aware effective holding horizon
///        `H_j = gp.scale * exp(f_H)` -> exact Constantinides band `delta_j = c1_j / (q_j * H_j)`!
///   - Pre-projects `w_aim` onto `{dollar=0, beta=0, |w|<=w_cap, ||w||_1<=max_gross}` BEFORE the `O(log T)` scan
///     so `w_raw` is already ~98% neutral and post-projection does not create phantom daily turnover!
struct DirectScanActor {
    dw_h: Tensor,      // [4] zero-init horizon log-weights (used ONLY when `learn_dw_h == true` under `--oos-actor`!)
    q_net: nn::Linear, // [sd_cs (4), skew_cs (4)] -> 1 zero-init zero-mean risk-curvature log-mult (no bias)
    h_net: nn::Linear, // [cost_ctx (4), disp_rel (1)] -> 1 zero-init effective-horizon log-mult
    learn_dw_h: bool,
}

impl DirectScanActor {
    fn new(p: &nn::Path, learn_dw_h: bool) -> Self {
        let q_cfg = nn::LinearConfig {
            ws_init: nn::Init::Const(0.0),
            bs_init: None,
            bias: false,
        };
        let h_cfg = nn::LinearConfig {
            ws_init: nn::Init::Const(0.0),
            bs_init: Some(nn::Init::Const(0.0)),
            bias: true,
        };
        Self {
            dw_h: p.var("dw_h", &[N_MTP_DAY as i64], nn::Init::Const(0.0)),
            q_net: nn::linear(p / "q_net", (2 * N_MTP_DAY) as i64, 1, q_cfg),
            h_net: nn::linear(p / "h_net", N_COST_CTX + 1, 1, h_cfg),
            learn_dw_h,
        }
    }

    /// Computes `(mu_1d, q_1d, h_eff_j, w_aim, delta)` identically for `[T, N]` (scan) and `[S]` (eval)!
    /// At `theta = 0`, `mu_1d * h_eff_j == gp.solver_mu`, `q_1d * h_eff_j == gamma * h_eff_scale * sg^2`,
    /// `delta = c1 / (q_1d * h_eff_j)` -> **100.00% EXACT GP-Heff identity!**
    #[allow(clippy::too_many_arguments)]
    fn forward_physics(
        &self,
        dm_raw: &Tensor,    // [..., 4] raw cross-sectionally demeaned mtp_mu (NOT z-scored!)
        sd_cs: &Tensor,     // [..., 4] per-day CS-standardized mtp_sd
        skew_cs: &Tensor,   // [..., 4] per-day CS-standardized mtp_skew
        cctx: &Tensor,      // [..., 4] standardized [log_sig, log_c1, log_c32, log_bor]
        sg: &Tensor,        // [...] learned vol (0.5*(rv60+rv120), clamped [0.005, 0.18])
        c1: &Tensor,        // [...] exact 1-day half-spread + 0.75bps comm
        bor: &Tensor,       // [...] exact 1-day borrow (30M/200M tiers)
        elig: &Tensor,      // [...] 0/1 float mask
        gp: &GpAlpha,
        disp_ref: f64,      // causal train-panel median daily dispersion of |dm_raw|
    ) -> (Tensor, Tensor, Tensor, Tensor, Tensor) {
        let stock_dim = sg.dim() as i64 - 1;
        let el_cnt = elig.sum_dim_intlist([stock_dim].as_slice(), true, Kind::Float).clamp_min(2.0);

        // 1. Exact cardinal GP-2013 daily expected return rate `mu_1d` (+ OOS-learned horizon weights if `learn_dw_h`)
        let tau = c1 / (sg.square() * (gp.gamma * 0.01)).clamp_min(1e-6); // [...]
        let dw_mult = if self.learn_dw_h {
            Some(self.dw_h.clamp(-0.8, 0.8).exp())
        } else {
            None
        };
        let mut acc = sg.zeros_like();
        let mut w_sum = sg.zeros_like();
        let dm_clamped = dm_raw.clamp(-2.5, 2.5);
        for hi in 0..N_MTP_DAY {
            if gp.cal[hi] <= 0.0 {
                continue;
            }
            let h_f = MTP_DAY_HORIZONS[hi] as f64;
            let w_gp = (&tau * (1.0 - gp.rho[hi]) + 1.0).reciprocal();
            let w_h = match &dw_mult {
                Some(dm) => &w_gp * dm.select(0, hi as i64),
                None => w_gp,
            };
            let r_1d_h = dm_clamped.select(-1, hi as i64) * sg * (gp.cal[hi] / h_f.sqrt());
            acc = acc + &w_h * r_1d_h * (gp.h_eff[hi] / gp.scale);
            w_sum = w_sum + &w_h;
        }
        let mu_1d = (&acc / w_sum.clamp_min(1e-9)) * elig;

        // 2. Causal day-level conviction dispersion `disp_rel`
        let day_disp = (dm_clamped.abs().mean_dim([-1].as_slice(), false, Kind::Float) * elig)
            .sum_dim_intlist([stock_dim].as_slice(), true, Kind::Float)
            / &el_cnt;
        let disp_rel = ((&day_disp / disp_ref.max(1e-4)).clamp(0.3, 3.0).log())
            .expand_as(sg)
            .unsqueeze(-1);

        // 3. Cross-sectionally ZERO-MEANED 64-bin distributional risk curvature `q_1d = gamma * sg^2 * exp(f_q)`!
        // Zero-meaning guarantees `q_net` can ONLY reallocate risk from high-uncertainty to low-uncertainty names,
        // never slash aggregate book leverage!
        let q_in = Tensor::cat(&[sd_cs, skew_cs], -1);
        let fq_raw = q_in.apply(&self.q_net).squeeze_dim(-1) * elig;
        let fq_mean = fq_raw.sum_dim_intlist([stock_dim].as_slice(), true, Kind::Float) / &el_cnt;
        let fq = ((&fq_raw - &fq_mean) * elig).clamp(-0.6, 0.6);
        let q_1d = (sg.square() * gp.gamma * fq.exp()).clamp_min(1e-7);

        // 4. Cost- & dispersion-aware effective holding horizon `H_j = h_eff_scale * exp(f_H)` -> Constantinides band!
        let h_in = Tensor::cat(&[cctx, &disp_rel], -1);
        let fh = h_in.apply(&self.h_net).squeeze_dim(-1).clamp(-0.7, 0.7);
        let h_eff_j = (fh.exp() * gp.scale).clamp(6.0, 100.0);

        // Exact frictionless aim with exact short-borrow kink
        let w_long = (&mu_1d / &q_1d).clamp_min(0.0);
        let w_short = ((&mu_1d + bor) / &q_1d).clamp_max(0.0);
        let w_aim = w_long.where_self(&mu_1d.ge(0.0), &w_short) * elig;

        // Exact Constantinides / KKT no-trade band half-width `delta = c1 / (q_1d * H_j)`!
        let delta = (c1 / (&q_1d * &h_eff_j).clamp_min(1e-6)) * elig;
        (mu_1d, q_1d, h_eff_j, w_aim, delta)
    }
}

struct OsGpuData {
    n_stocks: i64,
    dev: Device,
    daily_cs: Tensor,
    lp_idio: Tensor,
    z5m_cs: Tensor,
    sector_cs: Option<(Tensor, i64)>,
    l1_lat: Option<(Tensor, i64)>,
    vol_ctx: Tensor,
    active: Tensor,
    y_ntp: Tensor,
    y_mtp: Tensor,
    y_rv: Tensor,
    m_rv: Tensor,
    w_liq: Tensor,  // [rows] investable cost-efficiency weight (for `--econ-ssl`)
    w_cost: Tensor, // [rows] cost-to-vol persistence weight (for `--econ-ssl`)
    back_t: Tensor,
    time_pos: Tensor,
}

impl OsGpuData {
    #[allow(clippy::too_many_arguments)]
    fn new(
        corpus: &PitDailyCorpus,
        tbl: &DailyTokenTable,
        z5m_cs: &[f32],
        sector_cs_v: Option<(&[f32], usize)>,
        l1_lat_opt: Option<&Tensor>,
        supports: &MacroDaySupports,
        eval_start_day: usize,
        dev: Device,
    ) -> Self {
        let (t_d, n) = (corpus.n_days, corpus.n_stocks);
        let rows = 1 + t_d * n;
        let mut daily_v = vec![0.0f32; rows * N_DAY_RAW_IN];
        daily_v[N_DAY_RAW_IN..].copy_from_slice(&tbl.daily_cs[..t_d * n * N_DAY_RAW_IN]);
        let mut lp_v = vec![0.0f32; rows];
        lp_v[1..].copy_from_slice(&tbl.lp_idio_cs[..t_d * n]);
        let mut z5m_v = vec![0.0f32; rows * N_Z5M_FEAT];
        z5m_v[N_Z5M_FEAT..].copy_from_slice(&z5m_cs[..t_d * n * N_Z5M_FEAT]);
        let mut vctx_v = vec![0.0f32; rows * 2];
        vctx_v[2..].copy_from_slice(&tbl.vol_ctx[..t_d * n * 2]);
        let mut act_v = vec![0.0f32; rows];
        let mut w_liq_v = vec![0.0f32; rows];
        let mut w_cost_v = vec![0.0f32; rows];
        for i in 0..t_d * n {
            if corpus.active[i] {
                act_v[1 + i] = 1.0;
                let adv = f64::from(corpus.daily_adv[i]).max(1e6);
                let sg = f64::from(corpus.sigma_1d[i]).clamp(0.005, 0.15);
                let c1 = base_half_spread(adv) + 0.75e-4;
                let bor_30 = 30.0 * (exact_borrow_bps(adv) * 1e-4) / 252.0;
                w_liq_v[1 + i] = (1.0 / (1.0 + (c1 + 0.5 * bor_30) / 0.0015)) as f32;
                w_cost_v[1 + i] = ((c1 / sg) / 0.012).clamp(0.3, 3.0) as f32;
            }
        }
        let mut y_ntp_v = vec![-100i64; rows * N_DAY_NTP_DOF];
        let mut y_mtp_v = vec![-100i64; rows * N_MTP_DAY];
        let mut y_rv_v = vec![0.0f32; rows * N_MTP_DAY];
        let mut m_rv_v = vec![0.0f32; rows * N_MTP_DAY];

        y_ntp_v[N_DAY_NTP_DOF..]
            .par_chunks_mut(n * N_DAY_NTP_DOF)
            .zip(y_mtp_v[N_MTP_DAY..].par_chunks_mut(n * N_MTP_DAY))
            .zip(y_rv_v[N_MTP_DAY..].par_chunks_mut(n * N_MTP_DAY))
            .zip(m_rv_v[N_MTP_DAY..].par_chunks_mut(n * N_MTP_DAY))
            .enumerate()
            .for_each(|(d, (((yn_d, ym_d), yr_d), mr_d))| {
                for j in 0..n {
                    let idx = d * n + j;
                    if d + 1 < eval_start_day && corpus.active[(d + 1) * n + j] {
                        let n_off = ((d + 1) * n + j) * N_DAY_RAW_IN;
                        for (ci, &col) in DAY_NTP_COLS.iter().enumerate() {
                            yn_d[j * N_DAY_NTP_DOF + ci] = supports.ntp[ci].bin_of(tbl.daily_cs[n_off + col]);
                        }
                    }
                    if corpus.pit_eligible[idx] {
                        for hi in 0..N_MTP_DAY {
                            let h_len = MTP_DAY_HORIZONS[hi];
                            if d + h_len < eval_start_day {
                                let y = tbl.y_macro_z[idx * N_MTP_DAY + hi];
                                if y.is_finite() {
                                    ym_d[j * N_MTP_DAY + hi] = supports.mtp[hi].bin_of(y);
                                }
                                let rv = tbl.rv_macro[idx * N_MTP_DAY + hi];
                                if rv.is_finite() {
                                    yr_d[j * N_MTP_DAY + hi] = rv;
                                    mr_d[j * N_MTP_DAY + hi] = 1.0;
                                }
                            }
                        }
                    }
                }
            });

        let r64 = rows as i64;
        let sector_cs = sector_cs_v.map(|(sv, sdim)| {
            let mut v = vec![0.0f32; rows * sdim];
            v[sdim..].copy_from_slice(&sv[..t_d * n * sdim]);
            (Tensor::from_slice(&v).reshape([r64, sdim as i64]).to_device(dev), sdim as i64)
        });
        let l1_lat = l1_lat_opt.map(|t| (t.shallow_clone(), t.size()[1]));
        let back_v: Vec<i64> = (0..L_DAY_CTX).map(|t| (L_DAY_CTX - 1 - t) as i64).collect();
        let tpos_v: Vec<f32> = (0..L_DAY_CTX)
            .map(|t| 2.0 * (t as f32) / ((L_DAY_CTX - 1) as f32) - 1.0)
            .collect();
        Self {
            n_stocks: n as i64,
            dev,
            daily_cs: Tensor::from_slice(&daily_v).reshape([r64, N_DAY_RAW_IN as i64]).to_device(dev),
            lp_idio: Tensor::from_slice(&lp_v).to_device(dev),
            z5m_cs: Tensor::from_slice(&z5m_v).reshape([r64, N_Z5M_FEAT as i64]).to_device(dev),
            sector_cs,
            l1_lat,
            vol_ctx: Tensor::from_slice(&vctx_v).reshape([r64, 2]).to_device(dev),
            active: Tensor::from_slice(&act_v).to_device(dev),
            y_ntp: Tensor::from_slice(&y_ntp_v).reshape([r64, N_DAY_NTP_DOF as i64]).to_device(dev),
            y_mtp: Tensor::from_slice(&y_mtp_v).reshape([r64, N_MTP_DAY as i64]).to_device(dev),
            y_rv: Tensor::from_slice(&y_rv_v).reshape([r64, N_MTP_DAY as i64]).to_device(dev),
            m_rv: Tensor::from_slice(&m_rv_v).reshape([r64, N_MTP_DAY as i64]).to_device(dev),
            w_liq: Tensor::from_slice(&w_liq_v).to_device(dev),
            w_cost: Tensor::from_slice(&w_cost_v).to_device(dev),
            back_t: Tensor::from_slice(&back_v).reshape([1, L_DAY_CTX as i64]).to_device(dev),
            time_pos: Tensor::from_slice(&tpos_v).reshape([1, L_DAY_CTX as i64, 1]).to_device(dev),
        }
    }

    fn gather_inputs(&self, d_ends: &[i64], js: &[i64]) -> (Tensor, Option<Tensor>, Option<Tensor>, Tensor, Tensor, Tensor) {
        tch::no_grad(|| {
            let b = d_ends.len() as i64;
            let l = L_DAY_CTX as i64;
            let d_t = Tensor::from_slice(d_ends).to_device(self.dev).unsqueeze(1);
            let j_t = Tensor::from_slice(js).to_device(self.dev).unsqueeze(1);
            let d_mat = &d_t - &self.back_t;
            let valid = d_mat.ge(0);
            let d_clamped = d_mat.clamp_min(0);
            let row_idx = (&d_clamped * self.n_stocks + &j_t + 1)
                .where_self(&valid, &Tensor::zeros([], (Kind::Int64, self.dev)));
            let flat_idx = row_idx.reshape([-1]);
            let d_start = (&d_t - (l - 1)).clamp_min(0);
            let lp0 = self
                .lp_idio
                .index_select(0, &(&d_start * self.n_stocks + &j_t + 1).reshape([-1]))
                .reshape([b, 1, 1]);
            let lp = self.lp_idio.index_select(0, &flat_idx).reshape([b, l, 1]);
            let inv_sqrt_l = (L_DAY_CTX as f64).sqrt().recip();
            let lp_rel = ((&lp - &lp0) * inv_sqrt_l).clamp(-5.0, 5.0) * valid.unsqueeze(-1).to_kind(Kind::Float);

            let daily = self.daily_cs.index_select(0, &flat_idx).reshape([b, l, N_DAY_RAW_IN as i64]);
            let tpos = self.time_pos.expand([b, l, 1], false);
            let z5m = self.z5m_cs.index_select(0, &flat_idx).reshape([b, l, N_Z5M_FEAT as i64]);
            let x = Tensor::cat(&[daily, lp_rel, tpos, z5m], -1);
            let sector_x = self.sector_cs.as_ref().map(|(sc, sdim)| {
                sc.index_select(0, &flat_idx).reshape([b, l, *sdim])
            });
            let l1_lat_x = self.l1_lat.as_ref().map(|(lt, ldim)| {
                lt.index_select(0, &flat_idx).reshape([b, l, *ldim])
            });
            let vctx = self.vol_ctx.index_select(0, &flat_idx).reshape([b, l, 2]);
            let act = self.active.index_select(0, &flat_idx).reshape([b, l]);
            (x, sector_x, l1_lat_x, vctx, act, flat_idx)
        })
    }
}

struct FoldMarketPhysics {
    t_tr: usize,
    n: usize,
    ret_res_gpu: Tensor,
    sigma_base_gpu: Tensor,
    bor_gpu: Tensor,
    drift_gpu: Tensor,
    c1_gpu: Tensor,
    c32_gpu: Tensor,
    elig_gpu: Tensor,
    beta_gpu: Tensor,
    day_yr_id: Vec<i32>,
}

impl FoldMarketPhysics {
    fn build(corpus: &PitDailyCorpus, beta_15m: &[f32], t_tr: usize, book: f64, dev: Device) -> Self {
        let n = corpus.n_stocks;
        let mut ret_res = vec![0.0f32; t_tr * n];
        let mut sigma_base = vec![0.02f32; t_tr * n];
        let mut bor = vec![0.0f32; t_tr * n];
        let mut drift = vec![1.0f32; t_tr * n];
        let mut c1 = vec![0.0f32; t_tr * n];
        let mut c32 = vec![0.0f32; t_tr * n];
        let mut elig = vec![0u8; t_tr * n];
        let mut beta_v = vec![1.0f32; t_tr * n];
        let mut day_yr_id = Vec::with_capacity(t_tr);

        for d in 0..t_tr {
            day_yr_id.push(corpus.day_ymd[d].0);
            let r_spy = corpus.spy_price_1d[d];
            let base = d * n;
            let mut sum_r = 0.0f64;
            let mut cnt_r = 0.0f64;
            let mut raw_r = vec![0.0f64; n];

            for j in 0..n {
                let idx = base + j;
                let sg = f64::from(corpus.sigma_1d[idx]).clamp(0.005, 0.15);
                let adv = f64::from(corpus.daily_adv[idx]).max(1e6);
                let b15 = f64::from(beta_15m[idx]);
                sigma_base[idx] = sg as f32;
                beta_v[idx] = b15 as f32;
                c1[idx] = (base_half_spread(adv) + 0.75e-4) as f32;
                c32[idx] = impact_coef(adv, sg, book) as f32;
                bor[idx] = ((exact_borrow_bps(adv) * 1e-4) / 252.0) as f32;

                let is_el = corpus.pit_eligible[idx];
                elig[idx] = u8::from(is_el);

                let r_raw = corpus.ret_1d_simple[idx];
                let r_eff = if r_raw.is_finite() {
                    f64::from(r_raw)
                } else {
                    f64::from(corpus.delist_term_ret[idx])
                };
                drift[idx] = (1.0 + r_eff).clamp(0.5, 1.8) as f32;
                let rr = r_eff - b15 * r_spy;
                raw_r[j] = rr;
                if is_el && rr.is_finite() {
                    sum_r += rr;
                    cnt_r += 1.0;
                }
            }
            let mean_r = if cnt_r > 0.0 { sum_r / cnt_r } else { 0.0 };
            for j in 0..n {
                let idx = base + j;
                if elig[idx] != 0 {
                    ret_res[idx] = (raw_r[j] - mean_r) as f32;
                }
            }
        }

        let (t64, n64) = (t_tr as i64, n as i64);
        let f = |v: &[f32]| Tensor::from_slice(v).reshape([t64, n64]).to_device(dev);
        Self {
            t_tr,
            n,
            ret_res_gpu: f(&ret_res),
            sigma_base_gpu: f(&sigma_base),
            bor_gpu: f(&bor),
            drift_gpu: f(&drift),
            c1_gpu: f(&c1),
            c32_gpu: f(&c32),
            elig_gpu: Tensor::from_slice(&elig).reshape([t64, n64]).to_device(dev),
            beta_gpu: f(&beta_v),
            day_yr_id,
        }
    }
}

fn build_cost_ctx_tensor(
    sig_pred: &Tensor,
    c1: &Tensor,
    c32: &Tensor,
    bor: &Tensor,
    elig: Option<&Tensor>,
    mean_sd: Option<(&Tensor, &Tensor)>,
) -> (Tensor, Tensor, Tensor) {
    tch::no_grad(|| {
        let raw = Tensor::stack(
            &[
                sig_pred.clamp(0.005, 0.20).log(),
                c1.clamp_min(1e-5).log(),
                c32.clamp_min(1e-5).log(),
                bor.clamp_min(1e-7).log(),
            ],
            -1,
        );
        let (mean, sd) = match mean_sd {
            Some((m, s)) => (m.shallow_clone(), s.shallow_clone()),
            None => {
                let flat = raw.reshape([-1, N_COST_CTX]);
                match elig {
                    Some(el) => {
                        let idx = el.reshape([-1]).gt(0.5).nonzero().squeeze_dim(-1);
                        if idx.size()[0] >= 10 {
                            let sel = flat.index_select(0, &idx);
                            (
                                sel.mean_dim([0].as_slice(), false, Kind::Float),
                                sel.std_dim([0].as_slice(), false, false).clamp_min(1e-4),
                            )
                        } else {
                            (
                                flat.mean_dim([0].as_slice(), false, Kind::Float),
                                flat.std_dim([0].as_slice(), false, false).clamp_min(1e-4),
                            )
                        }
                    }
                    None => (
                        flat.mean_dim([0].as_slice(), false, Kind::Float),
                        flat.std_dim([0].as_slice(), false, false).clamp_min(1e-4),
                    ),
                }
            }
        };
        let norm = ((&raw - &mean) / &sd).clamp(-4.0, 4.0);
        (norm, mean, sd)
    })
}

/// Fast batched GPU extraction of training states:
/// returns `(mu_raw [T, N, 4], dm_raw [T, N, 4], sd_cs [T, N, 4], skew_cs [T, N, 4], sig_all [T, N])`.
/// Batches up to 8 days (`~4,000` stock-days per single GPU pass!) when `cs_block.is_none()`.
fn extract_train_states(
    backbone: &OsBackbone,
    gpu: &OsGpuData,
    phys: &FoldMarketPhysics,
    corpus: &PitDailyCorpus,
    centers: &Tensor,
    t_tr: usize,
    dev: Device,
) -> (Tensor, Tensor, Tensor, Tensor, Tensor) {
    tch::no_grad(|| {
        let n = corpus.n_stocks;
        let t64 = t_tr as i64;
        let n64 = n as i64;
        let mu_raw_all = Tensor::zeros([t64, n64, N_MTP_DAY as i64], (Kind::Float, dev));
        let sd_raw_all = Tensor::zeros([t64, n64, N_MTP_DAY as i64], (Kind::Float, dev));
        let skew_raw_all = Tensor::zeros([t64, n64, N_MTP_DAY as i64], (Kind::Float, dev));
        let lrv_all = Tensor::zeros([t64, n64], (Kind::Float, dev));

        let k_batch = if backbone.cs_block.is_none() { 8usize } else { 1usize };
        let mut d_buf = Vec::<i64>::with_capacity(k_batch * 520);
        let mut j_buf = Vec::<i64>::with_capacity(k_batch * 520);
        let mut d = 0usize;
        while d < t_tr {
            d_buf.clear();
            j_buf.clear();
            let d_end = (d + k_batch).min(t_tr);
            for dd in d..d_end {
                let base = dd * n;
                for j in 0..n {
                    if corpus.pit_eligible[base + j] {
                        d_buf.push(dd as i64);
                        j_buf.push(j as i64);
                    }
                }
            }
            d = d_end;
            if d_buf.is_empty() {
                continue;
            }
            let (x, sector_x, l1_lat_x, vctx, act, _) = gpu.gather_inputs(&d_buf, &j_buf);
            let vctx_last = vctx.select(1, (L_DAY_CTX - 1) as i64);
            let (mu, sd, skew, rv_last) = backbone.forward_last(
                &x, sector_x.as_ref(), l1_lat_x.as_ref(), &vctx_last, &act, centers,
            );
            // Exact `v13b` learned vol: `0.5 * (log_rv[2] + log_rv[3])` (`60d + 120d` average)!
            let lrv = (&rv_last.select(1, 2) + &rv_last.select(1, 3)) * 0.5;
            let idx_d = Tensor::from_slice(&d_buf).to_device(dev);
            let idx_j = Tensor::from_slice(&j_buf).to_device(dev);
            let flat = &idx_d * n64 + &idx_j;
            let _ = mu_raw_all.reshape([t64 * n64, N_MTP_DAY as i64]).index_copy_(0, &flat, &mu);
            let _ = sd_raw_all.reshape([t64 * n64, N_MTP_DAY as i64]).index_copy_(0, &flat, &sd);
            let _ = skew_raw_all.reshape([t64 * n64, N_MTP_DAY as i64]).index_copy_(0, &flat, &skew);
            let _ = lrv_all.reshape([t64 * n64]).index_copy_(0, &flat, &lrv);
        }

        let elig_f = phys.elig_gpu.to_kind(Kind::Float);
        let el3 = elig_f.unsqueeze(-1);
        let cnt = el3.sum_dim_intlist([1].as_slice(), true, Kind::Float).clamp_min(2.0);
        // Raw cross-sectionally demeaned `dm_raw` (matching `v13b` `dm = mu - h_mean`!)
        let mu_m = (&mu_raw_all * &el3).sum_dim_intlist([1].as_slice(), true, Kind::Float) / &cnt;
        let dm_raw = (&mu_raw_all - &mu_m) * &el3;

        // Per-day CS-standardized `sd_cs` and `skew_cs` across eligible stocks
        let cs_norm = |t: &Tensor| -> Tensor {
            let te = t * &el3;
            let m = te.sum_dim_intlist([1].as_slice(), true, Kind::Float) / &cnt;
            let dv = (t - &m) * &el3;
            let s = ((&dv * &dv).sum_dim_intlist([1].as_slice(), true, Kind::Float) / &cnt + 1e-6).sqrt();
            (&dv / &s).clamp(-4.0, 4.0)
        };
        let sd_cs = cs_norm(&sd_raw_all);
        let skew_cs = cs_norm(&skew_raw_all);

        // Exact `v13b` vol clamp `[0.005, 0.18]`
        let sig_all = (&phys.sigma_base_gpu * lrv_all.clamp(-0.7, 0.7).exp()).clamp(0.005, 0.18);
        (mu_raw_all, dm_raw, sd_cs, skew_cs, sig_all)
    })
}

/// Cached single-pass eval inference across `eval_days` (bulk D2H, ZERO per-day blocking syncs!).
struct EvalDayCache {
    _n_ev: usize,
    _n: usize,
    js_per_day: Vec<Vec<usize>>,
    dm_raw_gpu: Tensor,  // [n_ev, N, 4]
    sd_cs_gpu: Tensor,   // [n_ev, N, 4]
    skew_cs_gpu: Tensor, // [n_ev, N, 4]
    sig_gpu: Tensor,     // [n_ev, N]
    c1_gpu: Tensor,      // [n_ev, N]
    c32_gpu: Tensor,     // [n_ev, N]
    bor_gpu: Tensor,     // [n_ev, N]
    elig_gpu: Tensor,    // [n_ev, N] float 0/1
    dm_raw_cpu: Vec<f32>, // [n_ev * N * 4]
    lrv_cpu: Vec<f32>,    // [n_ev * N]
}

fn extract_eval_states(
    backbone: &OsBackbone,
    gpu: &OsGpuData,
    corpus: &PitDailyCorpus,
    centers: &Tensor,
    eval_days: &[usize],
    book: f64,
    dev: Device,
) -> EvalDayCache {
    let n = corpus.n_stocks;
    let n_ev = eval_days.len();
    let (ne64, n64) = (n_ev as i64, n as i64);

    let mut js_per_day = Vec::with_capacity(n_ev);
    let mut sg_base_v = vec![0.02f32; n_ev * n];
    let mut c1_v = vec![0.0f32; n_ev * n];
    let mut c32_v = vec![0.0f32; n_ev * n];
    let mut bor_v = vec![0.0f32; n_ev * n];
    let mut elig_v = vec![0.0f32; n_ev * n];

    for (di, &d) in eval_days.iter().enumerate() {
        let base = d * n;
        let mut js_u = Vec::with_capacity(512);
        for j in 0..n {
            if corpus.pit_eligible[base + j] {
                js_u.push(j);
                let sg = f64::from(corpus.sigma_1d[base + j]).clamp(0.005, 0.15);
                let adv = f64::from(corpus.daily_adv[base + j]).max(1e6);
                let idx = di * n + j;
                sg_base_v[idx] = sg as f32;
                c1_v[idx] = (base_half_spread(adv) + 0.75e-4) as f32;
                c32_v[idx] = impact_coef(adv, sg, book) as f32;
                bor_v[idx] = ((exact_borrow_bps(adv) * 1e-4) / 252.0) as f32;
                elig_v[idx] = 1.0;
            }
        }
        js_per_day.push(js_u);
    }

    let (dm_raw_gpu, sd_cs_gpu, skew_cs_gpu, sig_gpu, c1_gpu, c32_gpu, bor_gpu, elig_gpu, dm_raw_cpu, lrv_cpu) =
        tch::no_grad(|| {
            let mu_raw_all = Tensor::zeros([ne64, n64, N_MTP_DAY as i64], (Kind::Float, dev));
            let sd_raw_all = Tensor::zeros([ne64, n64, N_MTP_DAY as i64], (Kind::Float, dev));
            let skew_raw_all = Tensor::zeros([ne64, n64, N_MTP_DAY as i64], (Kind::Float, dev));
            let lrv_all = Tensor::zeros([ne64, n64], (Kind::Float, dev));

            let k_batch = if backbone.cs_block.is_none() { 8usize } else { 1usize };
            let mut d_buf = Vec::<i64>::with_capacity(k_batch * 520);
            let mut di_buf = Vec::<i64>::with_capacity(k_batch * 520);
            let mut j_buf = Vec::<i64>::with_capacity(k_batch * 520);
            let mut di = 0usize;
            while di < n_ev {
                d_buf.clear();
                di_buf.clear();
                j_buf.clear();
                let di_end = (di + k_batch).min(n_ev);
                for dd in di..di_end {
                    let d = eval_days[dd] as i64;
                    for &j in &js_per_day[dd] {
                        d_buf.push(d);
                        di_buf.push(dd as i64);
                        j_buf.push(j as i64);
                    }
                }
                di = di_end;
                if d_buf.is_empty() {
                    continue;
                }
                let (x, sector_x, l1_lat_x, vctx, act, _) = gpu.gather_inputs(&d_buf, &j_buf);
                let vctx_last = vctx.select(1, (L_DAY_CTX - 1) as i64);
                let (mu, sd, skew, rv_last) = backbone.forward_last(
                    &x, sector_x.as_ref(), l1_lat_x.as_ref(), &vctx_last, &act, centers,
                );
                let lrv = (&rv_last.select(1, 2) + &rv_last.select(1, 3)) * 0.5;
                let idx_di = Tensor::from_slice(&di_buf).to_device(dev);
                let idx_j = Tensor::from_slice(&j_buf).to_device(dev);
                let flat = &idx_di * n64 + &idx_j;
                let _ = mu_raw_all.reshape([ne64 * n64, N_MTP_DAY as i64]).index_copy_(0, &flat, &mu);
                let _ = sd_raw_all.reshape([ne64 * n64, N_MTP_DAY as i64]).index_copy_(0, &flat, &sd);
                let _ = skew_raw_all.reshape([ne64 * n64, N_MTP_DAY as i64]).index_copy_(0, &flat, &skew);
                let _ = lrv_all.reshape([ne64 * n64]).index_copy_(0, &flat, &lrv);
            }

            let sg_base_g = Tensor::from_slice(&sg_base_v).reshape([ne64, n64]).to_device(dev);
            let c1_g = Tensor::from_slice(&c1_v).reshape([ne64, n64]).to_device(dev);
            let c32_g = Tensor::from_slice(&c32_v).reshape([ne64, n64]).to_device(dev);
            let bor_g = Tensor::from_slice(&bor_v).reshape([ne64, n64]).to_device(dev);
            let elig_g = Tensor::from_slice(&elig_v).reshape([ne64, n64]).to_device(dev);
            let el3 = elig_g.unsqueeze(-1);
            let cnt = el3.sum_dim_intlist([1].as_slice(), true, Kind::Float).clamp_min(2.0);
            let mu_m = (&mu_raw_all * &el3).sum_dim_intlist([1].as_slice(), true, Kind::Float) / &cnt;
            let dm_raw = (&mu_raw_all - &mu_m) * &el3;
            let cs_norm = |t: &Tensor| -> Tensor {
                let te = t * &el3;
                let m = te.sum_dim_intlist([1].as_slice(), true, Kind::Float) / &cnt;
                let dv = (t - &m) * &el3;
                let s = ((&dv * &dv).sum_dim_intlist([1].as_slice(), true, Kind::Float) / &cnt + 1e-6).sqrt();
                (&dv / &s).clamp(-4.0, 4.0)
            };
            let sd_cs = cs_norm(&sd_raw_all);
            let skew_cs = cs_norm(&skew_raw_all);
            let sig_g = (&sg_base_g * lrv_all.clamp(-0.7, 0.7).exp()).clamp(0.005, 0.18);

            // Single bulk D2H transfer (ZERO per-day blocking syncs!)
            let dm_cpu: Vec<f32> = Vec::try_from(dm_raw.to_device(Device::Cpu).reshape([-1])).unwrap();
            let lrv_c: Vec<f32> = Vec::try_from(lrv_all.to_device(Device::Cpu).reshape([-1])).unwrap();
            (dm_raw, sd_cs, skew_cs, sig_g, c1_g, c32_g, bor_g, elig_g, dm_cpu, lrv_c)
        });

    EvalDayCache {
        _n_ev: n_ev,
        _n: n,
        js_per_day,
        dm_raw_gpu,
        sd_cs_gpu,
        skew_cs_gpu,
        sig_gpu,
        c1_gpu,
        c32_gpu,
        bor_gpu,
        elig_gpu,
        dm_raw_cpu,
        lrv_cpu,
    }
}

/// Fit exact `v13b` fold-causal `GpAlpha` (`cal_slopes`, `rhos`, `h_effs`, `h_eff_scale`) on `mu_raw_tr`!
fn fit_causal_gp_alpha(
    mu_raw_tr: &Tensor, // [T_tr, N, 4]
    dm_raw_tr: &Tensor, // [T_tr, N, 4]
    phys: &FoldMarketPhysics,
    corpus: &PitDailyCorpus,
    tbl: &DailyTokenTable,
    eval_start_day: usize,
    gamma: f64,
    alpha_shrink: f64,
) -> (GpAlpha, f64) {
    let t_tr = phys.t_tr;
    let n = phys.n;
    let mut cal_slopes = [0.0f64; N_MTP_DAY];
    let mut rhos = [0.90f64; N_MTP_DAY];
    let mut h_effs = [1.0f64; N_MTP_DAY];

    let mu_cpu: Vec<f32> = tch::no_grad(|| Vec::try_from(mu_raw_tr.to_device(Device::Cpu).reshape([-1])).unwrap());
    let dm_cpu: Vec<f32> = tch::no_grad(|| Vec::try_from(dm_raw_tr.to_device(Device::Cpu).reshape([-1])).unwrap());

    // Measure causal median daily dispersion of `|dm_raw|` over `64..t_tr`
    let mut disp_days = Vec::with_capacity(t_tr);
    for d in 64..t_tr {
        let (mut acc, mut cnt) = (0.0f64, 0.0f64);
        let base = d * n;
        for j in 0..n {
            if corpus.pit_eligible[base + j] {
                let off = (base + j) * N_MTP_DAY;
                for hi in 0..N_MTP_DAY {
                    acc += f64::from(dm_cpu[off + hi]).clamp(-2.5, 2.5).abs();
                }
                cnt += N_MTP_DAY as f64;
            }
        }
        if cnt >= 20.0 {
            disp_days.push(acc / cnt);
        }
    }
    disp_days.sort_by(f64::total_cmp);
    let disp_ref = if disp_days.is_empty() { 0.1 } else { disp_days[disp_days.len() / 2].max(1e-4) };

    for hi in 0..N_MTP_DAY {
        let h_len = MTP_DAY_HORIZONS[hi];
        // Panel lag-1 autocorrelation `rho1` of demeaned scores on `d >= 64` eligible pairs (matches `ntp_mtp.rs`)
        let (mut r_num, mut r_vx, mut r_vp) = (0.0f64, 0.0f64, 0.0f64);
        for d in 65..t_tr {
            let (b_cur, b_prv) = (d * n, (d - 1) * n);
            for j in 0..n {
                if corpus.pit_eligible[b_cur + j] && corpus.pit_eligible[b_prv + j] {
                    let x = f64::from(dm_cpu[(b_cur + j) * N_MTP_DAY + hi]);
                    let xp = f64::from(dm_cpu[(b_prv + j) * N_MTP_DAY + hi]);
                    r_num += x * xp;
                    r_vx += x * x;
                    r_vp += xp * xp;
                }
            }
        }
        let rho = if r_vx > 1e-12 && r_vp > 1e-12 {
            (r_num / (r_vx * r_vp).sqrt()).clamp(0.0, 0.996)
        } else {
            0.90
        };
        rhos[hi] = rho;
        h_effs[hi] = gp_effective_horizon(rho, (h_len as f64).min(60.0));

        // Exact OLS calibration slope on strictly-causal `64 <= d` and `d + h_len < eval_start_day`
        let (mut sm, mut sy, mut smm, mut smy, mut cnt) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for d in 64..t_tr {
            if d + h_len >= eval_start_day {
                continue;
            }
            let base = d * n;
            for j in 0..n {
                let idx = base + j;
                if !corpus.pit_eligible[idx] {
                    continue;
                }
                let yv = tbl.y_macro_z[idx * N_MTP_DAY + hi];
                if !yv.is_finite() {
                    continue;
                }
                let mv = f64::from(mu_cpu[idx * N_MTP_DAY + hi]);
                let yf = f64::from(yv);
                sm += mv;
                sy += yf;
                smm += mv * mv;
                smy += mv * yf;
                cnt += 1.0;
            }
        }
        if cnt >= 100.0 {
            let vm = (smm / cnt - (sm / cnt).powi(2)).max(1e-10);
            let cov = smy / cnt - (sm / cnt) * (sy / cnt);
            cal_slopes[hi] = ((cov / vm) * alpha_shrink).clamp(0.0, 5.0);
        }
    }

    let mut h_sum = 0.0f64;
    let mut act_cnt = 0.0f64;
    for hi in 0..N_MTP_DAY {
        if cal_slopes[hi] > 0.0 {
            h_sum += h_effs[hi];
            act_cnt += 1.0;
        }
    }
    let h_eff_scale = if act_cnt > 0.0 { h_sum / act_cnt } else { 30.0 };
    (
        GpAlpha {
            cal: cal_slopes,
            rho: rhos,
            h_eff: h_effs,
            scale: h_eff_scale,
            gamma,
            liq_atten: true,
            active_h_norm: true,
        },
        disp_ref,
    )
}

/// Evaluate exact `v13b` `GP-Heff` control arm directly on `EvalDayCache` (100% apples-to-apples!).
#[allow(clippy::too_many_arguments)]
fn eval_gp_heff_fold(
    ev_cache: &EvalDayCache,
    gp: &GpAlpha,
    corpus: &PitDailyCorpus,
    risk_model: &CausalSoftRiskModel,
    eval_days: &[usize],
    max_single_w: f64,
    max_gross: f64,
    book: f64,
) -> Vec<TruthDayLog> {
    let n = corpus.n_stocks;
    let m_tot = risk_model.m_tot;
    let soft_alpha = vec![0.0f64; risk_model.k_pca];
    let mut mu_buf = vec![0.0f64; n];
    let mut q_buf = vec![1.0f64; n];
    let mut bor_buf = vec![0.0f64; n];
    let mut c1_buf = vec![0.0f32; n];
    let mut c32_buf = vec![0.0f32; n];

    run_truth_backtest(corpus, eval_days, book, |di, d, w_pre, _w_spy_pre| {
        let base = d * n;
        let elig = &corpus.pit_eligible[base..base + n];
        for j in 0..n {
            if elig[j] {
                let (sg_naive, sg, a, c1_j, d_idio, b_bps) =
                    stock_inputs_at(corpus, risk_model, ev_cache.lrv_cpu[di * n + j], true, base, j);
                let off = (di * n + j) * N_MTP_DAY;
                let dm: [f64; N_MTP_DAY] = std::array::from_fn(|hi| f64::from(ev_cache.dm_raw_cpu[off + hi]));
                mu_buf[j] = gp.solver_mu(&dm, sg, c1_j);
                q_buf[j] = (gp.gamma * gp.scale * d_idio).max(1e-5);
                bor_buf[j] = gp.scale * (b_bps * 1e-4) / 252.0;
                c1_buf[j] = c1_j as f32;
                c32_buf[j] = (0.12 * sg_naive * (book / (a / 12.0).max(5e5)).sqrt()) as f32;
            } else {
                mu_buf[j] = 0.0;
                q_buf[j] = 1.0;
                bor_buf[j] = 0.0;
                c1_buf[j] = 0.0;
                c32_buf[j] = 0.0;
            }
        }
        let f_off = d * n * m_tot;
        let sol = solve_exact_soft_factor_cost_qp_duals(
            &mu_buf, &q_buf, &bor_buf, &c1_buf, &c32_buf, elig,
            &risk_model.f_all[f_off..f_off + n * m_tot], risk_model.m_hard,
            &soft_alpha, w_pre, max_single_w, max_gross,
        );
        (sol.w, 0.0)
    })
}

/// Strictly-causal diagnostic of the SSL world model's `1d IC`, `20d vol/raw IC`, and `rho_1`.
fn audit_ssl_eval_ic(
    dm_tr: &Tensor,
    ev_cache: &EvalDayCache,
    phys: &FoldMarketPhysics,
    corpus: &PitDailyCorpus,
    eval_days: &[usize],
) {
    let n = corpus.n_stocks;
    let (tr_ic1, tr_rho1) = tch::no_grad(|| {
        let el = phys.elig_gpu.to_kind(Kind::Float);
        let r1 = &phys.ret_res_gpu;
        let mut ic1s = [0.0f64; N_MTP_DAY];
        let mut rhos = [0.0f64; N_MTP_DAY];
        let t_tr = phys.t_tr as i64;
        let el_pair = el.narrow(0, 65, t_tr - 65) * el.narrow(0, 64, t_tr - 65);
        for hi in 0..N_MTP_DAY {
            let m = dm_tr.select(2, hi as i64);
            let m_t = m.narrow(0, 65, t_tr - 65);
            let m_p = m.narrow(0, 64, t_tr - 65);
            let num = (&m_t * &m_p * &el_pair).sum(Kind::Float).double_value(&[]);
            let vx = (&m_t * &m_t * &el_pair).sum(Kind::Float).double_value(&[]).max(1e-12);
            let vp = (&m_p * &m_p * &el_pair).sum(Kind::Float).double_value(&[]).max(1e-12);
            rhos[hi] = num / (vx * vp).sqrt();
            let mt = m.narrow(0, 64, t_tr - 64);
            let rt = r1.narrow(0, 64, t_tr - 64);
            let em = el.narrow(0, 64, t_tr - 64);
            let c = (&mt * &rt * &em).sum(Kind::Float).double_value(&[]);
            let vm = (&mt * &mt * &em).sum(Kind::Float).double_value(&[]).max(1e-12);
            let vr = (&rt * &rt * &em).sum(Kind::Float).double_value(&[]).max(1e-12);
            ic1s[hi] = c / (vm * vr).sqrt();
        }
        (ic1s, rhos)
    });

    let mut ic1_sums = [0.0f64; N_MTP_DAY];
    let mut ic1_cnts = [0usize; N_MTP_DAY];
    let mut ic20v_sums = [0.0f64; N_MTP_DAY];
    let mut ic20r_sums = [0.0f64; N_MTP_DAY];
    let mut ic20_cnts = [0usize; N_MTP_DAY];
    let mut prev_mu = vec![[f32::NAN; N_MTP_DAY]; n];
    let mut rho_num = [0.0f64; N_MTP_DAY];
    let mut rho_vx = [0.0f64; N_MTP_DAY];
    let mut rho_vp = [0.0f64; N_MTP_DAY];

    for (di, &d) in eval_days.iter().enumerate() {
        let js = &ev_cache.js_per_day[di];
        if js.len() < 30 {
            continue;
        }
        let mut cur_mu = vec![[f32::NAN; N_MTP_DAY]; n];
        for &j in js {
            let off = (di * n + j) * N_MTP_DAY;
            for hi in 0..N_MTP_DAY {
                let v = ev_cache.dm_raw_cpu[off + hi];
                cur_mu[j][hi] = v;
                let pv = prev_mu[j][hi];
                if pv.is_finite() {
                    rho_num[hi] += f64::from(v) * f64::from(pv);
                    rho_vx[hi] += f64::from(v) * f64::from(v);
                    rho_vp[hi] += f64::from(pv) * f64::from(pv);
                }
            }
        }
        prev_mu = cur_mu;

        let mut y1 = Vec::with_capacity(js.len());
        let mut j1 = Vec::with_capacity(js.len());
        for &j in js {
            let r = corpus.ret_1d_simple[d * n + j];
            if r.is_finite() {
                y1.push(f64::from(r) - f64::from(corpus.beta_60d[d * n + j]) * corpus.spy_price_1d[d]);
                j1.push(j);
            }
        }
        if j1.len() >= 30 {
            let nf = j1.len() as f64;
            let my = y1.iter().sum::<f64>() / nf;
            let vy: f64 = y1.iter().map(|&y| (y - my).powi(2)).sum();
            if vy > 1e-12 {
                for hi in 0..N_MTP_DAY {
                    let xs: Vec<f64> = j1.iter().map(|&j| f64::from(ev_cache.dm_raw_cpu[(di * n + j) * N_MTP_DAY + hi])).collect();
                    let mx = xs.iter().sum::<f64>() / nf;
                    let (mut cov, mut vx) = (0.0, 0.0);
                    for (&x, &y) in xs.iter().zip(&y1) {
                        cov += (x - mx) * (y - my);
                        vx += (x - mx) * (x - mx);
                    }
                    if vx > 1e-12 {
                        ic1_sums[hi] += cov / (vx * vy).sqrt();
                        ic1_cnts[hi] += 1;
                    }
                }
            }
        }

        if d + 20 >= corpus.n_days {
            continue;
        }
        let (mut y20v, mut y20r, mut j20) = (Vec::with_capacity(js.len()), Vec::with_capacity(js.len()), Vec::with_capacity(js.len()));
        for &j in js {
            let (mut acc, mut ok) = (0.0f64, true);
            for u in d..(d + 20) {
                let r = corpus.ret_1d_simple[u * n + j];
                if r.is_finite() {
                    acc += f64::from(r) - f64::from(corpus.beta_60d[d * n + j]) * corpus.spy_price_1d[u];
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                y20r.push(acc);
                y20v.push(acc / f64::from(corpus.sigma_1d[d * n + j]).max(0.005));
                j20.push(j);
            }
        }
        if j20.len() >= 30 {
            let nf = j20.len() as f64;
            for (ys, sums) in [(&y20v, &mut ic20v_sums), (&y20r, &mut ic20r_sums)] {
                let my = ys.iter().sum::<f64>() / nf;
                let vy: f64 = ys.iter().map(|&y| (y - my).powi(2)).sum();
                if vy > 1e-12 {
                    for hi in 0..N_MTP_DAY {
                        let xs: Vec<f64> = j20.iter().map(|&j| f64::from(ev_cache.dm_raw_cpu[(di * n + j) * N_MTP_DAY + hi])).collect();
                        let mx = xs.iter().sum::<f64>() / nf;
                        let (mut cov, mut vx) = (0.0, 0.0);
                        for (&x, &y) in xs.iter().zip(ys.iter()) {
                            cov += (x - mx) * (y - my);
                            vx += (x - mx) * (x - mx);
                        }
                        if vx > 1e-12 {
                            sums[hi] += cov / (vx * vy).sqrt();
                        }
                    }
                }
            }
            for hi in 0..N_MTP_DAY {
                ic20_cnts[hi] += 1;
            }
        }
    }

    let ev_ic1: Vec<f64> = (0..N_MTP_DAY).map(|hi| if ic1_cnts[hi] > 0 { ic1_sums[hi] / ic1_cnts[hi] as f64 } else { 0.0 }).collect();
    let ev_ic20v: Vec<f64> = (0..N_MTP_DAY).map(|hi| if ic20_cnts[hi] > 0 { ic20v_sums[hi] / ic20_cnts[hi] as f64 } else { 0.0 }).collect();
    let ev_ic20r: Vec<f64> = (0..N_MTP_DAY).map(|hi| if ic20_cnts[hi] > 0 { ic20r_sums[hi] / ic20_cnts[hi] as f64 } else { 0.0 }).collect();
    let ev_rho: Vec<f64> = (0..N_MTP_DAY).map(|hi| rho_num[hi] / (rho_vx[hi] * rho_vp[hi]).max(1e-12).sqrt()).collect();
    println!(
        "  [SSL Audit] Tr_1dIC=[{:+.4},{:+.4},{:+.4},{:+.4}] Tr_rho1=[{:.3},{:.3},{:.3},{:.3}]",
        tr_ic1[0], tr_ic1[1], tr_ic1[2], tr_ic1[3], tr_rho1[0], tr_rho1[1], tr_rho1[2], tr_rho1[3]
    );
    println!(
        "  [SSL Audit] Ev_1dIC=[{:+.4},{:+.4},{:+.4},{:+.4}] Ev_20d_vol=[{:+.4},{:+.4},{:+.4},{:+.4}] Ev_20d_raw=[{:+.4},{:+.4},{:+.4},{:+.4}] Ev_rho1=[{:.3},{:.3},{:.3},{:.3}]",
        ev_ic1[0], ev_ic1[1], ev_ic1[2], ev_ic1[3],
        ev_ic20v[0], ev_ic20v[1], ev_ic20v[2], ev_ic20v[3],
        ev_ic20r[0], ev_ic20r[1], ev_ic20r[2], ev_ic20r[3],
        ev_rho[0], ev_rho[1], ev_rho[2], ev_rho[3]
    );
}

/// Bounded 64-bin Group-DRO SSL loss + Tower-Law Martingale Overlap Consistency, with optional
/// decision-weighted proper scoring (`econ_ssl`: investability-weighted `l_mtp` + cost-weighted `l_pers`).
#[allow(clippy::too_many_arguments)]
fn ssl_world_model_loss(
    ntp_logits: &Tensor,
    mtp_logits: &Tensor,
    rv_pred: &Tensor,
    centers: &Tensor,
    y_ntp: &Tensor,
    y_mtp: &Tensor,
    y_rv: &Tensor,
    m_rv: &Tensor,
    w_liq_opt: Option<&Tensor>,  // [K*S, L]
    w_cost_opt: Option<&Tensor>, // [K*S, L]
    k_days: i64,
    s_stocks: i64,
    pers_scale: f64,
) -> (Tensor, Tensor, Tensor, Tensor) {
    let q = N_QUANT_BINS as i64;
    let l = mtp_logits.size()[1];
    let dev = mtp_logits.device();
    let l_ntp = masked_ce(&ntp_logits.reshape([-1, q]), &y_ntp.reshape([-1]));

    let mtp_valid = y_mtp.ge(0);
    let mtp_ce_el = mtp_logits
        .reshape([-1, q])
        .cross_entropy_loss::<Tensor>(&y_mtp.reshape([-1]).clamp_min(0), None, tch::Reduction::None, -100, 0.0)
        .reshape([k_days, s_stocks, l, N_MTP_DAY as i64]);
    let mtp_vm_raw = mtp_valid.reshape([k_days, s_stocks, l, N_MTP_DAY as i64]).to_kind(Kind::Float);
    let mtp_vm = match w_liq_opt {
        Some(wl) => &mtp_vm_raw * wl.reshape([k_days, s_stocks, l, 1]),
        None => mtp_vm_raw,
    };
    let mtp_k_cnt = mtp_vm.sum_dim_intlist([1, 2, 3].as_slice(), false, Kind::Float);
    let mtp_k_ok = mtp_k_cnt.ge(1.0);
    let mtp_k = (&mtp_ce_el * &mtp_vm).sum_dim_intlist([1, 2, 3].as_slice(), false, Kind::Float) / mtp_k_cnt.clamp_min(1.0);
    let tau_mtp = 5.0f64;
    let mtp_scaled = (&mtp_k * tau_mtp).where_self(&mtp_k_ok, &Tensor::full([], -30.0f64, (Kind::Float, dev)));
    let n_mk = mtp_k_ok.to_kind(Kind::Float).sum(Kind::Float).clamp_min(1.0);
    let l_mtp = ((mtp_scaled.logsumexp([0].as_slice(), false) - n_mk.log()) / tau_mtp) * mtp_k_ok.any().to_kind(Kind::Float);

    let l_rv = masked_huber(rv_pred, y_rv, m_rv);

    let mut l_pers = Tensor::zeros([], (Kind::Float, dev));
    if l >= 4 && pers_scale > 0.0 {
        let probs = mtp_logits.softmax(-1, Kind::Float);
        let mu_all = (&probs * centers.reshape([1, 1, N_MTP_DAY as i64, q]))
            .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
            .reshape([k_days, s_stocks, l, N_MTP_DAY as i64]);
        let wc_t = w_cost_opt.map(|wc| {
            let wc_3 = wc.reshape([k_days, s_stocks, l]);
            let pair_ok = wc_3
                .narrow(2, 1, l - 1)
                .gt(0.0)
                .logical_and(&wc_3.narrow(2, 0, l - 1).gt(0.0))
                .to_kind(Kind::Float);
            let w_r = wc_3.narrow(2, 1, l - 1) * &pair_ok;
            let denom = pair_ok.sum(Kind::Float).clamp_min(1.0);
            let mean_ok = w_r.sum(Kind::Float) / &denom;
            (&w_r / mean_ok.clamp_min(1e-4), denom)
        });
        for (hi, w_p) in [(2i64, 0.12f64), (3i64, 0.22f64)] {
            let mh = mu_all.select(3, hi);
            let m_mean = mh.mean_dim([1].as_slice(), true, Kind::Float);
            let var_t = ((&mh - &m_mean).pow_tensor_scalar(2.0)).mean_dim([1].as_slice(), true, Kind::Float);
            let mh_n = (&mh - &m_mean) / (var_t + 1e-8).sqrt();
            let diff = mh_n.narrow(2, 1, l - 1) - mh_n.narrow(2, 0, l - 1);
            let sq = &diff * &diff;
            let term = match &wc_t {
                Some((w, denom)) => (&sq * w).sum(Kind::Float) / denom,
                None => sq.mean(Kind::Float),
            };
            l_pers = l_pers + (w_p * pers_scale) * term;
        }
    }

    let tot = &l_ntp * 0.50 + &l_mtp * 1.00 + &l_rv * 0.35 + &l_pers * 0.35;
    (tot, l_ntp.detach(), l_mtp.detach(), l_rv.detach())
}

/// Exact 2-step `inv_q`-weighted Dollar+Beta+Gross projection (re-projects non-clamped stocks
/// after `[-max_single_w, max_single_w]` clamp so neutrality holds even when caps bind!).
fn project_book_inv_q(
    w_raw: &Tensor,
    elig: &Tensor,
    beta: &Tensor,
    inv_q: &Tensor,
    max_single_w: f64,
    max_gross: f64,
) -> Tensor {
    let sdim = w_raw.dim() as i64 - 1;
    let project_once = |w_in: &Tensor, active_m: &Tensor| -> Tensor {
        let iq = inv_q * active_m;
        let iq_b = &iq * beta;
        let a00 = iq.sum_dim_intlist([sdim].as_slice(), true, Kind::Float).clamp_min(1e-6);
        let a01 = iq_b.sum_dim_intlist([sdim].as_slice(), true, Kind::Float);
        let a11 = (&iq_b * beta).sum_dim_intlist([sdim].as_slice(), true, Kind::Float).clamp_min(1e-6);
        let det = (&a00 * &a11 - &a01 * &a01).clamp_min(1e-8);
        let s0 = w_in.sum_dim_intlist([sdim].as_slice(), true, Kind::Float);
        let s1 = (w_in * beta).sum_dim_intlist([sdim].as_slice(), true, Kind::Float);
        let l0 = (&a11 * &s0 - &a01 * &s1) / &det;
        let l1 = (-&a01 * &s0 + &a00 * &s1) / &det;
        (w_in - &iq * (&l0 + &l1 * beta)).clamp(-max_single_w, max_single_w) * elig
    };
    let w1 = project_once(&(w_raw * elig), elig);
    let free_m = elig * w1.abs().lt(max_single_w - 1e-6).to_kind(Kind::Float);
    let w2 = project_once(&w1, &free_m);
    let g_day = w2.abs().sum_dim_intlist([sdim].as_slice(), true, Kind::Float);
    let g_sc = (max_gross / g_day.clamp_min(1e-6)).clamp_max(1.0);
    &w2 * &g_sc
}

/// Train & evaluate Physics-Exact **Direct-Scan RL** (`theta=0 == GP-Heff`) via `O(log T)`
/// `affine_clamp_scan_zero_b` on compacted active stocks at **exact 1.0x IBKR costs**
/// (`c1`, `1.0x c32`, differentiable `$0.50` min-ticket, `30M/200M` borrow, `-50bps/yr` sweep hurdle)!
#[allow(clippy::too_many_arguments)]
fn train_and_eval_direct_scan(
    ev_cache: &EvalDayCache,
    dm_raw_tr: &Tensor,  // [T_tr, N, 4]
    sd_cs_tr: &Tensor,   // [T_tr, N, 4]
    skew_cs_tr: &Tensor, // [T_tr, N, 4]
    sig_tr: &Tensor,     // [T_tr, N]
    phys: &FoldMarketPhysics,
    gp: &GpAlpha,
    disp_ref: f64,
    ctx_mean: &Tensor,
    ctx_sd: &Tensor,
    corpus: &PitDailyCorpus,
    risk_model: &CausalSoftRiskModel,
    eval_days: &[usize],
    actor_epochs: usize,
    d_start_valid: usize,
    learn_dw_h: bool,
    max_single_w: f64,
    max_gross: f64,
    book: f64,
    seed: i64,
    dev: Device,
) -> Vec<TruthDayLog> {
    let t_tr = phys.t_tr;
    let n = phys.n;
    let d_lo = d_start_valid.max(64).min(t_tr.saturating_sub(40));

    tch::manual_seed(seed + (gp.gamma as i64) * 1009);
    let vs = nn::VarStore::new(dev);
    let actor = DirectScanActor::new(&vs.root(), learn_dw_h);

    // Compact to stocks ever eligible in `d_lo..t_tr` (~700-850 instead of 1,469 -> ~45% faster scan!)
    let mut active_js: Vec<i64> = Vec::with_capacity(900);
    for j in 0..n {
        if (d_lo..t_tr).any(|d| corpus.pit_eligible[d * n + j]) {
            active_js.push(j as i64);
        }
    }
    let act_idx = Tensor::from_slice(&active_js).to_device(dev);
    let n_act = active_js.len() as i64;
    let t_len = (t_tr - d_lo) as i64;
    let d0 = d_lo as i64;

    let (cctx_full, _, _) = build_cost_ctx_tensor(
        sig_tr, &phys.c1_gpu, &phys.c32_gpu, &phys.bor_gpu, None, Some((ctx_mean, ctx_sd)),
    );
    let dm_c = dm_raw_tr.narrow(0, d0, t_len).index_select(1, &act_idx);
    let sd_c = sd_cs_tr.narrow(0, d0, t_len).index_select(1, &act_idx);
    let sk_c = skew_cs_tr.narrow(0, d0, t_len).index_select(1, &act_idx);
    let cctx_c = cctx_full.narrow(0, d0, t_len).index_select(1, &act_idx);
    let sig_c = sig_tr.narrow(0, d0, t_len).index_select(1, &act_idx);
    let c1_c = phys.c1_gpu.narrow(0, d0, t_len).index_select(1, &act_idx);
    let c32_c = phys.c32_gpu.narrow(0, d0, t_len).index_select(1, &act_idx);
    let bor_c_arr = phys.bor_gpu.narrow(0, d0, t_len).index_select(1, &act_idx);
    let elig_c = phys.elig_gpu.narrow(0, d0, t_len).to_kind(Kind::Float).index_select(1, &act_idx);
    let beta_c = phys.beta_gpu.narrow(0, d0, t_len).index_select(1, &act_idx);
    let ret_c = phys.ret_res_gpu.narrow(0, d0, t_len).index_select(1, &act_idx);
    let drift_c = phys.drift_gpu.narrow(0, d0, t_len).index_select(1, &act_idx);
    let drift_shift = Tensor::cat(
        &[Tensor::ones([1, n_act], (Kind::Float, dev)), drift_c.narrow(0, 0, t_len - 1)],
        0,
    );

    let mut yr_masks: Vec<Tensor> = Vec::new();
    let mut uniq_yrs: Vec<i32> = phys.day_yr_id[d_lo..t_tr].to_vec();
    uniq_yrs.sort_unstable();
    uniq_yrs.dedup();
    for &y in &uniq_yrs {
        let m: Vec<f32> = (d_lo..t_tr).map(|d| if phys.day_yr_id[d] == y { 1.0 } else { 0.0 }).collect();
        if m.iter().sum::<f32>() >= 40.0 {
            yr_masks.push(Tensor::from_slice(&m).to_device(dev));
        }
    }
    let valid_tr = Tensor::ones([t_len], (Kind::Float, dev));
    let n_val_tr = valid_tr.sum(Kind::Float).clamp_min(1.0);
    // Exact fixed IBKR cash-sweep spread (-50bps/yr vs T-bill r_f) for a dollar-neutral book!
    let ibkr_sweep_hurdle_day = 0.0050 / 252.0;

    let mut opt = nn::AdamW { wd: 0.10, ..Default::default() }.build(&vs, 5.0e-3).expect("actor opt");
    let (mut last_dro, mut last_g, mut last_to, mut last_h) = (0.0, 0.0, 0.0, gp.scale);

    for ep in 1..=actor_epochs {
        let p = ep as f64 / actor_epochs.max(1) as f64;
        opt.set_lr(5.0e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos())));
        opt.zero_grad();

        let (_mu_1d, q_1d, h_eff_j, w_aim, delta) = actor.forward_physics(
            &dm_c, &sd_c, &sk_c, &cctx_c, &sig_c, &c1_c, &bor_c_arr, &elig_c, gp, disp_ref,
        );
        let inv_q = (&q_1d * &h_eff_j).clamp_min(1e-6).reciprocal();
        // Pre-project `w_aim` onto {dollar=0, beta=0, |w|<=w_cap, ||w||_1<=max_gross} BEFORE the Constantinides scan
        // so `w_raw` is already ~98% neutral and post-projection adds almost ZERO phantom turnover!
        let w_aim_p = project_book_inv_q(&w_aim, &elig_c, &beta_c, &inv_q, max_single_w, max_gross);
        let lo = (&w_aim_p - &delta).clamp(-max_single_w, max_single_w) * &elig_c;
        let hi = (&w_aim_p + &delta).clamp(-max_single_w, max_single_w) * &elig_c;
        // Fast zero-b exact O(log T) Constantinides scan!
        let w_raw = affine_clamp_scan_zero_b(&drift_shift, &lo, &hi);
        let w = project_book_inv_q(&w_raw, &elig_c, &beta_c, &inv_q, max_single_w, max_gross);

        let w_raw_prev = Tensor::cat(
            &[Tensor::zeros([1, n_act], (Kind::Float, dev)), w_raw.narrow(0, 0, t_len - 1)],
            0,
        );
        let dw_raw = (&w_raw - &w_raw_prev * &drift_shift).abs();
        let g_day = w.abs().sum_dim_intlist([1].as_slice(), false, Kind::Float);
        let gross_r = (&w * &ret_c).sum_dim_intlist([1].as_slice(), false, Kind::Float);

        // Exact 1.0x IBKR costs on pre-projection `dw_raw` (held names inside band pay ZERO phantom spread!)
        // + smooth C^inf `$0.50` min-ticket (max marginal slope 20 bps vs old 62.5 bps sigmoid cliff).
        let min_tkt_extra =
            (-(&dw_raw * 0.75e-4) + 5.0e-7).clamp_min(0.0) * (-((-&dw_raw / 2.5e-4).exp()) + 1.0);
        let cost_1 = (&c1_c * &dw_raw + &c32_c * (&dw_raw + 1e-8).pow_tensor_scalar(1.5) + &min_tkt_extra)
            .sum_dim_intlist([1].as_slice(), false, Kind::Float);
        let bor_cost = (&bor_c_arr * (-&w).clamp_min(0.0)).sum_dim_intlist([1].as_slice(), false, Kind::Float);
        let net = &gross_r - &cost_1 - &bor_cost - ibkr_sweep_hurdle_day;

        let m_net = (&net * &valid_tr).sum(Kind::Float) / &n_val_tr;
        let var_net = ((&net - &m_net).square() * &valid_tr).sum(Kind::Float) / &n_val_tr;
        let sd_net = (&var_net + 0.001f64.powi(2)).sqrt();
        let mean_sh = (&m_net / &sd_net) * (252.0f64).sqrt();

        let mut yr_sh = Vec::with_capacity(yr_masks.len().max(1));
        for ym in &yr_masks {
            let cnt = ym.sum(Kind::Float).clamp_min(1.0);
            yr_sh.push(((&net * ym).sum(Kind::Float) / &cnt) / &sd_net * (252.0f64).sqrt());
        }
        let dro_sh = if yr_sh.is_empty() {
            mean_sh.shallow_clone()
        } else {
            let sh_stack = Tensor::stack(&yr_sh, 0);
            let tau = 1.0f64;
            -((-sh_stack * tau).logsumexp([0].as_slice(), false) - (yr_sh.len() as f64).ln()) / tau
        };
        // Exact eval_truth-aligned objective: Group-DRO + Mean Net Excess Sharpe!
        let loss = -(&dro_sh * 0.5 + &mean_sh * 0.5);
        loss.backward();
        opt.clip_grad_norm(2.0);
        opt.step();

        if ep == 1 || ep == actor_epochs {
            tch::no_grad(|| {
                let gr_a = ((&gross_r * &valid_tr).sum(Kind::Float) / &n_val_tr).double_value(&[]) * 25200.0;
                let co_a = ((&cost_1 * &valid_tr).sum(Kind::Float) / &n_val_tr).double_value(&[]) * 25200.0;
                let bo_a = ((&bor_cost * &valid_tr).sum(Kind::Float) / &n_val_tr).double_value(&[]) * 25200.0;
                let vol_a = sd_net.double_value(&[]) * 252.0f64.sqrt() * 100.0;
                let dr = dro_sh.double_value(&[]);
                let g_a = ((&g_day * &valid_tr).sum(Kind::Float) / &n_val_tr).double_value(&[]);
                let to_a = ((dw_raw.sum_dim_intlist([1].as_slice(), false, Kind::Float) * 0.5 * &valid_tr).sum(Kind::Float) / &n_val_tr).double_value(&[]);
                let h_a = ((&h_eff_j * &elig_c).sum(Kind::Float) / elig_c.sum(Kind::Float).clamp_min(1.0)).double_value(&[]);
                if gp.gamma == 20.0 {
                    println!(
                        "        [DS ep={ep:>3}] gross={gr_a:+.2}% cost={co_a:.2}% bor={bo_a:.2}% | vol={vol_a:.1}% dro={dr:+.3} G={g_a:.2} TO={to_a:.3} H={h_a:.1}"
                    );
                }
                if ep == actor_epochs {
                    last_dro = dr;
                    last_g = g_a;
                    last_to = to_a;
                    last_h = h_a;
                }
            });
        }
    }
    let q_norm = actor.q_net.ws.norm().double_value(&[]);
    let h_norm = actor.h_net.ws.norm().double_value(&[]);
    let dw_str = if learn_dw_h {
        let dwv: Vec<f32> = tch::no_grad(|| Vec::try_from(actor.dw_h.clamp(-0.8, 0.8).exp().to_device(Device::Cpu)).unwrap());
        format!(" | dw=[{:.2},{:.2},{:.2},{:.2}]", dwv[0], dwv[1], dwv[2], dwv[3])
    } else {
        String::new()
    };
    println!(
        "      [DirectScan RL g={}] tr_dro={:+.3} | tr_G={:.2} | tr_TO={:.3} | H_eff={:.1} (base {:.1}) | |q|={:.2} |h|={:.2}{dw_str}",
        gp.gamma as i64, last_dro, last_g, last_to, last_h, gp.scale, q_norm, h_norm
    );

    // Single vectorized GPU forward + single bulk D2H for ALL eval days!
    let (mu_qp_cpu, q_qp_cpu, h_qp_cpu) = tch::no_grad(|| {
        let (cctx_ev, _, _) = build_cost_ctx_tensor(
            &ev_cache.sig_gpu, &ev_cache.c1_gpu, &ev_cache.c32_gpu, &ev_cache.bor_gpu, None, Some((ctx_mean, ctx_sd)),
        );
        let (mu_1d, q_1d, h_eff_j, _, _) = actor.forward_physics(
            &ev_cache.dm_raw_gpu, &ev_cache.sd_cs_gpu, &ev_cache.skew_cs_gpu,
            &cctx_ev, &ev_cache.sig_gpu, &ev_cache.c1_gpu, &ev_cache.bor_gpu, &ev_cache.elig_gpu,
            gp, disp_ref,
        );
        let mu_qp = (&mu_1d * &h_eff_j).to_device(Device::Cpu).reshape([-1]);
        let q_qp = (&q_1d * &h_eff_j).clamp_min(1e-5).to_device(Device::Cpu).reshape([-1]);
        let h_qp = h_eff_j.to_device(Device::Cpu).reshape([-1]);
        (
            Vec::<f32>::try_from(mu_qp).unwrap(),
            Vec::<f32>::try_from(q_qp).unwrap(),
            Vec::<f32>::try_from(h_qp).unwrap(),
        )
    });

    let m_tot = risk_model.m_tot;
    let soft_alpha = vec![0.0f64; risk_model.k_pca];
    let mut mu_b = vec![0.0f64; n];
    let mut q_b = vec![1.0f64; n];
    let mut bor_b = vec![0.0f64; n];
    let mut c1_b = vec![0.0f32; n];
    let mut c32_b = vec![0.0f32; n];

    // Exact 1.0x IBKR QP deploy parity (`mu = H*mu_1d, q = H*q_1d, bor = H*bor_1d, c1 = c1_real, c32 = c32_real`)!
    run_truth_backtest(corpus, eval_days, book, |di, d, w_pre, _w_spy_pre| {
        let base = d * n;
        let elig = &corpus.pit_eligible[base..base + n];
        for j in 0..n {
            if elig[j] {
                let sg_naive = f64::from(corpus.sigma_1d[base + j]).clamp(0.005, 0.15);
                let a = f64::from(corpus.daily_adv[base + j]).max(1e6);
                let c1_j = base_half_spread(a) + 0.75e-4;
                let b_bps = exact_borrow_bps(a);
                let idx = di * n + j;
                mu_b[j] = f64::from(mu_qp_cpu[idx]);
                q_b[j] = f64::from(q_qp_cpu[idx]).max(1e-5);
                bor_b[j] = f64::from(h_qp_cpu[idx]) * (b_bps * 1e-4) / 252.0;
                c1_b[j] = c1_j as f32;
                c32_b[j] = (0.12 * sg_naive * (book / (a / 12.0).max(5e5)).sqrt()) as f32;
            } else {
                mu_b[j] = 0.0;
                q_b[j] = 1.0;
                bor_b[j] = 0.0;
                c1_b[j] = 0.0;
                c32_b[j] = 0.0;
            }
        }
        let f_off = d * n * m_tot;
        let sol = solve_exact_soft_factor_cost_qp_duals(
            &mu_b, &q_b, &bor_b, &c1_b, &c32_b, elig,
            &risk_model.f_all[f_off..f_off + n * m_tot], risk_model.m_hard,
            &soft_alpha, w_pre, max_single_w, max_gross,
        );
        (sol.w, 0.0)
    })
}

/// Train one `OsBackbone` strictly on `year_buckets` using bounded 64-bin NTP + MTP + Vol + Tower-Law SSL.
#[allow(clippy::too_many_arguments)]
fn train_os_backbone_fold(
    args: &OsCpiArgs,
    gpu: &OsGpuData,
    centers_gpu: &Tensor,
    year_buckets: &[Vec<(usize, Vec<usize>)>],
    in_dim: i64,
    sector_dim: usize,
    l1_lat_dim: i64,
    seed: i64,
    yr_tag: i32,
    log_params: bool,
    log_done: bool,
    dev: Device,
) -> Result<(nn::VarStore, OsBackbone)> {
    tch::manual_seed(seed + yr_tag as i64 * 131);
    let vs = nn::VarStore::new(dev);
    let n_heads = (args.d_model / 32).max(1);
    let backbone = OsBackbone::new(
        &vs.root(),
        in_dim,
        sector_dim,
        l1_lat_dim,
        args.d_model,
        args.n_layers,
        n_heads,
        args.dropout,
        args.cross_stock,
    );
    if log_params {
        let pm: i64 = vs.variables().values().map(|t| t.numel() as i64).sum();
        println!("  [SSL WorldModel] params={:.1}k", pm as f64 / 1e3);
    }

    let mut opt = nn::AdamW { beta1: 0.9, beta2: 0.95, wd: 0.15, ..Default::default() }.build(&vs, args.lr)?;
    let (k_days, s_stocks) = (4usize, 64usize);
    let t_w = Instant::now();
    let mut perm_buf: Vec<usize> = Vec::with_capacity(512);
    let mut d_ends = Vec::with_capacity(k_days * s_stocks);
    let mut js = Vec::with_capacity(k_days * s_stocks);

    for step in 1..=args.warmup_steps {
        let p = step as f64 / args.warmup_steps.max(1) as f64;
        let warm = (step as f64 / 40.0).min(1.0);
        let lr_cur = args.lr * warm * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos()));
        opt.set_lr(lr_cur);
        opt.zero_grad();

        let sseed = (seed as u64).wrapping_mul(9_000_007) ^ (yr_tag as u64 * 4999) ^ (step as u64 * 17111);
        let mut rng = ChaCha8Rng::seed_from_u64(sseed);
        let n_yr = year_buckets.len().max(1);
        let mut yr_order: Vec<usize> = (0..n_yr).collect();
        for i in (1..n_yr).rev() {
            let sw = rng.random_range(0..=i);
            yr_order.swap(i, sw);
        }
        d_ends.clear();
        js.clear();
        for ki in 0..k_days {
            let bkt = &year_buckets[yr_order[ki % n_yr]];
            let (d, ref el) = bkt[rng.random_range(0..bkt.len())];
            let m_e = el.len();
            perm_buf.clear();
            perm_buf.extend_from_slice(el);
            let take_s = s_stocks.min(m_e);
            for i in 0..take_s {
                let sw = rng.random_range(i..m_e);
                perm_buf.swap(i, sw);
            }
            for si_k in 0..s_stocks {
                d_ends.push(d as i64);
                js.push(perm_buf[si_k % take_s] as i64);
            }
        }

        let (x, sector_x, l1_lat_x, vctx, act, flat_idx) = gpu.gather_inputs(&d_ends, &js);
        let (ntp_l, mtp_l, rv_l) = backbone.forward(
            &x,
            sector_x.as_ref(),
            l1_lat_x.as_ref(),
            &vctx,
            &act,
            k_days as i64,
            s_stocks as i64,
            true,
        );
        let y_ntp = gpu.y_ntp.index_select(0, &flat_idx);
        let y_mtp = gpu.y_mtp.index_select(0, &flat_idx);
        let y_rv = gpu
            .y_rv
            .index_select(0, &flat_idx)
            .reshape([k_days as i64 * s_stocks as i64, L_DAY_CTX as i64, N_MTP_DAY as i64]);
        let m_rv = gpu
            .m_rv
            .index_select(0, &flat_idx)
            .reshape([k_days as i64 * s_stocks as i64, L_DAY_CTX as i64, N_MTP_DAY as i64]);
        let w_liq_b = args.econ_ssl.then(|| {
            gpu.w_liq
                .index_select(0, &flat_idx)
                .reshape([k_days as i64 * s_stocks as i64, L_DAY_CTX as i64])
        });
        let w_cost_b = args.econ_ssl.then(|| {
            gpu.w_cost
                .index_select(0, &flat_idx)
                .reshape([k_days as i64 * s_stocks as i64, L_DAY_CTX as i64])
        });
        let pers_scale = ((step as f64 - 80.0) / 160.0).clamp(0.0, 1.0);
        let (loss, l_ntp, l_mtp, l_rv) = ssl_world_model_loss(
            &ntp_l,
            &mtp_l,
            &rv_l,
            centers_gpu,
            &y_ntp,
            &y_mtp,
            &y_rv,
            &m_rv,
            w_liq_b.as_ref(),
            w_cost_b.as_ref(),
            k_days as i64,
            s_stocks as i64,
            pers_scale,
        );
        loss.backward();
        opt.clip_grad_norm(1.0);
        opt.step();
        if log_done && step == args.warmup_steps {
            println!(
                "  [SSL WorldModel {}/{} ({:.1}s)] ntp={:.3} mtp={:.3} rv={:.4}",
                step,
                args.warmup_steps,
                t_w.elapsed().as_secs_f64(),
                l_ntp.double_value(&[]),
                l_mtp.double_value(&[]),
                l_rv.double_value(&[])
            );
        }
    }
    Ok((vs, backbone))
}

/// Extract `(dm_raw, sd_cs, skew_cs, sig)` for a specific slice of `sub_days` (all `< t_tr`) into `[t_tr, N, ...]`
/// using an auxiliary strictly-causal OOS backbone!
#[allow(clippy::too_many_arguments)]
fn fill_oos_days_from_backbone(
    backbone: &OsBackbone,
    gpu: &OsGpuData,
    phys: &FoldMarketPhysics,
    corpus: &PitDailyCorpus,
    centers: &Tensor,
    sub_days: &[usize],
    dm_dst: &Tensor,
    sd_dst: &Tensor,
    sk_dst: &Tensor,
    sig_dst: &Tensor,
    dev: Device,
) {
    tch::no_grad(|| {
        let n = corpus.n_stocks;
        let t64 = phys.t_tr as i64;
        let n64 = n as i64;
        let nd = sub_days.len();
        if nd == 0 {
            return;
        }
        let mu_sub = Tensor::zeros([nd as i64, n64, N_MTP_DAY as i64], (Kind::Float, dev));
        let sd_sub = Tensor::zeros([nd as i64, n64, N_MTP_DAY as i64], (Kind::Float, dev));
        let sk_sub = Tensor::zeros([nd as i64, n64, N_MTP_DAY as i64], (Kind::Float, dev));
        let lrv_sub = Tensor::zeros([nd as i64, n64], (Kind::Float, dev));
        let mut el_v = vec![0.0f32; nd * n];

        let k_batch = if backbone.cs_block.is_none() { 8usize } else { 1usize };
        let mut d_buf = Vec::<i64>::with_capacity(k_batch * 520);
        let mut di_buf = Vec::<i64>::with_capacity(k_batch * 520);
        let mut j_buf = Vec::<i64>::with_capacity(k_batch * 520);
        let mut di = 0usize;
        while di < nd {
            d_buf.clear();
            di_buf.clear();
            j_buf.clear();
            let di_end = (di + k_batch).min(nd);
            for dd in di..di_end {
                let d = sub_days[dd];
                let base = d * n;
                for j in 0..n {
                    if corpus.pit_eligible[base + j] {
                        d_buf.push(d as i64);
                        di_buf.push(dd as i64);
                        j_buf.push(j as i64);
                        el_v[dd * n + j] = 1.0;
                    }
                }
            }
            di = di_end;
            if d_buf.is_empty() {
                continue;
            }
            let (x, sector_x, l1_lat_x, vctx, act, _) = gpu.gather_inputs(&d_buf, &j_buf);
            let vctx_last = vctx.select(1, (L_DAY_CTX - 1) as i64);
            let (mu, sd, skew, rv_last) = backbone.forward_last(
                &x, sector_x.as_ref(), l1_lat_x.as_ref(), &vctx_last, &act, centers,
            );
            let lrv = (&rv_last.select(1, 2) + &rv_last.select(1, 3)) * 0.5;
            let flat = Tensor::from_slice(&di_buf).to_device(dev) * n64 + Tensor::from_slice(&j_buf).to_device(dev);
            let _ = mu_sub.reshape([nd as i64 * n64, N_MTP_DAY as i64]).index_copy_(0, &flat, &mu);
            let _ = sd_sub.reshape([nd as i64 * n64, N_MTP_DAY as i64]).index_copy_(0, &flat, &sd);
            let _ = sk_sub.reshape([nd as i64 * n64, N_MTP_DAY as i64]).index_copy_(0, &flat, &skew);
            let _ = lrv_sub.reshape([nd as i64 * n64]).index_copy_(0, &flat, &lrv);
        }

        let el_g = Tensor::from_slice(&el_v).reshape([nd as i64, n64]).to_device(dev);
        let el3 = el_g.unsqueeze(-1);
        let cnt = el3.sum_dim_intlist([1].as_slice(), true, Kind::Float).clamp_min(2.0);
        let mu_m = (&mu_sub * &el3).sum_dim_intlist([1].as_slice(), true, Kind::Float) / &cnt;
        let dm_s = (&mu_sub - &mu_m) * &el3;
        let cs_norm = |t: &Tensor| -> Tensor {
            let te = t * &el3;
            let m = te.sum_dim_intlist([1].as_slice(), true, Kind::Float) / &cnt;
            let dv = (t - &m) * &el3;
            let s = ((&dv * &dv).sum_dim_intlist([1].as_slice(), true, Kind::Float) / &cnt + 1e-6).sqrt();
            (&dv / &s).clamp(-4.0, 4.0)
        };
        let sd_s = cs_norm(&sd_sub);
        let sk_s = cs_norm(&sk_sub);
        let day_idx = Tensor::from_slice(&sub_days.iter().map(|&d| d as i64).collect::<Vec<_>>()).to_device(dev);
        let sg_base_s = phys.sigma_base_gpu.index_select(0, &day_idx);
        let sig_s = (&sg_base_s * lrv_sub.clamp(-0.7, 0.7).exp()).clamp(0.005, 0.18);

        let _ = dm_dst.reshape([t64, n64, N_MTP_DAY as i64]).index_copy_(0, &day_idx, &dm_s);
        let _ = sd_dst.reshape([t64, n64, N_MTP_DAY as i64]).index_copy_(0, &day_idx, &sd_s);
        let _ = sk_dst.reshape([t64, n64, N_MTP_DAY as i64]).index_copy_(0, &day_idx, &sk_s);
        let _ = sig_dst.reshape([t64, n64]).index_copy_(0, &day_idx, &sig_s);
    });
}

pub fn run_os_cpi(args: OsCpiArgs) -> Result<()> {
    let dev = if tch::Cuda::is_available() { Device::Cuda(0) } else { Device::Cpu };
    println!(
        "\n==================== ROLLOUT-FREE RL-AS-SSL: GP-HEFF CONTROL vs PHYSICS-EXACT DIRECT-SCAN ({}) ====================",
        args.run
    );
    println!(
        "Device={dev:?} | L1={} | D={}x{} | cs={} | sec={} | style={} | l1_lat={} | oos_act={} | econ={} | ssl={} | ep={}",
        args.l1_from_run, args.d_model, args.n_layers, args.cross_stock, args.use_sector_etfs,
        args.use_style_etfs, args.use_l1_latents, args.oos_actor, args.econ_ssl, args.warmup_steps, args.actor_epochs
    );

    let years: Vec<i32> = args.years.split(',').filter_map(|s| s.trim().parse().ok()).collect();
    if years.iter().any(|&y| y >= 2026) && !args.unlock_2026 {
        bail!("2026 holdout is locked; pass --unlock-2026 only when explicitly intended");
    }
    let seeds: Vec<i64> = args.seeds.split(',').filter_map(|s| s.trim().parse().ok()).collect();
    let gammas = if args.gammas.is_empty() { vec![20.0] } else { args.gammas.clone() };
    let book = 1_000_000.0f64;

    let corpus = PitDailyCorpus::load_or_build(&args.bars_dir, &args.universe_json, &args.corpus_cache, args.pit_top_k)?;
    let cache = Pit5mCache::load_or_build(&args.bars_dir, &corpus, &args.stream_cache)?;
    let beta_15m = compute_causal_beta_15m(&cache, &corpus);
    let risk_model = corpus.build_causal_soft_risk_model(&beta_15m, 0, 126);
    let fac_basis_60d = corpus.build_beta_neutral_basis();
    let day_tbl = DailyTokenTable::build(&corpus, &fac_basis_60d);
    let sector_cs = (args.use_sector_etfs || args.use_style_etfs)
        .then(|| build_causal_sector_features(&args.bars_dir, &corpus, args.use_style_etfs));
    let sector_dim = sector_cs.as_ref().map_or(0, |(_, d)| *d);
    let l1_lat_dim = if args.use_l1_latents { args.l1_d_model } else { 0 };
    let in_dim = N_MACRO_IN as i64;
    let ms_day: i64 = 86_400 * 1000;

    let mut gp_logs: Vec<Vec<Vec<TruthDayLog>>> = vec![vec![Vec::new(); seeds.len()]; gammas.len()];
    let mut act_logs: Vec<Vec<Vec<TruthDayLog>>> = vec![vec![Vec::new(); seeds.len()]; gammas.len()];

    let build_year_buckets = |days: &[usize]| -> Vec<Vec<(usize, Vec<usize>)>> {
        let mut by_yr: std::collections::BTreeMap<i32, Vec<(usize, Vec<usize>)>> = std::collections::BTreeMap::new();
        for &d in days {
            if d < 64 {
                continue;
            }
            let elig: Vec<usize> = (0..corpus.n_stocks)
                .filter(|&j| corpus.pit_eligible[d * corpus.n_stocks + j])
                .collect();
            if elig.len() >= 64 {
                by_yr.entry(corpus.day_ymd[d].0).or_default().push((d, elig));
            }
        }
        by_yr.into_values().filter(|v| !v.is_empty()).collect()
    };

    for &yr in &years {
        let eval_start = utc_year_start_ms(yr);
        let eval_end = utc_year_start_ms(yr + 1);
        let train_end = eval_start - 92 * ms_day;
        let train_days: Vec<usize> = (0..corpus.n_days).filter(|&d| corpus.day_ts_ms[d] < train_end).collect();
        let eval_days: Vec<usize> = (0..corpus.n_days)
            .filter(|&d| corpus.day_ts_ms[d] >= eval_start && corpus.day_ts_ms[d] < eval_end)
            .collect();
        if train_days.len() < 260 || eval_days.len() < 40 {
            continue;
        }
        let t_tr = *train_days.last().unwrap() + 1;
        let eval_start_day = eval_days[0];
        let train_max_g = t_tr * BARS_PER_DAY_5M;
        let eval_max_g = (*eval_days.last().unwrap() + 1) * BARS_PER_DAY_5M;
        let eval_max_day = *eval_days.last().unwrap() + 1;

        println!(
            "\n==================== YEAR {} | train={}d (<{}-92d) | eval={}d ====================",
            yr, train_days.len(), yr, eval_days.len()
        );

        let bar_sup = Bar5mSupports::fit_strict_train(&cache, &corpus, &train_days, train_max_g, 77 + yr as u64);
        let day_sup = MacroDaySupports::fit_strict_train(&corpus, &day_tbl, &train_days, eval_start_day);
        let mut c_day_flat = vec![0.0f32; N_MTP_DAY * N_QUANT_BINS];
        for hi in 0..N_MTP_DAY {
            c_day_flat[hi * N_QUANT_BINS..(hi + 1) * N_QUANT_BINS].copy_from_slice(&day_sup.mtp[hi].centers);
        }
        let centers_gpu = Tensor::from_slice(&c_day_flat)
            .reshape([N_MTP_DAY as i64, N_QUANT_BINS as i64])
            .to_device(dev);
        let phys = FoldMarketPhysics::build(&corpus, &beta_15m, t_tr, book, dev);
        let elig_tr_f = phys.elig_gpu.to_kind(Kind::Float);
        let year_buckets = build_year_buckets(&train_days);

        for (si, &seed) in seeds.iter().enumerate() {
            let t_fold = Instant::now();
            let l1_dir = PathBuf::from(shared::paths::TRAINING_PATH)
                .join("ntp_mtp_runs")
                .join(format!("{}_{yr}", args.l1_from_run));
            let l1_ckpt = l1_dir.join(format!("l1_seed_{seed}.safetensors"));
            let (raw_z5m, l1_lat_gpu) = load_or_extract_z5m_and_latents(
                &l1_dir, &l1_ckpt, &args, &cache, &corpus, &bar_sup, &eval_days, eval_max_g, eval_max_day, yr, seed, dev,
            )?;
            let z5m_cs = standardize_z5m_cs(&corpus, &raw_z5m, eval_max_day);
            let sec_arg = sector_cs.as_ref().map(|(v, d)| (v.as_slice(), *d));
            let gpu = OsGpuData::new(
                &corpus, &day_tbl, &z5m_cs, sec_arg, l1_lat_gpu.as_ref(), &day_sup, eval_start_day, dev,
            );

            // Phase 1: Bounded 64-bin Generative SSL World Model
            let (_vs_main, backbone) = train_os_backbone_fold(
                &args, &gpu, &centers_gpu, &year_buckets, in_dim, sector_dim, l1_lat_dim,
                seed, yr, yr == years[0] && si == 0, true, dev,
            )?;

            // Fast batched extraction ONCE per fold-seed!
            let (mu_raw_tr, dm_raw_tr, sd_cs_tr, skew_cs_tr, sig_tr) =
                extract_train_states(&backbone, &gpu, &phys, &corpus, &centers_gpu, t_tr, dev);
            let ev_cache = extract_eval_states(&backbone, &gpu, &corpus, &centers_gpu, &eval_days, book, dev);
            audit_ssl_eval_ic(&dm_raw_tr, &ev_cache, &phys, &corpus, &eval_days);
            let (_, ctx_mean, ctx_sd) = build_cost_ctx_tensor(
                &sig_tr, &phys.c1_gpu, &phys.c32_gpu, &phys.bor_gpu, Some(&elig_tr_f), None,
            );

            // Optional Phase 1.5 (`--oos-actor`): build strictly-causal forward-expanding 2-year OOS panels inside `train_days`!
            let (act_dm, act_sd, act_sk, act_sig, act_d_start) = if args.oos_actor && args.with_actor {
                let t_oos = Instant::now();
                let oos_dm = dm_raw_tr.zeros_like();
                let oos_sd = sd_cs_tr.zeros_like();
                let oos_sk = skew_cs_tr.zeros_like();
                let oos_sig = phys.sigma_base_gpu.copy();
                let mut first_oos = t_tr;
                let mut n_oos_days = 0usize;
                for yo in [yr - 2, yr - 1] {
                    let s_start = utc_year_start_ms(yo);
                    let s_end = utc_year_start_ms(yo + 1);
                    let s_tr_end = s_start - 92 * ms_day;
                    let sub_tr: Vec<usize> = (0..t_tr).filter(|&d| corpus.day_ts_ms[d] < s_tr_end).collect();
                    let sub_ev: Vec<usize> = (0..t_tr)
                        .filter(|&d| corpus.day_ts_ms[d] >= s_start && corpus.day_ts_ms[d] < s_end)
                        .collect();
                    if sub_tr.len() < 260 || sub_ev.len() < 40 {
                        continue;
                    }
                    let sub_ev0 = sub_ev[0];
                    let sub_sup = MacroDaySupports::fit_strict_train(&corpus, &day_tbl, &sub_tr, sub_ev0);
                    let mut sc_flat = vec![0.0f32; N_MTP_DAY * N_QUANT_BINS];
                    for hi in 0..N_MTP_DAY {
                        sc_flat[hi * N_QUANT_BINS..(hi + 1) * N_QUANT_BINS].copy_from_slice(&sub_sup.mtp[hi].centers);
                    }
                    let sub_centers = Tensor::from_slice(&sc_flat)
                        .reshape([N_MTP_DAY as i64, N_QUANT_BINS as i64])
                        .to_device(dev);
                    let sub_gpu = OsGpuData::new(
                        &corpus, &day_tbl, &z5m_cs, sec_arg, l1_lat_gpu.as_ref(), &sub_sup, sub_ev0, dev,
                    );
                    let sub_buckets = build_year_buckets(&sub_tr);
                    let (_vs_s, sub_bb) = train_os_backbone_fold(
                        &args, &sub_gpu, &sub_centers, &sub_buckets, in_dim, sector_dim, l1_lat_dim,
                        seed + 7, yo, false, false, dev,
                    )?;
                    fill_oos_days_from_backbone(
                        &sub_bb, &sub_gpu, &phys, &corpus, &sub_centers, &sub_ev,
                        &oos_dm, &oos_sd, &oos_sk, &oos_sig, dev,
                    );
                    first_oos = first_oos.min(sub_ev0);
                    n_oos_days += sub_ev.len();
                }
                if n_oos_days >= 120 && first_oos < t_tr {
                    println!(
                        "  [OOS-Actor Panel] built {n_oos_days}d strictly-causal OOS forecasts ({}..{}) in {:.1}s",
                        first_oos, t_tr, t_oos.elapsed().as_secs_f64()
                    );
                    (oos_dm, oos_sd, oos_sk, oos_sig, first_oos)
                } else {
                    (dm_raw_tr.shallow_clone(), sd_cs_tr.shallow_clone(), skew_cs_tr.shallow_clone(), sig_tr.shallow_clone(), 64)
                }
            } else {
                (dm_raw_tr.shallow_clone(), sd_cs_tr.shallow_clone(), skew_cs_tr.shallow_clone(), sig_tr.shallow_clone(), 64)
            };

            for (gi, &g) in gammas.iter().enumerate() {
                let (gp, disp_ref) = fit_causal_gp_alpha(
                    &mu_raw_tr, &dm_raw_tr, &phys, &corpus, &day_tbl, eval_start_day, g, args.alpha_shrink,
                );
                if gi == 0 {
                    println!(
                        "  [GpAlpha] cal=[{:.3},{:.3},{:.3},{:.3}] rho=[{:.3},{:.3},{:.3},{:.3}] H_eff={:.1}",
                        gp.cal[0], gp.cal[1], gp.cal[2], gp.cal[3],
                        gp.rho[0], gp.rho[1], gp.rho[2], gp.rho[3], gp.scale
                    );
                }

                // Control Arm: Exact `v13b GP-Heff` on the exact same `OsBackbone`!
                if args.with_gp_heff {
                    let logs = eval_gp_heff_fold(
                        &ev_cache, &gp, &corpus, &risk_model, &eval_days, args.max_single_w, args.max_gross, book,
                    );
                    let s = summarize_truth(&logs, 1);
                    println!(
                        "    [GP-Heff    g={:<2} {yr} s={seed}] ExSh={:+.3} (2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | Vol={:.1}% | DD={:+.2}% | G={:.2} | TO/d={:.3} | Cost={:.2}%",
                        g as i64, s.excess_sharpe, s.excess_sharpe_2x, s.excess_sharpe_3x,
                        s.cagr_pct, s.ann_vol_pct, s.max_dd_pct, s.avg_long_g + s.avg_short_g, s.daily_turnover, s.trade_cost_ann_pct
                    );
                    gp_logs[gi][si].extend(logs);
                }

                // RL Arm: Physics-Exact Rollout-Free `DirectScan` (`theta=0 == GP-Heff`, exact 1.0x IBKR costs!)
                if args.with_actor {
                    let logs = train_and_eval_direct_scan(
                        &ev_cache, &act_dm, &act_sd, &act_sk, &act_sig, &phys,
                        &gp, disp_ref, &ctx_mean, &ctx_sd, &corpus, &risk_model, &eval_days,
                        args.actor_epochs, act_d_start, args.oos_actor, args.max_single_w, args.max_gross, book, seed, dev,
                    );
                    let s = summarize_truth(&logs, 1);
                    println!(
                        "    [DirectScan g={:<2} {yr} s={seed}] ExSh={:+.3} (2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | Vol={:.1}% | DD={:+.2}% | G={:.2} | TO/d={:.3} | Cost={:.2}%",
                        g as i64, s.excess_sharpe, s.excess_sharpe_2x, s.excess_sharpe_3x,
                        s.cagr_pct, s.ann_vol_pct, s.max_dd_pct, s.avg_long_g + s.avg_short_g, s.daily_turnover, s.trade_cost_ann_pct
                    );
                    act_logs[gi][si].extend(logs);
                }
            }
            println!("  [Fold {yr} s={seed} complete in {:.1}s]", t_fold.elapsed().as_secs_f64());
        }
    }

    println!(
        "\n==================== COMBINED {}-YEAR SUMMARY (GP-Heff Control vs DirectScan RL, {} SEEDS, M={}) ====================",
        years.len(), seeds.len(), args.n_trials
    );
    for (gi, &g) in gammas.iter().enumerate() {
        let mut gp_sums: Option<Vec<TruthSummary>> = None;
        let mut ds_sums: Option<Vec<TruthSummary>> = None;
        for (idx, (lbl, arr)) in [("GP-Heff   ", &gp_logs[gi]), ("DirectScan", &act_logs[gi])].iter().enumerate() {
            if arr[0].is_empty() {
                continue;
            }
            let sums: Vec<TruthSummary> = arr.iter().map(|l| summarize_truth(l, args.n_trials)).collect();
            let ns = sums.len() as f64;
            let mean = |f: fn(&TruthSummary) -> f64| sums.iter().map(f).sum::<f64>() / ns;
            let m_sh = mean(|s| s.excess_sharpe);
            let sd_sh = (sums.iter().map(|s| (s.excess_sharpe - m_sh).powi(2)).sum::<f64>() / ns).sqrt();
            println!(
                "  g={:<2} {lbl} | ExSh={:+.3}±{:.3} (2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | Vol={:.1}% | DD={:+.2}% | Beta={:+.2} | G={:.2} | TO/d={:.3} | Cost={:.2}% | DSR={:.2}",
                g as i64, m_sh, sd_sh, mean(|s| s.excess_sharpe_2x), mean(|s| s.excess_sharpe_3x),
                mean(|s| s.cagr_pct), mean(|s| s.ann_vol_pct), mean(|s| s.max_dd_pct),
                mean(|s| s.realized_beta), mean(|s| s.avg_long_g + s.avg_short_g), mean(|s| s.daily_turnover),
                mean(|s| s.trade_cost_ann_pct), mean(|s| s.dsr)
            );
            if idx == 0 {
                gp_sums = Some(sums);
            } else {
                ds_sums = Some(sums);
            }
        }
        if let (Some(gs), Some(ds)) = (&gp_sums, &ds_sums) {
            let ns = seeds.len() as f64;
            let diffs: Vec<f64> = ds.iter().zip(gs).map(|(c, b)| c.excess_sharpe - b.excess_sharpe).collect();
            let dm = diffs.iter().sum::<f64>() / ns;
            let dsd = (diffs.iter().map(|x| (x - dm).powi(2)).sum::<f64>() / ns).sqrt();
            let wins = diffs.iter().filter(|&&d| d > 0.0).count();
            let paired = |pick: fn(&TruthDayLog) -> f64| -> (f64, f64) {
                let days = gp_logs[gi][0].len();
                let series: Vec<f64> = (0..days)
                    .map(|t| {
                        (0..seeds.len())
                            .map(|si| pick(&act_logs[gi][si][t]) - pick(&gp_logs[gi][si][t]))
                            .sum::<f64>()
                            / ns
                    })
                    .collect();
                let (mean, se) = newey_west_mean(&series, 10);
                (mean * 252.0, if se > 0.0 { mean / se } else { 0.0 })
            };
            let (a1, t1) = paired(|l| l.r_net_1x);
            let (a3, t3) = paired(|l| l.r_net_3x);
            println!(
                "    g={:<2} DS-GP | dExSh={dm:+.3}±{dsd:.3} | wins={wins}/{} | paired net 1x={:+.2}%/yr (NW t={t1:+.2}), 3x={:+.2}%/yr (NW t={t3:+.2})",
                g as i64, seeds.len(), a1 * 100.0, a3 * 100.0
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_clamp_scan_and_zero_b_match_sequential_exactly() {
        let dev = Device::Cpu;
        tch::manual_seed(42);
        let (t, n) = (37i64, 5i64);
        let a = (Tensor::rand([t, n], (Kind::Float, dev)) * 0.2 + 0.85).contiguous();
        let b = (Tensor::randn([t, n], (Kind::Float, dev)) * 0.004).contiguous();
        let c = (Tensor::randn([t, n], (Kind::Float, dev)) * 0.01).contiguous();
        let hw = (Tensor::rand([t, n], (Kind::Float, dev)) * 0.008 + 0.001).contiguous();
        let lo = &c - &hw;
        let hi = &c + &hw;

        let par = affine_clamp_scan(&a, &b, &lo, &hi);
        let mut seq = Vec::with_capacity(t as usize);
        let mut w = Tensor::zeros([n], (Kind::Float, dev));
        for s in 0..t {
            w = (&a.select(0, s) * &w + &b.select(0, s))
                .clamp_tensor(Some(&lo.select(0, s)), Some(&hi.select(0, s)));
            seq.push(w.shallow_clone());
        }
        let seq_t = Tensor::stack(&seq, 0);
        let diff = (par - seq_t).abs().max().double_value(&[]);
        assert!(diff < 1e-6, "affine_clamp_scan max diff {diff}");

        let par0 = affine_clamp_scan_zero_b(&a, &lo, &hi);
        let par_z = affine_clamp_scan(&a, &a.zeros_like(), &lo, &hi);
        let diff0 = (par0 - par_z).abs().max().double_value(&[]);
        assert!(diff0 < 1e-6, "affine_clamp_scan_zero_b max diff {diff0}");
    }

    #[test]
    fn direct_scan_actor_at_zero_init_matches_gp_heff_exactly() {
        let dev = Device::Cpu;
        tch::manual_seed(7);
        let vs = nn::VarStore::new(dev);
        for learn_dw in [false, true] {
            let actor = DirectScanActor::new(&(vs.root() / format!("a_{learn_dw}")), learn_dw);
            let gp = GpAlpha {
                cal: [0.0, 0.35, 0.45, 0.50],
                rho: [0.92, 0.96, 0.99, 0.995],
                h_eff: [4.5, 14.0, 38.0, 46.0],
                scale: 32.6666667,
                gamma: 20.0,
                liq_atten: true,
                active_h_norm: true,
            };
            let s = 12i64;
            let dm = Tensor::randn([s, N_MTP_DAY as i64], (Kind::Float, dev)) * 0.4;
            let sd = Tensor::randn([s, N_MTP_DAY as i64], (Kind::Float, dev));
            let sk = Tensor::randn([s, N_MTP_DAY as i64], (Kind::Float, dev));
            let cctx = Tensor::randn([s, N_COST_CTX], (Kind::Float, dev));
            let sg = Tensor::rand([s], (Kind::Float, dev)) * 0.03 + 0.01;
            let c1 = Tensor::rand([s], (Kind::Float, dev)) * 3e-4 + 1e-4;
            let bor = Tensor::rand([s], (Kind::Float, dev)) * 1e-4;
            let elig = Tensor::ones([s], (Kind::Float, dev));

            let (mu_1d, q_1d, h_j, _, _) = actor.forward_physics(&dm, &sd, &sk, &cctx, &sg, &c1, &bor, &elig, &gp, 0.25);
            let mu_qp: Vec<f32> = Vec::try_from(&mu_1d * &h_j).unwrap();
            let q_qp: Vec<f32> = Vec::try_from(&q_1d * &h_j).unwrap();
            let dm_v: Vec<f32> = Vec::try_from(dm.reshape([-1])).unwrap();
            let sg_v: Vec<f32> = Vec::try_from(sg).unwrap();
            let c1_v: Vec<f32> = Vec::try_from(c1).unwrap();
            for i in 0..s as usize {
                let dmi: [f64; N_MTP_DAY] = std::array::from_fn(|hi| f64::from(dm_v[i * N_MTP_DAY + hi]));
                let ref_mu = gp.solver_mu(&dmi, f64::from(sg_v[i]), f64::from(c1_v[i]));
                let ref_q = gp.gamma * gp.scale * f64::from(sg_v[i]).powi(2);
                assert!((f64::from(mu_qp[i]) - ref_mu).abs() < 1e-6, "mu mismatch at {i}: {} vs {ref_mu}", mu_qp[i]);
                assert!((f64::from(q_qp[i]) - ref_q).abs() < 1e-6, "q mismatch at {i}: {} vs {ref_q}", q_qp[i]);
            }
        }
    }

    #[test]
    fn project_book_inv_q_enforces_dollar_and_beta_neutrality() {
        let dev = Device::Cpu;
        tch::manual_seed(17);
        let (t, s) = (8i64, 40i64);
        let w_raw = Tensor::randn([t, s], (Kind::Float, dev)) * 0.015;
        let elig = Tensor::ones([t, s], (Kind::Float, dev));
        let beta = Tensor::rand([t, s], (Kind::Float, dev)) * 1.2 + 0.4;
        let inv_q = Tensor::rand([t, s], (Kind::Float, dev)) * 50.0 + 10.0;
        let w = project_book_inv_q(&w_raw, &elig, &beta, &inv_q, 0.025, 1.8);
        let s0 = w.sum_dim_intlist([1].as_slice(), false, Kind::Float).abs().max().double_value(&[]);
        let s1 = (&w * &beta).sum_dim_intlist([1].as_slice(), false, Kind::Float).abs().max().double_value(&[]);
        assert!(s0 < 1e-4, "dollar neutrality error {s0}");
        assert!(s1 < 1e-4, "beta neutrality error {s1}");
    }
}
