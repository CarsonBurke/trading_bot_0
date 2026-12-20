//! Per-bar forecast audit for the frozen Level-1 `Bar5mNet` (`bar-forecast` subcommand).
//!
//! For every step `k` of every accounting record (see `eval_truth_bar`), the decision uses the
//! 78-bar window that ends at the bar before the fill bar and fills at the fill bar's VWAP. This
//! module decodes the MTP mean forecast at that decision point and scores it against the
//! *executable* beta-hedged simple return `VWAP[fill + h] / VWAP[fill] - 1 - beta_15m * r_SPY`. It
//! reports, per horizon and time-of-day bucket:
//!
//! * mean cross-sectional rank IC per day, with a t-statistic across days;
//! * the pooled calibration slope of realized on predicted simple return;
//! * half the top-minus-bottom decile spread (gross edge per leg, bp) against the per-leg round-trip
//!   spread and commission at that slot (impact excluded: it depends on book size).
//!
//! Train-sample, purge-gap and eval days are scored separately. If the frozen trunk memorized its
//! training windows, train IC would sit well above gap and eval IC.

use super::*;
use crate::torch::intraday_5m::bar_exec::BarExec;
use crate::torch::intraday_5m::eval_truth_bar::{adv_tier, step_slot, BarMarks, TodCostProfile, STEPS_PER_RECORD};

#[derive(Args, Debug, Clone)]
pub struct BarForecastArgs {
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("bars"))]
    pub bars_dir: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("universe.json"))]
    pub universe_json: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("pit_daily_corpus_N1469.bin"))]
    pub corpus_cache: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("pit_5m_stream_N1469.bin"))]
    pub stream_cache: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("pit_5m_exec_N1469.bin"))]
    pub exec_cache: PathBuf,
    #[arg(long, default_value_t = 500)]
    pub pit_top_k: usize,
    /// Run whose per-year L1 checkpoints (`l1_seed_{seed}.safetensors`) are audited.
    #[arg(long, default_value = "ntp_mtp_v13b_pw80_intra")]
    pub run: String,
    #[arg(long, default_value = "2022,2023,2024,2025")]
    pub years: String,
    #[arg(long, default_value_t = 202)]
    pub seed: i64,
    #[arg(long, default_value_t = 128)]
    pub d_model: i64,
    #[arg(long, default_value_t = 4)]
    pub n_layers: usize,
    #[arg(long, default_value_t = 4)]
    pub n_heads: i64,
    /// Score every `day_stride`-th day of each set (1 = all days).
    #[arg(long, default_value_t = 1)]
    pub day_stride: usize,
    /// Training days scored for the memorization check (the last ones before the purge gap).
    #[arg(long, default_value_t = 120)]
    pub train_sample_days: usize,
    /// Only build or verify the execution cache and print the time-of-day cost profile.
    #[arg(long, default_value_t = false)]
    pub build_exec_only: bool,
}

/// Realized-return horizons in bars; each matches an MTP head.
const AUDIT_H: [usize; 4] = [1, 4, 12, 78];
const AUDIT_MTP_IDX: [usize; 4] = [0, 1, 2, 3];
/// Time-of-day buckets over record steps.
const BUCKETS: [(&str, usize, usize); 6] = [
    ("15:30 fill", 0, 1),
    ("15:35-15:55", 1, 6),
    ("09:30 open", 6, 7),
    ("09:35-10:25", 7, 18),
    ("10:30-14:55", 18, 72),
    ("15:00-15:25", 72, 78),
];

fn bucket_of(k: usize) -> usize {
    BUCKETS.iter().position(|&(_, a, b)| k >= a && k < b).unwrap()
}

/// Running statistics of one (horizon, bucket) cell.
#[derive(Clone, Default)]
struct Cell {
    day_ic: Vec<f64>,
    cur_ic_sum: f64,
    cur_ic_n: f64,
    sxy: f64,
    sxx: f64,
    n: f64,
    spread_sum: f64,
    spread_n: f64,
    cost_sum: f64,
}

impl Cell {
    fn close_day(&mut self) {
        if self.cur_ic_n > 0.0 {
            self.day_ic.push(self.cur_ic_sum / self.cur_ic_n);
        }
        self.cur_ic_sum = 0.0;
        self.cur_ic_n = 0.0;
    }
}

fn ranks(x: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let mut r = vec![0.0; x.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && x[idx[j + 1]] == x[idx[i]] {
            j += 1;
        }
        let avg = 0.5 * (i + j) as f64;
        for &t in &idx[i..=j] {
            r[t] = avg;
        }
        i = j + 1;
    }
    r
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma) * (x - ma);
        sbb += (y - mb) * (y - mb);
    }
    if saa > 0.0 && sbb > 0.0 {
        sab / (saa * sbb).sqrt()
    } else {
        0.0
    }
}

pub fn run_bar_forecast(args: BarForecastArgs) -> Result<()> {
    let corpus = PitDailyCorpus::load_or_build(&args.bars_dir, &args.universe_json, &args.corpus_cache, args.pit_top_k)?;
    let cache = Pit5mCache::load_or_build(&args.bars_dir, &corpus, &args.stream_cache)?;
    let exec = BarExec::load_or_build(&args.bars_dir, &corpus, &args.exec_cache)?;
    let t_d = corpus.n_days;

    // Time-of-day costs from the three years before the dev window only.
    let pre_dev: Vec<usize> = (0..t_d)
        .filter(|&d| corpus.day_ts_ms[d] >= utc_year_start_ms(2019) && corpus.day_ts_ms[d] < utc_year_start_ms(2022))
        .collect();
    let tod = exec.tod_cost_profile(&corpus, &pre_dev);
    println!("Time-of-day cost profile (2019-2021, relative to 15:30):");
    for (name, a, b) in BUCKETS {
        let slots: Vec<usize> = (a..b).map(|k| step_slot(k).1).collect();
        let m = |v: &[f64; BARS_PER_DAY_5M]| slots.iter().map(|&s| v[s]).sum::<f64>() / slots.len() as f64;
        println!(
            "  {name:<12} spread x{:.2}/{:.2}/{:.2}  impact x{:.2}/{:.2}/{:.2}  (ADV >=200M / >=30M / <30M)",
            m(&tod.spread[0]), m(&tod.spread[1]), m(&tod.spread[2]), m(&tod.impact[0]), m(&tod.impact[1]), m(&tod.impact[2])
        );
    }
    if args.build_exec_only {
        return Ok(());
    }

    let dev = if tch::Cuda::is_available() { Device::Cuda(0) } else { bail!("GPU required for bar-forecast") };
    let beta_15m = compute_causal_beta_15m(&cache, &corpus);
    let years: Vec<i32> = args.years.split(',').filter_map(|s| s.trim().parse().ok()).collect();
    if years.contains(&2026) {
        bail!("2026 is a spent holdout; the bar-forecast audit is dev-only");
    }
    let ms_day: i64 = 86_400 * 1000;

    for &yr in &years {
        let eval_start = utc_year_start_ms(yr);
        let eval_end = utc_year_start_ms(yr + 1);
        let train_end = eval_start - 92 * ms_day;
        let train_days: Vec<usize> = (0..t_d).filter(|&d| corpus.day_ts_ms[d] < train_end).collect();
        let train_max_g = (train_days.last().copied().unwrap_or(0) + 1) * BARS_PER_DAY_5M;
        let bar_sup = Bar5mSupports::fit_strict_train(&cache, &corpus, &train_days, train_max_g, 77 + yr as u64);

        let mut vs = nn::VarStore::new(dev);
        let net = Bar5mNet::new(&vs.root(), args.d_model, args.n_layers, args.n_heads, 0.0);
        let ckpt = PathBuf::from(shared::paths::TRAINING_PATH)
            .join("ntp_mtp_runs")
            .join(format!("{}_{yr}", args.run))
            .join(format!("l1_seed_{}.safetensors", args.seed));
        vs.load(&ckpt).with_context(|| format!("loading {}", ckpt.display()))?;
        let mut c_flat = vec![0.0f32; N_MTP_BAR * N_QUANT_BINS];
        for hi in 0..N_MTP_BAR {
            c_flat[hi * N_QUANT_BINS..(hi + 1) * N_QUANT_BINS].copy_from_slice(&bar_sup.mtp[hi].centers);
        }
        let centers = Tensor::from_slice(&c_flat).reshape([1, N_MTP_BAR as i64, N_QUANT_BINS as i64]).to_device(dev);

        // Records need day d + 1 inside the same set's horizon, and every realized exit must stay before
        // the set's end so no set scores returns from the next one.
        let sets: [(&str, Vec<usize>); 3] = [
            ("train-tail", {
                let tail = train_days.len().saturating_sub(args.train_sample_days);
                train_days[tail..].to_vec()
            }),
            ("purge-gap", (0..t_d).filter(|&d| corpus.day_ts_ms[d] >= train_end && corpus.day_ts_ms[d] < eval_start).collect()),
            ("eval", (0..t_d).filter(|&d| corpus.day_ts_ms[d] >= eval_start && corpus.day_ts_ms[d] < eval_end).collect()),
        ];
        println!("\n=== bar-forecast audit {yr} | run {} seed {} ===", args.run, args.seed);
        for (set_name, set_days) in sets {
            let last_day = match set_days.last() {
                Some(&d) => d,
                None => continue,
            };
            let max_exit_g = (last_day + 2) * BARS_PER_DAY_5M; // one record past the set's last day
            let days: Vec<usize> =
                set_days.iter().copied().filter(|&d| d + 1 < t_d).step_by(args.day_stride.max(1)).collect();
            let t0 = Instant::now();
            let cells = audit_days(
                &net, &cache, &corpus, &exec, &tod, &beta_15m, &centers, &days, max_exit_g.min(t_d * BARS_PER_DAY_5M), dev,
            );
            println!("  [{set_name}] {} days in {:.0}s", days.len(), t0.elapsed().as_secs_f64());
            println!("    {:<12} {:>4} {:>8} {:>6} {:>7} {:>9} {:>8}", "bucket", "h", "rankIC", "t", "slope", "edge/leg", "RTcost");
            for (bi, (bname, _, _)) in BUCKETS.iter().enumerate() {
                for (hi, &h) in AUDIT_H.iter().enumerate() {
                    let c = &cells[hi * BUCKETS.len() + bi];
                    let nd = c.day_ic.len() as f64;
                    if nd < 2.0 {
                        continue;
                    }
                    let m = c.day_ic.iter().sum::<f64>() / nd;
                    let sd = (c.day_ic.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (nd - 1.0)).sqrt();
                    let slope = if c.sxx > 0.0 { c.sxy / c.sxx } else { 0.0 };
                    println!(
                        "    {:<12} {:>4} {:>+8.4} {:>6.2} {:>+7.3} {:>+9.2} {:>8.2}",
                        bname,
                        h,
                        m,
                        m / (sd / nd.sqrt()).max(1e-12),
                        slope,
                        1e4 * c.spread_sum / c.spread_n.max(1.0),
                        1e4 * c.cost_sum / c.spread_n.max(1.0),
                    );
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn audit_days(
    net: &Bar5mNet,
    cache: &Pit5mCache,
    corpus: &PitDailyCorpus,
    exec: &BarExec,
    tod: &TodCostProfile,
    beta_15m: &[f32],
    centers: &Tensor,
    days: &[usize],
    max_exit_g: usize,
    dev: Device,
) -> Vec<Cell> {
    let n = corpus.n_stocks;
    let nb = BUCKETS.len();
    let mut cells = vec![Cell::default(); AUDIT_H.len() * nb];
    let win = L_5M_CTX * N_MODEL_IN;
    let _ng = tch::no_grad_guard();
    let vwap_g = |j: usize, g: usize| -> Option<f64> {
        let d = g / BARS_PER_DAY_5M;
        if d >= corpus.n_days {
            return None;
        }
        exec.mark(j, d, g % BARS_PER_DAY_5M).map(|m| m.vwap)
    };
    let spy_c = |g: usize| f64::from(cache.spy_close[g]);

    for &d in days {
        let stocks: Vec<usize> = (0..n)
            .filter(|&j| corpus.pit_eligible[d * n + j] && corpus.active[d * n + j] && exec.bar(j, d, 0).is_some())
            .collect();
        if stocks.len() < 50 {
            continue;
        }
        // One GPU batch per 6 steps keeps ~3k windows in flight.
        for k_lo in (0..STEPS_PER_RECORD).step_by(6) {
            let ks: Vec<usize> = (k_lo..(k_lo + 6).min(STEPS_PER_RECORD)).collect();
            let items: Vec<(usize, usize)> = ks.iter().flat_map(|&k| stocks.iter().map(move |&j| (k, j))).collect();
            let mut x = vec![0.0f32; items.len() * win];
            let ok: Vec<bool> = x
                .par_chunks_mut(win)
                .zip(items.par_iter())
                .map(|(dst, &(k, j))| {
                    let (off, slot) = step_slot(k);
                    let g_fill = (d + off) * BARS_PER_DAY_5M + slot;
                    cache.extract_5m_window(j, g_fill - 1, dst)
                })
                .collect();
            let keep: Vec<usize> = (0..items.len()).filter(|&i| ok[i]).collect();
            if keep.is_empty() {
                continue;
            }
            let mut xk = Vec::with_capacity(keep.len() * win);
            for &i in &keep {
                xk.extend_from_slice(&x[i * win..(i + 1) * win]);
            }
            let xt = Tensor::from_slice(&xk).reshape([keep.len() as i64, L_5M_CTX as i64, N_MODEL_IN as i64]).to_device(dev);
            let (_, mtp_l, _) = net.forward_day_token(&xt);
            let mu = (mtp_l.softmax(-1, Kind::Float) * centers).sum_dim_intlist([-1].as_slice(), false, Kind::Float);
            let mu: Vec<f32> = Vec::try_from(mu.to_device(Device::Cpu).reshape([-1])).unwrap();

            for &k in &ks {
                let (off, slot) = step_slot(k);
                let g_fill = (d + off) * BARS_PER_DAY_5M + slot;
                let b = bucket_of(k);
                for (hi, &h) in AUDIT_H.iter().enumerate() {
                    let g_exit = g_fill + h;
                    if g_exit >= max_exit_g {
                        continue;
                    }
                    let (mut pred, mut real, mut cost) = (Vec::new(), Vec::new(), Vec::new());
                    let (s0, s1) = (spy_c(g_fill - 1), spy_c(g_exit - 1));
                    let r_spy = if s0 > 0.0 && s1 > 0.0 { s1 / s0 - 1.0 } else { 0.0 };
                    for (ii, &i) in keep.iter().enumerate() {
                        let (ki, j) = items[i];
                        if ki != k {
                            continue;
                        }
                        let (Some(p0), Some(p1)) = (vwap_g(j, g_fill), vwap_g(j, g_exit)) else { continue };
                        let c_idx = d * n + j;
                        let sig_bar = f64::from(corpus.sigma_1d[c_idx]).clamp(0.005, 0.15) / (BARS_PER_DAY_5M as f64).sqrt();
                        let z = f64::from(mu[ii * N_MTP_BAR + AUDIT_MTP_IDX[hi]]);
                        pred.push(z * sig_bar * (h as f64).sqrt());
                        real.push(p1 / p0 - 1.0 - f64::from(beta_15m[c_idx]) * r_spy);
                        // Round trip per leg: half-spread in and out at their slots, plus two commissions.
                        let adv = f64::from(corpus.daily_adv[c_idx]).max(1e6);
                        let slot_exit = g_exit % BARS_PER_DAY_5M;
                        let t = adv_tier(adv);
                        cost.push(base_half_spread(adv) * (tod.spread[t][slot] + tod.spread[t][slot_exit]) + 2.0 * 0.75e-4);
                    }
                    if pred.len() < 50 {
                        continue;
                    }
                    let cell = &mut cells[hi * nb + b];
                    cell.cur_ic_sum += pearson(&ranks(&pred), &ranks(&real));
                    cell.cur_ic_n += 1.0;
                    let mp = pred.iter().sum::<f64>() / pred.len() as f64;
                    let mr = real.iter().sum::<f64>() / real.len() as f64;
                    for (p, r) in pred.iter().zip(&real) {
                        cell.sxy += (p - mp) * (r - mr);
                        cell.sxx += (p - mp) * (p - mp);
                    }
                    cell.n += pred.len() as f64;
                    let mut order: Vec<usize> = (0..pred.len()).collect();
                    order.sort_by(|&a, &b| pred[a].total_cmp(&pred[b]));
                    let q = (pred.len() / 10).max(1);
                    let top = order[order.len() - q..].iter().map(|&i| real[i]).sum::<f64>() / q as f64;
                    let bot = order[..q].iter().map(|&i| real[i]).sum::<f64>() / q as f64;
                    cell.spread_sum += 0.5 * (top - bot); // per leg, comparable to a one-leg round trip
                    cell.spread_n += 1.0;
                    cell.cost_sum += order.iter().map(|&i| cost[i]).sum::<f64>() / order.len() as f64;
                }
            }
        }
        for c in &mut cells {
            c.close_day();
        }
    }
    cells
}
