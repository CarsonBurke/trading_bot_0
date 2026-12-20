//! Per-bar execution data for intraday accounting (`eval_truth_bar.rs`).
//!
//! `Pit5mCache` keeps only normalized, clamped bar observables plus raw open/close, and only for
//! stock-days its model windows need. Its keep rule looks ahead: it uses `active[u]`, which depends on
//! day `u`'s 15:30 price. This sidecar stores raw VWAP, dollar volume, high, low and close for every
//! stock-day an accounting record can touch: the record's own day `d` and the next morning `d + 1`,
//! for every `d` where the name is point-in-time eligible. That rule uses only eligibility, which is
//! known before `d`. It carries its own block layout, stored in the file.

use anyhow::{bail, Result};
use rayon::prelude::*;
use shared::bars::{bar_file_path, BarFile};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

use super::dataset::BARS_PER_DAY_5M;
use super::eval_truth::PitDailyCorpus;
use super::eval_truth_bar::{adv_tier, BarMark, BarMarks, TodCostProfile, N_ADV_TIERS};
use super::ntp_mtp::ny_ymd_and_slot;

const MAGIC: &[u8; 8] = b"PIT5MEX2";
const S: usize = BARS_PER_DAY_5M;

/// Raw per-bar execution fields, `[n_blocks * 78]` each.
pub struct BarExec {
    pub n_days: usize,
    pub n_stocks: usize,
    /// Block of stock `j` on day `d` at `j * n_days + d`, `u32::MAX` if not stored.
    pub day_block: Vec<u32>,
    /// Volume-weighted average price; 0 when the bar has no print.
    pub vwap: Vec<f32>,
    /// Dollar volume, `volume * vwap`.
    pub dvol: Vec<f32>,
    pub high: Vec<f32>,
    pub low: Vec<f32>,
    pub close: Vec<f32>,
}

impl BarMarks for BarExec {
    #[inline]
    fn mark(&self, j: usize, d: usize, slot: usize) -> Option<BarMark> {
        let i = self.bar(j, d, slot)?;
        let (vwap, dvol) = (f64::from(self.vwap[i]), f64::from(self.dvol[i]));
        (vwap > 0.0 && dvol > 0.0).then_some(BarMark { vwap, dvol })
    }
}

impl BarExec {
    pub fn load_or_build(bars_dir: &Path, corpus: &PitDailyCorpus, path: &Path) -> Result<Self> {
        if path.exists() {
            match Self::load(path, corpus) {
                Ok(c) => return Ok(c),
                Err(e) => eprintln!("  [BarExec] {} unusable ({e}); rebuilding", path.display()),
            }
        }
        let built = Self::build(bars_dir, corpus)?;
        built.save(path)?;
        Ok(built)
    }

    /// Bar index of stock `j`'s bar at `slot` on day `d`, if that stock-day is stored.
    #[inline]
    pub fn bar(&self, j: usize, d: usize, slot: usize) -> Option<usize> {
        if d >= self.n_days {
            return None;
        }
        let b = self.day_block[j * self.n_days + d];
        (b != u32::MAX).then(|| b as usize * S + slot)
    }

    fn build(bars_dir: &Path, corpus: &PitDailyCorpus) -> Result<Self> {
        let t0 = Instant::now();
        let (n_days, n_stocks) = (corpus.n_days, corpus.n_stocks);
        let date_to_day: HashMap<(i32, u32, u32), usize> =
            corpus.day_ymd.iter().enumerate().map(|(d, &ymd)| (ymd, d)).collect();
        let elig = |j: usize, d: usize| corpus.pit_eligible[d * n_stocks + j];
        let per_stock: Vec<(Vec<usize>, Vec<[f32; 5]>)> = (0..n_stocks)
            .into_par_iter()
            .map(|j| {
                let days: Vec<usize> = (0..n_days).filter(|&d| elig(j, d) || (d > 0 && elig(j, d - 1))).collect();
                let mut rows = vec![[0.0f32; 5]; days.len() * S];
                if days.is_empty() {
                    return (days, rows);
                }
                let pos: HashMap<usize, usize> = days.iter().enumerate().map(|(bi, &d)| (d, bi)).collect();
                if let Ok(bf) = BarFile::open(&bar_file_path(bars_dir, &corpus.symbols[j], 300)) {
                    for b in bf.bars() {
                        let Some((ymd, slot)) = ny_ymd_and_slot(b.ts()) else { continue };
                        let Some(&bi) = date_to_day.get(&ymd).and_then(|d| pos.get(d)) else { continue };
                        let (o, c) = (b.open, b.close);
                        if !(o.is_finite() && c.is_finite() && o > 0.0 && c > 0.0) {
                            continue;
                        }
                        let vw = if b.vwap.is_finite() && b.vwap > 0.0 { b.vwap } else { c };
                        let v = if b.volume.is_finite() { b.volume.max(0.0) } else { 0.0 };
                        rows[bi * S + slot] = [vw, v * vw, b.high.max(o).max(c), b.low.min(o).min(c).max(1e-4), c];
                    }
                }
                (days, rows)
            })
            .collect();
        let n_blocks: usize = per_stock.iter().map(|(d, _)| d.len()).sum();
        let mut ex = BarExec {
            n_days,
            n_stocks,
            day_block: vec![u32::MAX; n_stocks * n_days],
            vwap: Vec::with_capacity(n_blocks * S),
            dvol: Vec::with_capacity(n_blocks * S),
            high: Vec::with_capacity(n_blocks * S),
            low: Vec::with_capacity(n_blocks * S),
            close: Vec::with_capacity(n_blocks * S),
        };
        let mut blk = 0u32;
        for (j, (days, rows)) in per_stock.into_iter().enumerate() {
            for d in days {
                ex.day_block[j * n_days + d] = blk;
                blk += 1;
            }
            for r in rows {
                ex.vwap.push(r[0]);
                ex.dvol.push(r[1]);
                ex.high.push(r[2]);
                ex.low.push(r[3]);
                ex.close.push(r[4]);
            }
        }
        println!(
            "Built BarExec in {:.1}s: {} stock-days, {:.1}M bars",
            t0.elapsed().as_secs_f64(),
            n_blocks,
            (n_blocks * S) as f64 / 1e6
        );
        Ok(ex)
    }

    fn save(&self, path: &Path) -> Result<()> {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)?;
        }
        let mut w = BufWriter::with_capacity(1 << 20, File::create(path)?);
        w.write_all(MAGIC)?;
        for x in [self.n_days, self.n_stocks, self.vwap.len()] {
            w.write_all(&(x as u64).to_le_bytes())?;
        }
        w.write_all(bytemuck::cast_slice(&self.day_block))?;
        for v in [&self.vwap, &self.dvol, &self.high, &self.low, &self.close] {
            w.write_all(bytemuck::cast_slice(v))?;
        }
        w.flush()?;
        Ok(())
    }

    fn load(path: &Path, corpus: &PitDailyCorpus) -> Result<Self> {
        let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            bail!("bad BarExec magic");
        }
        let mut hdr = [0usize; 3];
        for h in &mut hdr {
            let mut u = [0u8; 8];
            r.read_exact(&mut u)?;
            *h = u64::from_le_bytes(u) as usize;
        }
        let [n_days, n_stocks, n_bars] = hdr;
        if n_days != corpus.n_days || n_stocks != corpus.n_stocks {
            bail!("BarExec shape does not match the corpus");
        }
        let mut day_block = vec![0u32; n_days * n_stocks];
        r.read_exact(bytemuck::cast_slice_mut(&mut day_block))?;
        let n_blocks = day_block.iter().filter(|&&b| b != u32::MAX).count();
        if n_blocks * S != n_bars {
            bail!("BarExec block table does not match its bar count");
        }
        let mut read = || -> Result<Vec<f32>> {
            let mut v = vec![0.0f32; n_bars];
            r.read_exact(bytemuck::cast_slice_mut(&mut v))?;
            Ok(v)
        };
        Ok(BarExec { n_days, n_stocks, day_block, vwap: read()?, dvol: read()?, high: read()?, low: read()?, close: read()? })
    }

    /// Time-of-day cost profile per ADV tier, estimated on `days` (use days before the dev window),
    /// pooling the point-in-time eligible stock-days of each tier.
    ///
    /// * Half-spread: the Abdi–Ranaldo (2017) close/high/low estimator
    ///   `s^2 = 4 E[(c_t - eta_t)(c_t - eta_{t+1})]`, `eta` the log mid-range, over consecutive bars of
    ///   one session. The last slot reuses its neighbour.
    /// * Impact: the slot's share of session variance (Parkinson range variance) and of session dollar
    ///   volume, over stock-days with a print in every slot. Square-root impact over one bar scales as
    ///   `sqrt(variance share / volume share)`.
    pub fn tod_cost_profile(&self, corpus: &PitDailyCorpus, days: &[usize]) -> TodCostProfile {
        let n = self.n_stocks;
        // ar sum, ar count, volume share, variance share; day counts per tier.
        type Acc = ([[[f64; S]; N_ADV_TIERS]; 4], [f64; N_ADV_TIERS]);
        let zero = || -> Acc { ([[[0.0; S]; N_ADV_TIERS]; 4], [0.0; N_ADV_TIERS]) };
        let (acc, n_full) = days
            .par_iter()
            .map(|&d| {
                let (mut a, mut nf) = zero();
                for j in (0..n).filter(|&j| corpus.pit_eligible[d * n + j]) {
                    let Some(b0) = self.bar(j, d, 0) else { continue };
                    let t = adv_tier(f64::from(corpus.daily_adv[d * n + j]));
                    let live = |x: usize| self.vwap[x] > 0.0;
                    let eta = |x: usize| 0.5 * (f64::from(self.high[x]).ln() + f64::from(self.low[x]).ln());
                    for slot in 0..S - 1 {
                        let (i, k) = (b0 + slot, b0 + slot + 1);
                        if live(i) && live(k) {
                            let ct = f64::from(self.close[i]).ln();
                            let x = (ct - eta(i)) * (ct - eta(k));
                            if x.is_finite() {
                                a[0][t][slot] += x;
                                a[1][t][slot] += 1.0;
                            }
                        }
                    }
                    if !(0..S).all(|s| live(b0 + s)) {
                        continue;
                    }
                    let pk = |x: usize| (f64::from(self.high[x]) / f64::from(self.low[x])).ln().powi(2);
                    let dv: f64 = (0..S).map(|s| f64::from(self.dvol[b0 + s])).sum();
                    let var: f64 = (0..S).map(|s| pk(b0 + s)).sum();
                    if dv > 0.0 && var > 0.0 {
                        for s in 0..S {
                            a[2][t][s] += f64::from(self.dvol[b0 + s]) / dv;
                            a[3][t][s] += pk(b0 + s) / var;
                        }
                        nf[t] += 1.0;
                    }
                }
                (a, nf)
            })
            .reduce(zero, |(mut xa, mut xn), (ya, yn)| {
                for (p, q) in xa.iter_mut().flatten().flatten().zip(ya.iter().flatten().flatten()) {
                    *p += q;
                }
                for (p, q) in xn.iter_mut().zip(yn) {
                    *p += q;
                }
                (xa, xn)
            });
        let mut spread = [[0.0f64; S]; N_ADV_TIERS];
        let mut vol_share = [[0.0f64; S]; N_ADV_TIERS];
        let mut var_share = [[0.0f64; S]; N_ADV_TIERS];
        for t in 0..N_ADV_TIERS {
            for s in 0..S - 1 {
                spread[t][s] = (4.0 * acc[0][t][s] / acc[1][t][s].max(1.0)).max(0.0).sqrt();
            }
            spread[t][S - 1] = spread[t][S - 2];
            let nd = n_full[t].max(1.0);
            for s in 0..S {
                vol_share[t][s] = acc[2][t][s] / nd;
                var_share[t][s] = acc[3][t][s] / nd;
            }
        }
        TodCostProfile::from_estimates(&spread, &vol_share, &var_share)
    }
}
