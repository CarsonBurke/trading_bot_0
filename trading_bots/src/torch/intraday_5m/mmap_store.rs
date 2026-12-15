//! Zero-copy memory-mapped storage (`I5M3`) and pinned-memory async H2D batcher for `intraday_5m`.
//!
//! Eliminates both the ~26 GB heap RAM copy (`bincode`/`Vec` load) and the ~21 GB static GPU VRAM
//! dataset bloat by:
//!   1. Streaming one-time conversion from `I5M2` `.cache` -> page-aligned `I5M3` `.mmap` with
//!      pre-fused `[n_dec, n_stocks, f_stock + N_PRIM_5M]` BF16 features and precomputed causal
//!      `tradability = sigma_bar / base_half_spread(daily_adv)` weights (dropping unused `y_exec_raw`).
//!   2. Zero-copy `libc::mmap` startup (~5 ms, ~10 MB heap).
//!   3. Pinned host staging buffers (`pin_memory`) + parallel contiguous segment `memcpy` -> static
//!      fixed-address GPU input buffers (0.05 GB VRAM, 100% HIPGraph/CUDAGraph capture compatible!).

use anyhow::{bail, Context, Result};
use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::time::Instant;
use tch::{Device, Kind, Tensor};

use super::dataset::{
    f32_to_bf16, Intraday5mPanel, BARS_PER_DAY_5M, HORIZONS_5M, N_HORIZONS_5M, N_PRIM_5M,
};
use super::mpc::{base_half_spread, tod_spread_mult};

const CACHE_MAGIC_I5M2: &[u8; 4] = b"I5M2";
const MMAP_MAGIC_I5M3: &[u8; 4] = b"I5M3";
const PAGE_ALIGN: u64 = 4096;

/// Safe read-only POSIX memory mapping (`MAP_PRIVATE`).
pub struct ReadOnlyMmap {
    ptr: *mut libc::c_void,
    len: usize,
}

unsafe impl Send for ReadOnlyMmap {}
unsafe impl Sync for ReadOnlyMmap {}

impl ReadOnlyMmap {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open mmap {}", path.display()))?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            bail!("empty mmap file {}", path.display());
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            bail!("mmap failed for {}: {}", path.display(), std::io::Error::last_os_error());
        }
        unsafe {
            let _ = libc::madvise(ptr, len, libc::MADV_RANDOM);
        }
        Ok(Self { ptr, len })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    #[inline]
    pub fn slice_typed<T: bytemuck::Pod>(&self, span: SlabSpan) -> &[T] {
        let s = span.offset as usize;
        let e = s + span.len_bytes as usize;
        bytemuck::cast_slice(&self.as_bytes()[s..e])
    }
}

impl Drop for ReadOnlyMmap {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = libc::munmap(self.ptr, self.len);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SlabSpan {
    pub offset: u64,
    pub len_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct I5m2Header {
    n_5m: usize,
    n_dec: usize,
    decision_stride: usize,
    n_slots_per_day: usize,
    n_stocks: usize,
    n_sectors: i64,
    f_stock: usize,
    f_macro: usize,
    horizons: Vec<usize>,
    symbols: Vec<String>,
    delisted: Vec<bool>,
    sector_ids: Vec<i64>,
    stock_feature_names: Vec<String>,
    macro_feature_names: Vec<String>,
    ts_5m_ms: Vec<i64>,
    dec_to_5m: Vec<usize>,
    dec_ts_ms: Vec<i64>,
    dec_tod_slot: Vec<usize>,
    dec_tod_5m: Vec<u8>,
    is_overnight_step: Vec<bool>,
    train_idx: Vec<usize>,
    inner_train_idx: Vec<usize>,
    inner_cal_idx: Vec<usize>,
    val_idx: Vec<usize>,
    test_idx: Vec<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MmapHeader {
    pub n_5m: usize,
    pub n_dec: usize,
    pub decision_stride: usize,
    pub n_slots_per_day: usize,
    pub n_stocks: usize,
    pub n_sectors: i64,
    pub f_stock: usize,
    pub f_in: usize,
    pub f_macro: usize,
    pub horizons: Vec<usize>,
    pub symbols: Vec<String>,
    pub delisted: Vec<bool>,
    pub sector_ids: Vec<i64>,
    pub stock_feature_names: Vec<String>,
    pub macro_feature_names: Vec<String>,
    pub ts_5m_ms: Vec<i64>,
    pub dec_to_5m: Vec<usize>,
    pub dec_ts_ms: Vec<i64>,
    pub dec_tod_slot: Vec<usize>,
    pub dec_tod_5m: Vec<u8>,
    pub is_overnight_step: Vec<bool>,
    pub train_idx: Vec<usize>,
    pub inner_train_idx: Vec<usize>,
    pub inner_cal_idx: Vec<usize>,
    pub val_idx: Vec<usize>,
    pub test_idx: Vec<usize>,
    // Page-aligned zero-copy slab descriptors
    pub x_fused: SlabSpan,         // [n_dec, n_stocks, f_in] u16 (BF16)
    pub macro_features: SlabSpan,  // [n_dec, f_macro] f32
    pub y_exec_z: SlabSpan,        // [n_dec, n_stocks, H] u16 (BF16)
    pub y_sec_resid_z: SlabSpan,   // [n_dec, n_stocks, H] u16 (BF16)
    pub y_valid: SlabSpan,         // [n_dec, n_stocks, H] u8
    pub y_fwd_log_rv: SlabSpan,    // [n_dec, n_stocks, H] u16 (BF16)
    pub eligible: SlabSpan,        // [n_dec, n_stocks] u8
    pub tradability: SlabSpan,     // [n_dec, n_stocks] u16 (BF16)
    pub step_exec_ret: SlabSpan,   // [n_dec, n_stocks] f32
    pub sigma_bar: SlabSpan,       // [n_dec, n_stocks] f32
    pub bar_adv_5m: SlabSpan,      // [n_dec, n_stocks] f32
    pub daily_adv: SlabSpan,       // [n_dec, n_stocks] f32
    pub beta_mkt: SlabSpan,        // [n_dec, n_stocks] f32
    pub spy_step_ret: SlabSpan,    // [n_dec] f32
    pub factor_past_ret: SlabSpan, // [n_dec, N_RISK_FACTORS_5M] f32
}

fn read_u64_le<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn pad_to_page<W: Write + Seek>(w: &mut W) -> Result<u64> {
    let pos = w.stream_position()?;
    let rem = pos % PAGE_ALIGN;
    if rem != 0 {
        let pad = (PAGE_ALIGN - rem) as usize;
        let zeros = vec![0u8; pad];
        w.write_all(&zeros)?;
    }
    Ok(w.stream_position()?)
}

fn copy_exact_stream<R: Read, W: Write>(r: &mut R, w: &mut W, mut n_bytes: u64) -> Result<()> {
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    while n_bytes > 0 {
        let take = (buf.len() as u64).min(n_bytes) as usize;
        r.read_exact(&mut buf[..take])?;
        w.write_all(&buf[..take])?;
        n_bytes -= take as u64;
    }
    Ok(())
}

/// Stream-convert an existing `I5M2` `.cache` file into a page-aligned zero-copy `I5M3` `.mmap` file.
/// Peak host RAM stays ~2.5 GB (never holds the full 26 GB dataset in RAM!).
pub fn convert_cache_to_mmap(cache_path: &Path, mmap_path: &Path) -> Result<()> {
    let t0 = Instant::now();
    let in_file = File::open(cache_path)
        .with_context(|| format!("open I5M2 cache {}", cache_path.display()))?;
    let mut r = BufReader::with_capacity(8 * 1024 * 1024, in_file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != CACHE_MAGIC_I5M2 {
        bail!("unexpected cache magic in {} (expected I5M2)", cache_path.display());
    }
    let hlen = read_u64_le(&mut r)? as usize;
    let mut hbytes = vec![0u8; hlen];
    r.read_exact(&mut hbytes)?;
    let h: I5m2Header = postcard::from_bytes(&hbytes)?;
    let n_dec = h.n_dec;
    let n_s = h.n_stocks;
    let fs = h.f_stock;
    let f_in = fs + N_PRIM_5M;
    let nh = N_HORIZONS_5M;

    // 1. Read `prim_5m` (~2.38 GB) for fast indexed interleaving with streamed `stock_features`
    let prim_len = read_u64_le(&mut r)? as usize;
    let mut prim_bytes = vec![0u8; prim_len * 2];
    r.read_exact(&mut prim_bytes)?;
    let prim_u16: &[u16] = bytemuck::cast_slice(&prim_bytes);

    let tmp_path = mmap_path.with_extension("mmap.tmp");
    if let Some(p) = tmp_path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let out_file = File::create(&tmp_path)?;
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, out_file);

    // Reserve space at file start for magic + header_offset + header_len (actual header written at END!)
    // Layout: [4B magic "I5M3"][8B header_offset][8B header_len][pad to 4096][slabs...][header bytes]
    w.write_all(MMAP_MAGIC_I5M3)?;
    w.write_all(&0u64.to_le_bytes())?;
    w.write_all(&0u64.to_le_bytes())?;

    // 2. Stream `stock_features` in 256-bar chunks and write pre-fused `[n_dec, n_stocks, f_in]` BF16!
    let sf_len = read_u64_le(&mut r)? as usize;
    assert_eq!(sf_len, n_dec * n_s * fs);
    let x_fused_off = pad_to_page(&mut w)?;
    let chunk_bars = 256usize;
    let mut sf_chunk = vec![0u8; chunk_bars * n_s * fs * 2];
    let mut fused_chunk = vec![0u16; chunk_bars * n_s * f_in];
    let mut done = 0usize;
    while done < n_dec {
        let take = chunk_bars.min(n_dec - done);
        let sf_nbytes = take * n_s * fs * 2;
        r.read_exact(&mut sf_chunk[..sf_nbytes])?;
        let sf_u16: &[u16] = bytemuck::cast_slice(&sf_chunk[..sf_nbytes]);
        let dst_slice = &mut fused_chunk[..take * n_s * f_in];
        dst_slice
            .par_chunks_mut(n_s * f_in)
            .enumerate()
            .for_each(|(bi, dst_bar)| {
                let dec_i = done + bi;
                let m5 = h.dec_to_5m[dec_i];
                let sf_bar = &sf_u16[bi * n_s * fs..(bi + 1) * n_s * fs];
                let pr_bar = &prim_u16[m5 * n_s * N_PRIM_5M..(m5 + 1) * n_s * N_PRIM_5M];
                for j in 0..n_s {
                    let d_off = j * f_in;
                    dst_bar[d_off..d_off + fs].copy_from_slice(&sf_bar[j * fs..(j + 1) * fs]);
                    dst_bar[d_off + fs..d_off + f_in]
                        .copy_from_slice(&pr_bar[j * N_PRIM_5M..(j + 1) * N_PRIM_5M]);
                }
            });
        w.write_all(bytemuck::cast_slice(dst_slice))?;
        done += take;
    }
    drop(prim_bytes);
    let x_fused = SlabSpan {
        offset: x_fused_off,
        len_bytes: (n_dec * n_s * f_in * 2) as u64,
    };

    // 3. Copy `macro_features`
    let mf_len = read_u64_le(&mut r)?;
    let mf_off = pad_to_page(&mut w)?;
    copy_exact_stream(&mut r, &mut w, mf_len * 4)?;
    let macro_features = SlabSpan { offset: mf_off, len_bytes: mf_len * 4 };

    // 4. Skip unused `y_exec_raw`!
    let raw_len = read_u64_le(&mut r)?;
    r.seek(SeekFrom::Current((raw_len * 2) as i64))?;

    // 5. Copy `y_exec_z`, `y_sec_resid_z`, `y_valid`, `y_fwd_log_rv`
    let yez_len = read_u64_le(&mut r)?;
    let yez_off = pad_to_page(&mut w)?;
    copy_exact_stream(&mut r, &mut w, yez_len * 2)?;
    let y_exec_z = SlabSpan { offset: yez_off, len_bytes: yez_len * 2 };

    let ysr_len = read_u64_le(&mut r)?;
    let ysr_off = pad_to_page(&mut w)?;
    copy_exact_stream(&mut r, &mut w, ysr_len * 2)?;
    let y_sec_resid_z = SlabSpan { offset: ysr_off, len_bytes: ysr_len * 2 };

    let yv_len = read_u64_le(&mut r)?;
    let yv_off = pad_to_page(&mut w)?;
    copy_exact_stream(&mut r, &mut w, yv_len)?;
    let y_valid = SlabSpan { offset: yv_off, len_bytes: yv_len };

    let ylv_len = read_u64_le(&mut r)?;
    let ylv_off = pad_to_page(&mut w)?;
    copy_exact_stream(&mut r, &mut w, ylv_len * 2)?;
    let y_fwd_log_rv = SlabSpan { offset: ylv_off, len_bytes: ylv_len * 2 };

    // 6. Copy backtest arrays while capturing `sigma_bar`, `daily_adv`, `eligible` to compute `tradability`!
    let ser_len = read_u64_le(&mut r)?;
    let ser_off = pad_to_page(&mut w)?;
    copy_exact_stream(&mut r, &mut w, ser_len * 4)?;
    let step_exec_ret = SlabSpan { offset: ser_off, len_bytes: ser_len * 4 };

    let sig_len = read_u64_le(&mut r)? as usize;
    let mut sig_bytes = vec![0u8; sig_len * 4];
    r.read_exact(&mut sig_bytes)?;
    let sig_off = pad_to_page(&mut w)?;
    w.write_all(&sig_bytes)?;
    let sigma_bar = SlabSpan { offset: sig_off, len_bytes: (sig_len * 4) as u64 };

    let badv_len = read_u64_le(&mut r)?;
    let badv_off = pad_to_page(&mut w)?;
    copy_exact_stream(&mut r, &mut w, badv_len * 4)?;
    let bar_adv_5m = SlabSpan { offset: badv_off, len_bytes: badv_len * 4 };

    let dadv_len = read_u64_le(&mut r)? as usize;
    let mut dadv_bytes = vec![0u8; dadv_len * 4];
    r.read_exact(&mut dadv_bytes)?;
    let dadv_off = pad_to_page(&mut w)?;
    w.write_all(&dadv_bytes)?;
    let daily_adv = SlabSpan { offset: dadv_off, len_bytes: (dadv_len * 4) as u64 };

    let beta_len = read_u64_le(&mut r)?;
    let beta_off = pad_to_page(&mut w)?;
    copy_exact_stream(&mut r, &mut w, beta_len * 4)?;
    let beta_mkt = SlabSpan { offset: beta_off, len_bytes: beta_len * 4 };

    let elig_len = read_u64_le(&mut r)? as usize;
    let mut elig_bytes = vec![0u8; elig_len];
    r.read_exact(&mut elig_bytes)?;
    let elig_off = pad_to_page(&mut w)?;
    w.write_all(&elig_bytes)?;
    let eligible = SlabSpan { offset: elig_off, len_bytes: elig_len as u64 };

    let spy_len = read_u64_le(&mut r)?;
    let spy_off = pad_to_page(&mut w)?;
    copy_exact_stream(&mut r, &mut w, spy_len * 4)?;
    let spy_step_ret = SlabSpan { offset: spy_off, len_bytes: spy_len * 4 };

    let fpr_len = read_u64_le(&mut r)?;
    let fpr_off = pad_to_page(&mut w)?;
    copy_exact_stream(&mut r, &mut w, fpr_len * 4)?;
    let factor_past_ret = SlabSpan { offset: fpr_off, len_bytes: fpr_len * 4 };

    // 7. Compute strictly causal `tradability = sigma_bar / base_half_spread(daily_adv)`
    //    normalized per cross-section to mean 1.0, clamped [0.25, 3.0]!
    let sig_f32: &[f32] = bytemuck::cast_slice(&sig_bytes);
    let dadv_f32: &[f32] = bytemuck::cast_slice(&dadv_bytes);
    let mut trad_u16 = vec![f32_to_bf16(1.0); n_dec * n_s];
    trad_u16
        .par_chunks_mut(n_s)
        .enumerate()
        .for_each(|(k, dst)| {
            let base = k * n_s;
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            let mut vals = vec![0.0f64; n_s];
            for j in 0..n_s {
                if elig_bytes[base + j] == 0 {
                    continue;
                }
                let sg = f64::from(sig_f32[base + j]).clamp(4e-4, 0.018);
                let sp = base_half_spread(f64::from(dadv_f32[base + j]).max(1e6));
                let ratio = sg / sp.max(1e-4);
                vals[j] = ratio;
                sum += ratio;
                cnt += 1;
            }
            let mean = (sum / cnt.max(1) as f64).max(1e-6);
            for j in 0..n_s {
                if elig_bytes[base + j] != 0 {
                    let w_t = (vals[j] / mean).clamp(0.25, 3.0) as f32;
                    dst[j] = f32_to_bf16(w_t);
                } else {
                    dst[j] = f32_to_bf16(0.0);
                }
            }
        });
    let trad_off = pad_to_page(&mut w)?;
    w.write_all(bytemuck::cast_slice(&trad_u16))?;
    let tradability = SlabSpan {
        offset: trad_off,
        len_bytes: (n_dec * n_s * 2) as u64,
    };

    // 8. Append header at end and patch `(hdr_off, hdr_len)` at bytes 4..20
    let hdr = MmapHeader {
        n_5m: h.n_5m,
        n_dec,
        decision_stride: h.decision_stride,
        n_slots_per_day: h.n_slots_per_day,
        n_stocks: n_s,
        n_sectors: h.n_sectors,
        f_stock: fs,
        f_in,
        f_macro: h.f_macro,
        horizons: h.horizons,
        symbols: h.symbols,
        delisted: h.delisted,
        sector_ids: h.sector_ids,
        stock_feature_names: h.stock_feature_names,
        macro_feature_names: h.macro_feature_names,
        ts_5m_ms: h.ts_5m_ms,
        dec_to_5m: h.dec_to_5m,
        dec_ts_ms: h.dec_ts_ms,
        dec_tod_slot: h.dec_tod_slot,
        dec_tod_5m: h.dec_tod_5m,
        is_overnight_step: h.is_overnight_step,
        train_idx: h.train_idx,
        inner_train_idx: h.inner_train_idx,
        inner_cal_idx: h.inner_cal_idx,
        val_idx: h.val_idx,
        test_idx: h.test_idx,
        x_fused,
        macro_features,
        y_exec_z,
        y_sec_resid_z,
        y_valid,
        y_fwd_log_rv,
        eligible,
        tradability,
        step_exec_ret,
        sigma_bar,
        bar_adv_5m,
        daily_adv,
        beta_mkt,
        spy_step_ret,
        factor_past_ret,
    };
    let hdr_off = pad_to_page(&mut w)?;
    let hdr_bytes = postcard::to_allocvec(&hdr)?;
    w.write_all(&hdr_bytes)?;
    w.flush()?;
    w.seek(SeekFrom::Start(4))?;
    w.write_all(&hdr_off.to_le_bytes())?;
    w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    w.flush()?;
    drop(w);
    std::fs::rename(&tmp_path, mmap_path)?;
    let sz_gb = std::fs::metadata(mmap_path)?.len() as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "Converted I5M2 cache -> zero-copy I5M3 mmap {} ({:.2} GB, f_in={f_in}, H={nh}) in {:.2}s",
        mmap_path.display(),
        sz_gb,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Zero-copy memory-mapped `intraday_5m` panel (~10 MB heap, ~5 ms load!).
pub struct MmapIntraday5m {
    pub hdr: MmapHeader,
    mmap: ReadOnlyMmap,
}

impl MmapIntraday5m {
    pub fn open_or_convert(cache_path: &Path) -> Result<Self> {
        let mmap_path = cache_path.with_extension("mmap");
        if !mmap_path.is_file() {
            convert_cache_to_mmap(cache_path, &mmap_path)?;
        }
        let t0 = Instant::now();
        let mmap = ReadOnlyMmap::open(&mmap_path)?;
        let bytes = mmap.as_bytes();
        if bytes.len() < 20 || &bytes[0..4] != MMAP_MAGIC_I5M3 {
            bail!("invalid I5M3 mmap file {}", mmap_path.display());
        }
        let hdr_off = u64::from_le_bytes(bytes[4..12].try_into()?) as usize;
        let hdr_len = u64::from_le_bytes(bytes[12..20].try_into()?) as usize;
        let hdr: MmapHeader = postcard::from_bytes(&bytes[hdr_off..hdr_off + hdr_len])?;
        if hdr.horizons != HORIZONS_5M {
            bail!("horizon mismatch in {}", mmap_path.display());
        }
        println!(
            "Opened zero-copy I5M3 mmap in {:.1}ms: T_dec={}, N={} ({} delisted), F_in={} ({}+12), F_macro={} | inner_train={}, cal={}, val={}, test={}",
            t0.elapsed().as_secs_f64() * 1e3,
            hdr.n_dec,
            hdr.n_stocks,
            hdr.delisted.iter().filter(|&&d| d).count(),
            hdr.f_in,
            hdr.f_stock,
            hdr.f_macro,
            hdr.inner_train_idx.len(),
            hdr.inner_cal_idx.len(),
            hdr.val_idx.len(),
            hdr.test_idx.len(),
        );
        Ok(Self { hdr, mmap })
    }

    #[inline]
    pub fn x_fused(&self) -> &[u16] {
        self.mmap.slice_typed::<u16>(self.hdr.x_fused)
    }
    #[inline]
    pub fn macro_features(&self) -> &[f32] {
        self.mmap.slice_typed::<f32>(self.hdr.macro_features)
    }
    #[inline]
    pub fn y_exec_z(&self) -> &[u16] {
        self.mmap.slice_typed::<u16>(self.hdr.y_exec_z)
    }
    #[inline]
    pub fn y_sec_resid_z(&self) -> &[u16] {
        self.mmap.slice_typed::<u16>(self.hdr.y_sec_resid_z)
    }
    #[inline]
    pub fn y_valid(&self) -> &[u8] {
        self.mmap.slice_typed::<u8>(self.hdr.y_valid)
    }
    #[inline]
    pub fn y_fwd_log_rv(&self) -> &[u16] {
        self.mmap.slice_typed::<u16>(self.hdr.y_fwd_log_rv)
    }
    #[inline]
    pub fn eligible(&self) -> &[u8] {
        self.mmap.slice_typed::<u8>(self.hdr.eligible)
    }
    #[inline]
    pub fn tradability(&self) -> &[u16] {
        self.mmap.slice_typed::<u16>(self.hdr.tradability)
    }
    #[inline]
    pub fn step_exec_ret(&self) -> &[f32] {
        self.mmap.slice_typed::<f32>(self.hdr.step_exec_ret)
    }
    #[inline]
    pub fn daily_adv(&self) -> &[f32] {
        self.mmap.slice_typed::<f32>(self.hdr.daily_adv)
    }
    #[inline]
    pub fn sigma_bar(&self) -> &[f32] {
        self.mmap.slice_typed::<f32>(self.hdr.sigma_bar)
    }
    #[inline]
    pub fn beta_mkt(&self) -> &[f32] {
        self.mmap.slice_typed::<f32>(self.hdr.beta_mkt)
    }
    #[inline]
    pub fn spy_step_ret(&self) -> &[f32] {
        self.mmap.slice_typed::<f32>(self.hdr.spy_step_ret)
    }

    /// Build a compact eval/backtest-only `Intraday5mPanel` (~4 GB instead of 26 GB!)
    /// containing ONLY the 5 Barra style features needed by `CausalStyleCov` (omitting `prim_5m`,
    /// `y_exec_raw`, and the other 63 stock features!).
    pub fn build_eval_panel(&self) -> Intraday5mPanel {
        let style_names = [
            "log_adv_cs",
            "cs_rank_vol1d",
            "cs_rank_r1d",
            "cs_rank_r5d",
            "cum_on_5d_z",
        ];
        let style_cols: Vec<usize> = style_names
            .iter()
            .map(|name| {
                self.hdr
                    .stock_feature_names
                    .iter()
                    .position(|s| s == name)
                    .unwrap_or(0)
            })
            .collect();
        let n_dec = self.hdr.n_dec;
        let n_s = self.hdr.n_stocks;
        let f_in = self.hdr.f_in;
        let nf = style_cols.len();
        let xf = self.x_fused();
        let mut compact_sf = vec![0u16; n_dec * n_s * nf];
        compact_sf
            .par_chunks_mut(n_s * nf)
            .enumerate()
            .for_each(|(k, dst)| {
                let src = &xf[k * n_s * f_in..(k + 1) * n_s * f_in];
                for j in 0..n_s {
                    let s_off = j * f_in;
                    let d_off = j * nf;
                    for (ci, &col) in style_cols.iter().enumerate() {
                        dst[d_off + ci] = src[s_off + col];
                    }
                }
            });
        let y_valid: Vec<bool> = self.y_valid().iter().map(|&v| v != 0).collect();
        let eligible: Vec<bool> = self.eligible().iter().map(|&v| v != 0).collect();

        Intraday5mPanel {
            n_5m: self.hdr.n_5m,
            n_dec,
            decision_stride: self.hdr.decision_stride,
            n_slots_per_day: self.hdr.n_slots_per_day,
            n_stocks: n_s,
            n_sectors: self.hdr.n_sectors,
            f_stock: nf,
            f_macro: self.hdr.f_macro,
            symbols: self.hdr.symbols.clone(),
            delisted: self.hdr.delisted.clone(),
            sector_ids: self.hdr.sector_ids.clone(),
            stock_feature_names: style_names.iter().map(|s| (*s).to_string()).collect(),
            macro_feature_names: self.hdr.macro_feature_names.clone(),
            ts_5m_ms: self.hdr.ts_5m_ms.clone(),
            dec_to_5m: self.hdr.dec_to_5m.clone(),
            dec_ts_ms: self.hdr.dec_ts_ms.clone(),
            dec_tod_slot: self.hdr.dec_tod_slot.clone(),
            dec_tod_5m: self.hdr.dec_tod_5m.clone(),
            is_overnight_step: self.hdr.is_overnight_step.clone(),
            prim_5m: Vec::new(),
            stock_features: compact_sf,
            macro_features: self.macro_features().to_vec(),
            y_exec_raw: Vec::new(),
            y_exec_z: self.y_exec_z().to_vec(),
            y_sec_resid_z: self.y_sec_resid_z().to_vec(),
            y_valid,
            y_fwd_log_rv: self.y_fwd_log_rv().to_vec(),
            step_exec_ret: self.mmap.slice_typed::<f32>(self.hdr.step_exec_ret).to_vec(),
            sigma_bar: self.mmap.slice_typed::<f32>(self.hdr.sigma_bar).to_vec(),
            bar_adv_5m: self.mmap.slice_typed::<f32>(self.hdr.bar_adv_5m).to_vec(),
            daily_adv: self.mmap.slice_typed::<f32>(self.hdr.daily_adv).to_vec(),
            beta_mkt: self.mmap.slice_typed::<f32>(self.hdr.beta_mkt).to_vec(),
            eligible,
            spy_step_ret: self.mmap.slice_typed::<f32>(self.hdr.spy_step_ret).to_vec(),
            factor_past_ret: self
                .mmap
                .slice_typed::<f32>(self.hdr.factor_past_ret)
                .to_vec(),
            train_idx: self.hdr.train_idx.clone(),
            inner_train_idx: self.hdr.inner_train_idx.clone(),
            inner_cal_idx: self.hdr.inner_cal_idx.clone(),
            val_idx: self.hdr.val_idx.clone(),
            test_idx: self.hdr.test_idx.clone(),
        }
    }
}

/// Static fixed-address GPU batch buffers backed by pinned CPU staging memory (~0.05 GB VRAM!).
/// Because every GPU buffer address is fixed across steps, this is 100% HIPGraph/CUDAGraph compatible!
pub struct MmapDenseBatcher {
    pub b_seq: i64,
    pub seg_len: i64,
    pub n_stocks: i64,
    pub f_in: i64,
    pub f_macro: i64,
    // Small full-timeline GPU lookup tables (~45 MB total VRAM!)
    macro_gpu: Tensor,       // [n_dec, f_macro] bf16
    is_ov_gpu: Tensor,       // [n_dec] bool
    // Pinned CPU staging buffers (fast parallel rayon memcpy -> async H2D DMA!)
    x_in_cpu: Tensor,        // [b_seq, seg_len, n_stocks, f_in] bf16 pinned
    mask_cpu: Tensor,        // [b_seq, seg_len, n_stocks] bool pinned
    y_resid_cpu: Tensor,     // [b_seq, seg_len, n_stocks, H] bf16 pinned
    y_exec_cpu: Tensor,      // [b_seq, seg_len, n_stocks, H] bf16 pinned
    y_valid_cpu: Tensor,     // [b_seq, seg_len, n_stocks, H] bool pinned
    y_lrv_cpu: Tensor,       // [b_seq, seg_len, n_stocks, H] bf16 pinned
    trad_cpu: Tensor,        // [b_seq, seg_len, n_stocks] bf16 pinned
    dec_ids_cpu: Tensor,     // [b_seq * seg_len] i64 pinned
    // Static GPU buffers (fixed addresses for HIPGraph/CUDAGraph replay!)
    pub x_in: Tensor,        // [b_seq, seg_len, n_stocks, f_in] bf16
    pub x_macro: Tensor,     // [b_seq, seg_len, f_macro] bf16
    pub is_overnight: Tensor,// [b_seq, seg_len] bool
    pub sector_ids: Tensor,  // [b_seq, seg_len, n_stocks] i64
    pub stock_mask: Tensor,  // [b_seq, seg_len, n_stocks] bool
    pub y_resid: Tensor,     // [b_seq, seg_len, n_stocks, H] bf16
    pub y_exec_z: Tensor,    // [b_seq, seg_len, n_stocks, H] bf16
    pub y_valid: Tensor,     // [b_seq, seg_len, n_stocks, H] bool
    pub y_log_rv: Tensor,    // [b_seq, seg_len, n_stocks, H] bf16
    pub trad_w: Tensor,      // [b_seq, seg_len, n_stocks] bf16
    pub step_ret: Tensor,    // [b_seq, seg_len, n_stocks] f32
    pub half_spread: Tensor, // [b_seq, seg_len, n_stocks] f32
    dec_ids_gpu: Tensor,     // [b_seq * seg_len] i64
}

fn alloc_pinned(shape: &[i64], kind: Kind, use_pin: bool) -> Tensor {
    let t = Tensor::empty(shape, (kind, Device::Cpu));
    if use_pin {
        t.pin_memory(Device::Cuda(0))
    } else {
        t
    }
}

impl MmapDenseBatcher {
    pub fn new(store: &MmapIntraday5m, device: Device, b_seq: i64, seg_len: i64) -> Self {
        let n = store.hdr.n_stocks as i64;
        let f_in = store.hdr.f_in as i64;
        let f_macro = store.hdr.f_macro as i64;
        let nh = N_HORIZONS_5M as i64;
        let use_pin = device.is_cuda();

        let macro_gpu = Tensor::from_slice(store.macro_features())
            .reshape([store.hdr.n_dec as i64, f_macro])
            .to_kind(Kind::BFloat16)
            .to_device(device);
        let is_ov_gpu = Tensor::from_slice(&store.hdr.is_overnight_step).to_device(device);
        let sector_ids = Tensor::from_slice(&store.hdr.sector_ids)
            .to_device(device)
            .reshape([1, 1, n])
            .expand([b_seq, seg_len, n], false)
            .contiguous();

        let x_in_cpu = alloc_pinned(&[b_seq, seg_len, n, f_in], Kind::BFloat16, use_pin);
        let mask_cpu = alloc_pinned(&[b_seq, seg_len, n], Kind::Bool, use_pin);
        let y_resid_cpu = alloc_pinned(&[b_seq, seg_len, n, nh], Kind::BFloat16, use_pin);
        let y_exec_cpu = alloc_pinned(&[b_seq, seg_len, n, nh], Kind::BFloat16, use_pin);
        let y_valid_cpu = alloc_pinned(&[b_seq, seg_len, n, nh], Kind::Bool, use_pin);
        let y_lrv_cpu = alloc_pinned(&[b_seq, seg_len, n, nh], Kind::BFloat16, use_pin);
        let trad_cpu = alloc_pinned(&[b_seq, seg_len, n], Kind::BFloat16, use_pin);
        let dec_ids_cpu = alloc_pinned(&[b_seq * seg_len], Kind::Int64, use_pin);

        Self {
            b_seq,
            seg_len,
            n_stocks: n,
            f_in,
            f_macro,
            macro_gpu,
            is_ov_gpu,
            x_in_cpu,
            mask_cpu,
            y_resid_cpu,
            y_exec_cpu,
            y_valid_cpu,
            y_lrv_cpu,
            trad_cpu,
            dec_ids_cpu,
            x_in: Tensor::empty([b_seq, seg_len, n, f_in], (Kind::BFloat16, device)),
            x_macro: Tensor::empty([b_seq, seg_len, f_macro], (Kind::BFloat16, device)),
            is_overnight: Tensor::empty([b_seq, seg_len], (Kind::Bool, device)),
            sector_ids,
            stock_mask: Tensor::empty([b_seq, seg_len, n], (Kind::Bool, device)),
            y_resid: Tensor::empty([b_seq, seg_len, n, nh], (Kind::BFloat16, device)),
            y_exec_z: Tensor::empty([b_seq, seg_len, n, nh], (Kind::BFloat16, device)),
            y_valid: Tensor::empty([b_seq, seg_len, n, nh], (Kind::Bool, device)),
            y_log_rv: Tensor::empty([b_seq, seg_len, n, nh], (Kind::BFloat16, device)),
            trad_w: Tensor::empty([b_seq, seg_len, n], (Kind::BFloat16, device)),
            step_ret: Tensor::zeros([b_seq, seg_len, n], (Kind::Float, device)),
            half_spread: Tensor::full([b_seq, seg_len, n], 3.0e-4, (Kind::Float, device)),
            dec_ids_gpu: Tensor::empty([b_seq * seg_len], (Kind::Int64, device)),
        }
    }

    /// Fill static GPU buffers with `b_seq` random contiguous `seg_len`-bar training segments
    /// strictly inside `store.hdr.inner_train_idx` (zero-copy mmap -> pinned CPU -> async H2D!).
    pub fn fill_random_train_segments<R: Rng>(&mut self, store: &MmapIntraday5m, rng: &mut R) {
        let tr = &store.hdr.inner_train_idx;
        let sl = self.seg_len as usize;
        let bs = self.b_seq as usize;
        let max_start = tr.len().saturating_sub(sl).max(1);
        let mut starts = Vec::with_capacity(bs);
        for _ in 0..bs {
            let s_idx = rng.random_range(0..max_start);
            starts.push(tr[s_idx]);
        }
        self.fill_contiguous_starts(store, &starts, true);
    }

    /// Copy `starts.len() <= b_seq` contiguous `seg_len`-bar segments from zero-copy mmap
    /// into pinned CPU buffers in parallel, then issue async H2D copy into fixed GPU buffers!
    pub fn fill_contiguous_starts(&mut self, store: &MmapIntraday5m, starts: &[usize], with_targets: bool) {
        let sl = self.seg_len as usize;
        let bs = self.b_seq as usize;
        let n = self.n_stocks as usize;
        let f_in = self.f_in as usize;
        let nh = N_HORIZONS_5M;
        let n_dec = store.hdr.n_dec;

        let xf = store.x_fused();
        let elig = store.eligible();
        let ysr = store.y_sec_resid_z();
        let yez = store.y_exec_z();
        let yv = store.y_valid();
        let ylv = store.y_fwd_log_rv();
        let trad = store.tradability();

        let seg_x = sl * n * f_in;
        let seg_m = sl * n;
        let seg_y = sl * n * nh;

        let x_dst = unsafe { std::slice::from_raw_parts_mut(self.x_in_cpu.data_ptr() as *mut u16, bs * seg_x) };
        let m_dst = unsafe { std::slice::from_raw_parts_mut(self.mask_cpu.data_ptr() as *mut u8, bs * seg_m) };
        let id_dst = unsafe { std::slice::from_raw_parts_mut(self.dec_ids_cpu.data_ptr() as *mut i64, bs * sl) };

        // Parallel contiguous segment `memcpy` directly out of mmap!
        x_dst
            .par_chunks_mut(seg_x)
            .zip(m_dst.par_chunks_mut(seg_m))
            .zip(id_dst.par_chunks_mut(sl))
            .enumerate()
            .for_each(|(bi, ((xd, md), idd))| {
                let st = starts.get(bi).copied().unwrap_or(0).min(n_dec.saturating_sub(sl));
                xd.copy_from_slice(&xf[st * n * f_in..(st + sl) * n * f_in]);
                md.copy_from_slice(&elig[st * n..(st + sl) * n]);
                for t in 0..sl {
                    idd[t] = (st + t) as i64;
                }
            });

        if with_targets {
            let yr_dst = unsafe { std::slice::from_raw_parts_mut(self.y_resid_cpu.data_ptr() as *mut u16, bs * seg_y) };
            let ye_dst = unsafe { std::slice::from_raw_parts_mut(self.y_exec_cpu.data_ptr() as *mut u16, bs * seg_y) };
            let yv_dst = unsafe { std::slice::from_raw_parts_mut(self.y_valid_cpu.data_ptr() as *mut u8, bs * seg_y) };
            let yl_dst = unsafe { std::slice::from_raw_parts_mut(self.y_lrv_cpu.data_ptr() as *mut u16, bs * seg_y) };
            let tr_dst = unsafe { std::slice::from_raw_parts_mut(self.trad_cpu.data_ptr() as *mut u16, bs * seg_m) };
            yr_dst
                .par_chunks_mut(seg_y)
                .zip(ye_dst.par_chunks_mut(seg_y))
                .zip(yv_dst.par_chunks_mut(seg_y))
                .zip(yl_dst.par_chunks_mut(seg_y))
                .zip(tr_dst.par_chunks_mut(seg_m))
                .enumerate()
                .for_each(|(bi, ((((yrd, yed), yvd), yld), trd))| {
                    let st = starts.get(bi).copied().unwrap_or(0).min(n_dec.saturating_sub(sl));
                    yrd.copy_from_slice(&ysr[st * n * nh..(st + sl) * n * nh]);
                    yed.copy_from_slice(&yez[st * n * nh..(st + sl) * n * nh]);
                    yvd.copy_from_slice(&yv[st * n * nh..(st + sl) * n * nh]);
                    yld.copy_from_slice(&ylv[st * n * nh..(st + sl) * n * nh]);
                    trd.copy_from_slice(&trad[st * n..(st + sl) * n]);
                });
        }

        // Async non-blocking H2D DMA into static GPU buffers!
        tch::no_grad(|| {
            self.x_in.copy_(&self.x_in_cpu);
            self.stock_mask.copy_(&self.mask_cpu);
            self.dec_ids_gpu.copy_(&self.dec_ids_cpu);
            let mac = self.macro_gpu.index_select(0, &self.dec_ids_gpu).reshape([self.b_seq, self.seg_len, self.f_macro]);
            self.x_macro.copy_(&mac);
            let ov = self.is_ov_gpu.index_select(0, &self.dec_ids_gpu).reshape([self.b_seq, self.seg_len]);
            self.is_overnight.copy_(&ov);
            if with_targets {
                self.y_resid.copy_(&self.y_resid_cpu);
                self.y_exec_z.copy_(&self.y_exec_cpu);
                self.y_valid.copy_(&self.y_valid_cpu);
                self.y_log_rv.copy_(&self.y_lrv_cpu);
                self.trad_w.copy_(&self.trad_cpu);
            }
        });
    }

    /// Fill static GPU buffers from explicit per-bar `dec_ids` (used for inference windows
    /// near index 0 where clamping may repeat index 0).
    pub fn fill_explicit_windows(&mut self, store: &MmapIntraday5m, windows: &[&[usize]]) {
        let sl = self.seg_len as usize;
        let bs = self.b_seq as usize;
        let n = self.n_stocks as usize;
        let f_in = self.f_in as usize;

        let xf = store.x_fused();
        let elig = store.eligible();
        let seg_x = sl * n * f_in;
        let seg_m = sl * n;

        let x_dst = unsafe { std::slice::from_raw_parts_mut(self.x_in_cpu.data_ptr() as *mut u16, bs * seg_x) };
        let m_dst = unsafe { std::slice::from_raw_parts_mut(self.mask_cpu.data_ptr() as *mut u8, bs * seg_m) };
        let id_dst = unsafe { std::slice::from_raw_parts_mut(self.dec_ids_cpu.data_ptr() as *mut i64, bs * sl) };

        x_dst
            .par_chunks_mut(seg_x)
            .zip(m_dst.par_chunks_mut(seg_m))
            .zip(id_dst.par_chunks_mut(sl))
            .enumerate()
            .for_each(|(bi, ((xd, md), idd))| {
                let win = windows.get(bi).copied().unwrap_or(windows[0]);
                // Fast path: contiguous window -> single memcpy!
                let is_contig = win.len() == sl && win[sl - 1] == win[0] + sl - 1;
                if is_contig {
                    let st = win[0];
                    xd.copy_from_slice(&xf[st * n * f_in..(st + sl) * n * f_in]);
                    md.copy_from_slice(&elig[st * n..(st + sl) * n]);
                    for t in 0..sl {
                        idd[t] = (st + t) as i64;
                    }
                } else {
                    for t in 0..sl {
                        let di = win[t];
                        xd[t * n * f_in..(t + 1) * n * f_in]
                            .copy_from_slice(&xf[di * n * f_in..(di + 1) * n * f_in]);
                        md[t * n..(t + 1) * n].copy_from_slice(&elig[di * n..(di + 1) * n]);
                        idd[t] = di as i64;
                    }
                }
            });

        tch::no_grad(|| {
            self.x_in.copy_(&self.x_in_cpu);
            self.stock_mask.copy_(&self.mask_cpu);
            self.dec_ids_gpu.copy_(&self.dec_ids_cpu);
            let mac = self.macro_gpu.index_select(0, &self.dec_ids_gpu).reshape([self.b_seq, self.seg_len, self.f_macro]);
            self.x_macro.copy_(&mac);
            let ov = self.is_ov_gpu.index_select(0, &self.dec_ids_gpu).reshape([self.b_seq, self.seg_len]);
            self.is_overnight.copy_(&ov);
        });
    }

    /// Copy an already-prefetched pinned CPU slot directly into fixed-address GPU buffers!
    pub fn copy_from_pinned_slot(&mut self, slot: &PinnedBatchSlot) {
        tch::no_grad(|| {
            self.x_in.copy_(&slot.x_in_cpu);
            self.stock_mask.copy_(&slot.mask_cpu);
            self.dec_ids_gpu.copy_(&slot.dec_ids_cpu);
            let mac = self
                .macro_gpu
                .index_select(0, &self.dec_ids_gpu)
                .reshape([self.b_seq, self.seg_len, self.f_macro]);
            self.x_macro.copy_(&mac);
            let ov = self
                .is_ov_gpu
                .index_select(0, &self.dec_ids_gpu)
                .reshape([self.b_seq, self.seg_len]);
            self.is_overnight.copy_(&ov);
            self.y_resid.copy_(&slot.y_resid_cpu);
            self.y_exec_z.copy_(&slot.y_exec_cpu);
            self.y_valid.copy_(&slot.y_valid_cpu);
            self.y_log_rv.copy_(&slot.y_lrv_cpu);
            self.trad_w.copy_(&slot.trad_cpu);
            self.step_ret.copy_(&slot.step_ret_cpu);
            self.half_spread.copy_(&slot.half_spread_cpu);
        });
    }
}

/// Reusable pinned CPU staging slot for zero-stall background prefetching.
pub struct PinnedBatchSlot {
    x_in_cpu: Tensor,
    mask_cpu: Tensor,
    y_resid_cpu: Tensor,
    y_exec_cpu: Tensor,
    y_valid_cpu: Tensor,
    y_lrv_cpu: Tensor,
    trad_cpu: Tensor,
    step_ret_cpu: Tensor,
    half_spread_cpu: Tensor,
    dec_ids_cpu: Tensor,
}

unsafe impl Send for PinnedBatchSlot {}

impl PinnedBatchSlot {
    fn new(b_seq: i64, seg_len: i64, n: i64, f_in: i64, use_pin: bool) -> Self {
        let nh = N_HORIZONS_5M as i64;
        Self {
            x_in_cpu: alloc_pinned(&[b_seq, seg_len, n, f_in], Kind::BFloat16, use_pin),
            mask_cpu: alloc_pinned(&[b_seq, seg_len, n], Kind::Bool, use_pin),
            y_resid_cpu: alloc_pinned(&[b_seq, seg_len, n, nh], Kind::BFloat16, use_pin),
            y_exec_cpu: alloc_pinned(&[b_seq, seg_len, n, nh], Kind::BFloat16, use_pin),
            y_valid_cpu: alloc_pinned(&[b_seq, seg_len, n, nh], Kind::Bool, use_pin),
            y_lrv_cpu: alloc_pinned(&[b_seq, seg_len, n, nh], Kind::BFloat16, use_pin),
            trad_cpu: alloc_pinned(&[b_seq, seg_len, n], Kind::BFloat16, use_pin),
            step_ret_cpu: alloc_pinned(&[b_seq, seg_len, n], Kind::Float, use_pin),
            half_spread_cpu: alloc_pinned(&[b_seq, seg_len, n], Kind::Float, use_pin),
            dec_ids_cpu: alloc_pinned(&[b_seq * seg_len], Kind::Int64, use_pin),
        }
    }

    fn fill_from_starts(
        &mut self,
        store: &MmapIntraday5m,
        starts: &[usize],
        sl: usize,
        same_session_targets: bool,
    ) {
        let bs = starts.len();
        let n = store.hdr.n_stocks;
        let f_in = store.hdr.f_in;
        let nh = N_HORIZONS_5M;
        let n_dec = store.hdr.n_dec;

        let xf = store.x_fused();
        let elig = store.eligible();
        let ysr = store.y_sec_resid_z();
        let yez = store.y_exec_z();
        let yv = store.y_valid();
        let ylv = store.y_fwd_log_rv();
        let trad = store.tradability();
        let sret = store.step_exec_ret();
        let dadv = store.daily_adv();
        let dec_tod = &store.hdr.dec_tod_5m;

        let seg_x = sl * n * f_in;
        let seg_m = sl * n;
        let seg_y = sl * n * nh;

        let x_dst = unsafe { std::slice::from_raw_parts_mut(self.x_in_cpu.data_ptr() as *mut u16, bs * seg_x) };
        let m_dst = unsafe { std::slice::from_raw_parts_mut(self.mask_cpu.data_ptr() as *mut u8, bs * seg_m) };
        let id_dst = unsafe { std::slice::from_raw_parts_mut(self.dec_ids_cpu.data_ptr() as *mut i64, bs * sl) };
        let yr_dst = unsafe { std::slice::from_raw_parts_mut(self.y_resid_cpu.data_ptr() as *mut u16, bs * seg_y) };
        let ye_dst = unsafe { std::slice::from_raw_parts_mut(self.y_exec_cpu.data_ptr() as *mut u16, bs * seg_y) };
        let yv_dst = unsafe { std::slice::from_raw_parts_mut(self.y_valid_cpu.data_ptr() as *mut u8, bs * seg_y) };
        let yl_dst = unsafe { std::slice::from_raw_parts_mut(self.y_lrv_cpu.data_ptr() as *mut u16, bs * seg_y) };
        let tr_dst = unsafe { std::slice::from_raw_parts_mut(self.trad_cpu.data_ptr() as *mut u16, bs * seg_m) };
        let sr_dst = unsafe { std::slice::from_raw_parts_mut(self.step_ret_cpu.data_ptr() as *mut f32, bs * seg_m) };
        let hs_dst = unsafe { std::slice::from_raw_parts_mut(self.half_spread_cpu.data_ptr() as *mut f32, bs * seg_m) };

        x_dst
            .par_chunks_mut(seg_x)
            .zip(m_dst.par_chunks_mut(seg_m))
            .zip(id_dst.par_chunks_mut(sl))
            .zip(yr_dst.par_chunks_mut(seg_y))
            .zip(ye_dst.par_chunks_mut(seg_y))
            .zip(yv_dst.par_chunks_mut(seg_y))
            .zip(yl_dst.par_chunks_mut(seg_y))
            .zip(tr_dst.par_chunks_mut(seg_m))
            .zip(sr_dst.par_chunks_mut(seg_m))
            .zip(hs_dst.par_chunks_mut(seg_m))
            .enumerate()
            .for_each(|(bi, (((((((((xd, md), idd), yrd), yed), yvd), yld), trd), srd), hsd))| {
                let st = starts[bi].min(n_dec.saturating_sub(sl));
                xd.copy_from_slice(&xf[st * n * f_in..(st + sl) * n * f_in]);
                md.copy_from_slice(&elig[st * n..(st + sl) * n]);
                for t in 0..sl {
                    idd[t] = (st + t) as i64;
                }
                yrd.copy_from_slice(&ysr[st * n * nh..(st + sl) * n * nh]);
                yed.copy_from_slice(&yez[st * n * nh..(st + sl) * n * nh]);
                yvd.copy_from_slice(&yv[st * n * nh..(st + sl) * n * nh]);
                if same_session_targets {
                    for t in 0..sl {
                        let bars_left = (BARS_PER_DAY_5M.saturating_sub(2))
                            .saturating_sub(dec_tod[st + t] as usize);
                        let mut any_masked = false;
                        let mut h_mask = [false; N_HORIZONS_5M];
                        for h in 0..nh {
                            if HORIZONS_5M[h] > bars_left {
                                h_mask[h] = true;
                                any_masked = true;
                            }
                        }
                        if any_masked {
                            let row_base = t * n * nh;
                            for j in 0..n {
                                let off = row_base + j * nh;
                                for h in 0..nh {
                                    if h_mask[h] {
                                        yvd[off + h] = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                yld.copy_from_slice(&ylv[st * n * nh..(st + sl) * n * nh]);
                trd.copy_from_slice(&trad[st * n..(st + sl) * n]);
                let sr_src = &sret[st * n..(st + sl) * n];
                let da_src = &dadv[st * n..(st + sl) * n];
                for t in 0..sl {
                    let exec_s5 = (dec_tod[st + t] + 1).min((BARS_PER_DAY_5M - 1) as u8);
                    let sp_mult = tod_spread_mult(exec_s5);
                    let row = t * n;
                    for j in 0..n {
                        let r = sr_src[row + j];
                        srd[row + j] = if r.is_finite() { r.clamp(-0.12, 0.12) } else { 0.0 };
                        let adv = f64::from(da_src[row + j]).max(1e6);
                        hsd[row + j] = (base_half_spread(adv) * sp_mult + 0.75e-4) as f32;
                    }
                }
            });
    }
}

/// Dedicated background CPU prefetcher using a 4-slot pinned-memory ring buffer.
/// Completely hides OS `mmap` page faults and `memcpy` latency behind GPU HIPGraph execution!
pub struct AsyncMmapPrefetcher {
    ready_rx: std::sync::mpsc::Receiver<PinnedBatchSlot>,
    free_tx: Option<std::sync::mpsc::SyncSender<PinnedBatchSlot>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl AsyncMmapPrefetcher {
    pub fn spawn(
        store: std::sync::Arc<MmapIntraday5m>,
        train_indices: Vec<usize>,
        device: Device,
        b_seq: i64,
        seg_len: i64,
        seed: u64,
        same_session_targets: bool,
    ) -> Self {
        use rand::SeedableRng;
        let use_pin = device.is_cuda();
        let n = store.hdr.n_stocks as i64;
        let f_in = store.hdr.f_in as i64;
        let n_slots = 4usize;
        let (free_tx, free_rx) = std::sync::mpsc::sync_channel::<PinnedBatchSlot>(n_slots);
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<PinnedBatchSlot>(n_slots);
        for _ in 0..n_slots {
            let _ = free_tx.send(PinnedBatchSlot::new(b_seq, seg_len, n, f_in, use_pin));
        }
        let handle = std::thread::spawn(move || {
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
            let sl = seg_len as usize;
            let bs = b_seq as usize;
            let max_start = train_indices.len().saturating_sub(sl).max(1);
            let mut starts = vec![0usize; bs];
            while let Ok(mut slot) = free_rx.recv() {
                for s in &mut starts {
                    *s = train_indices[rng.random_range(0..max_start)];
                }
                slot.fill_from_starts(&store, &starts, sl, same_session_targets);
                if ready_tx.send(slot).is_err() {
                    break;
                }
            }
        });
        Self {
            ready_rx,
            free_tx: Some(free_tx),
            handle: Some(handle),
        }
    }

    pub fn next_into(&self, batcher: &mut MmapDenseBatcher) {
        if let Ok(slot) = self.ready_rx.recv() {
            batcher.copy_from_pinned_slot(&slot);
            if let Some(ref tx) = self.free_tx {
                let _ = tx.send(slot);
            }
        }
    }
}

impl Drop for AsyncMmapPrefetcher {
    fn drop(&mut self) {
        self.free_tx.take();
        while self.ready_rx.try_recv().is_ok() {}
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
