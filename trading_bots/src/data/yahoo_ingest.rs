//! Pure-Rust concurrent equity & macro daily bar ingestion into `long_data/bars/<SYMBOL>.86400.bars`.
//!
//! Fetches S&P 1500 (S&P 500 + MidCap 400 + SmallCap 600) constituents + GICS sectors and
//! 31 macro/sector/rates/credit/commodity/volatility benchmarks via Yahoo Finance v8 chart JSON,
//! applies total-return split/dividend adjustment (`adjclose / close`) while preserving exact
//! historical dollar volume, validates OHLC invariants, and writes `shared::bars::PackedBar` files.

use anyhow::{anyhow, Context, Result};
use clap::Args;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use shared::bars::{bar_file_path, write_bar_file, BarFile, PackedBar};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

pub const DAILY_RES_SECS: u32 = 86_400;
pub const HOURLY_RES_SECS: u32 = 3_600;
const START_EPOCH_SECS: i64 = 1_104_537_600; // 2005-01-01T00:00:00Z
const USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

const MACRO_AND_SECTOR: &[(&str, &str)] = &[
    ("SPY", "macro_index"),
    ("QQQ", "macro_index"),
    ("IWM", "macro_index"),
    ("DIA", "macro_index"),
    ("^VIX", "macro_vol"),
    ("TLT", "macro_rates"),
    ("IEF", "macro_rates"),
    ("SHY", "macro_rates"),
    ("HYG", "macro_credit"),
    ("LQD", "macro_credit"),
    ("GLD", "macro_commodity"),
    ("SLV", "macro_commodity"),
    ("USO", "macro_commodity"),
    ("UUP", "macro_fx"),
    ("XLK", "sector_etf"),
    ("XLF", "sector_etf"),
    ("XLE", "sector_etf"),
    ("XLV", "sector_etf"),
    ("XLI", "sector_etf"),
    ("XLP", "sector_etf"),
    ("XLY", "sector_etf"),
    ("XLU", "sector_etf"),
    ("XLB", "sector_etf"),
    ("XLRE", "sector_etf"),
    ("XLC", "sector_etf"),
    ("SMH", "industry_etf"),
    ("XBI", "industry_etf"),
    ("KRE", "industry_etf"),
    ("XHB", "industry_etf"),
    ("XRT", "industry_etf"),
    ("XOP", "industry_etf"),
];

const WIKI_URLS: &[&str] = &[
    "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
    "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
];

#[derive(Clone, Debug, Args)]
pub struct YahooIngestArgs {
    #[arg(long, default_value_os_t = super::ingest::bars_dir())]
    pub out_dir: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("universe_daily.json"))]
    pub meta_path: PathBuf,
    #[arg(long, default_value_t = 6)]
    pub concurrency: usize,
    #[arg(long, default_value_t = 500)]
    pub min_bars: usize,
    #[arg(long, default_value_t = 1600)]
    pub max_equities: usize,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub skip_existing: bool,
    /// Bar resolution in seconds: 86400 (daily, 2005+) or 3600 (hourly 60m, 730 trading days ~3 yrs).
    #[arg(long, default_value_t = DAILY_RES_SECS)]
    pub res_secs: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DailySymbolMeta {
    pub symbol: String,
    pub yf_symbol: String,
    pub role: String,
    pub sector: String,
    pub count: usize,
    pub first_ts_ms: i64,
    pub last_ts_ms: i64,
    pub median_dollar_vol: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DailyUniverseMeta {
    pub schema: String,
    pub res_secs: u32,
    pub total_symbols: usize,
    pub equities: usize,
    pub macro_and_etfs: usize,
    pub symbols: Vec<DailySymbolMeta>,
}

pub fn sanitize_symbol(sym: &str) -> String {
    sym.replace('^', "IDX_").replace('/', "-")
}

fn strip_html_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.replace("&amp;", "&")
        .replace("&#160;", " ")
        .replace("&nbsp;", " ")
        .trim()
        .to_owned()
}

fn parse_wiki_constituents(html: &str) -> Vec<(String, String)> {
    // Locate the first wikitable carrying constituents
    let Some(t_start) = html.find("wikitable") else {
        return Vec::new();
    };
    let table_slice = &html[t_start..];
    let Some(t_end) = table_slice.find("</table>") else {
        return Vec::new();
    };
    let table = &table_slice[..t_end];

    let mut rows = table.split("<tr");
    let _ = rows.next();
    let mut sym_col: Option<usize> = None;
    let mut sec_col: Option<usize> = None;
    let mut out = Vec::new();

    for row in rows {
        let mut cells: Vec<String> = Vec::new();
        let mut rest = row;
        while let Some(pos) = rest.find("<t") {
            let after = &rest[pos + 2..];
            if !(after.starts_with('d') || after.starts_with('h')) {
                rest = after;
                continue;
            }
            let Some(gt) = after.find('>') else { break };
            let content = &after[gt + 1..];
            let end_td = content.find("</td>").unwrap_or(content.len());
            let end_th = content.find("</th>").unwrap_or(content.len());
            let end = end_td.min(end_th);
            cells.push(strip_html_tags(&content[..end]));
            rest = &content[end..];
        }
        if cells.is_empty() {
            continue;
        }
        if sym_col.is_none() {
            for (i, c) in cells.iter().enumerate() {
                let lc = c.to_lowercase();
                if sym_col.is_none() && (lc.contains("symbol") || lc.contains("ticker")) {
                    sym_col = Some(i);
                }
                if sec_col.is_none() && lc.contains("sector") {
                    sec_col = Some(i);
                }
            }
            if sym_col.is_some() {
                continue;
            }
        }
        let Some(sc) = sym_col else { continue };
        if sc >= cells.len() {
            continue;
        }
        let raw_sym = cells[sc]
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim()
            .to_uppercase()
            .replace('.', "-");
        if raw_sym.is_empty()
            || raw_sym.len() > 10
            || !raw_sym
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'-')
        {
            continue;
        }
        let sector = sec_col
            .and_then(|i| cells.get(i))
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Unknown".to_owned());
        out.push((raw_sym, sector));
    }
    out
}

async fn fetch_universe(client: &Client) -> BTreeMap<String, String> {
    let mut map: BTreeMap<String, String> = BTreeMap::new();
    for url in WIKI_URLS {
        match client.get(*url).send().await {
            Ok(resp) if resp.status().is_success() => {
                if let Ok(html) = resp.text().await {
                    let parsed = parse_wiki_constituents(&html);
                    let count = parsed.len();
                    for (sym, sec) in parsed {
                        map.entry(sym).or_insert(sec);
                    }
                    println!("Wikipedia {}: parsed {count} rows (unique={})", url.rsplit('/').next().unwrap_or(url), map.len());
                }
            }
            Ok(resp) => eprintln!("Warning: Wikipedia {} returned {}", url, resp.status()),
            Err(err) => eprintln!("Warning: Wikipedia {} failed: {err}", url),
        }
    }
    map
}

#[derive(Deserialize)]
struct ChartResp {
    chart: ChartBody,
}

#[derive(Deserialize)]
struct ChartBody {
    result: Option<Vec<ChartResult>>,
}

#[derive(Deserialize)]
struct SplitEvent {
    date: i64,
    numerator: f64,
    denominator: f64,
}

#[derive(Deserialize)]
struct ChartEvents {
    splits: Option<BTreeMap<String, SplitEvent>>,
}

#[derive(Deserialize)]
struct ChartResult {
    timestamp: Option<Vec<i64>>,
    indicators: ChartIndicators,
    events: Option<ChartEvents>,
}

#[derive(Deserialize)]
struct ChartIndicators {
    quote: Option<Vec<QuoteSeries>>,
    adjclose: Option<Vec<AdjCloseSeries>>,
}

#[derive(Deserialize)]
struct QuoteSeries {
    open: Option<Vec<Option<f64>>>,
    high: Option<Vec<Option<f64>>>,
    low: Option<Vec<Option<f64>>>,
    close: Option<Vec<Option<f64>>>,
    volume: Option<Vec<Option<f64>>>,
}

#[derive(Deserialize)]
struct AdjCloseSeries {
    adjclose: Option<Vec<Option<f64>>>,
}

#[derive(Clone)]
struct YahooAuth {
    cookie: String,
    crumb: String,
}

async fn fetch_yahoo_auth(client: &Client) -> Result<YahooAuth> {
    let r1 = client
        .get("https://fc.yahoo.com")
        .send()
        .await
        .context("GET fc.yahoo.com")?;
    let mut cookies = Vec::new();
    for val in r1.headers().get_all(reqwest::header::SET_COOKIE) {
        if let Ok(s) = val.to_str() {
            if let Some(pair) = s.split(';').next() {
                let p = pair.trim();
                if !p.is_empty() {
                    cookies.push(p.to_owned());
                }
            }
        }
    }
    let cookie = cookies.join("; ");
    let hosts = ["query1.finance.yahoo.com", "query2.finance.yahoo.com"];
    for attempt in 0..6usize {
        let host = hosts[attempt % hosts.len()];
        let r2 = client
            .get(format!("https://{host}/v1/test/getcrumb"))
            .header(reqwest::header::COOKIE, &cookie)
            .send()
            .await
            .context("GET yahoo crumb")?;
        let status = r2.status();
        let text = r2.text().await.unwrap_or_default();
        let crumb = text.trim().to_owned();
        if status.is_success() && !crumb.is_empty() && !crumb.contains(' ') && !crumb.contains('<') {
            println!(
                "Yahoo Finance session authenticated via {host} (cookie_len={}, crumb_len={})",
                cookie.len(),
                crumb.len()
            );
            return Ok(YahooAuth { cookie, crumb });
        }
        eprintln!(
            "Yahoo getcrumb attempt {} on {} returned HTTP {} ({:?}); retrying...",
            attempt + 1,
            host,
            status,
            crumb
        );
        tokio::time::sleep(Duration::from_secs(2 * (attempt as u64 + 1))).await;
    }
    Err(anyhow!("failed to obtain valid Yahoo crumb after 6 attempts"))
}

async fn fetch_symbol_bars(
    client: &Client,
    auth: &YahooAuth,
    yf_sym: &str,
    end_secs: i64,
    res_secs: u32,
) -> Result<Vec<PackedBar>> {
    let encoded = yf_sym.replace('^', "%5E");
    let hosts = ["query1.finance.yahoo.com", "query2.finance.yahoo.com"];
    let mut last_err = anyhow!("no attempts");
    let is_hourly = res_secs == HOURLY_RES_SECS;
    for attempt in 0..5usize {
        let host = hosts[attempt % hosts.len()];
        let url = if is_hourly {
            format!(
                "https://{host}/v8/finance/chart/{encoded}?range=730d&interval=60m&includePrePost=false&events=splits&crumb={}",
                auth.crumb
            )
        } else {
            format!(
                "https://{host}/v8/finance/chart/{encoded}?period1={START_EPOCH_SECS}&period2={end_secs}&interval=1d&includePrePost=false&events=div%2Csplits&crumb={}",
                auth.crumb
            )
        };
        match client
            .get(&url)
            .header(reqwest::header::COOKIE, &auth.cookie)
            .send()
            .await
        {
            Ok(resp) => {
                let status = resp.status();
                if status.as_u16() == 404 {
                    return Ok(Vec::new());
                }
                if status.as_u16() == 429 || status.is_server_error() {
                    last_err = anyhow!("HTTP {status} for {yf_sym}");
                    tokio::time::sleep(Duration::from_millis(1200 * (1u64 << attempt))).await;
                    continue;
                }
                if !status.is_success() {
                    return Err(anyhow!("HTTP {status} for {yf_sym}"));
                }
                let parsed: ChartResp = resp.json().await.context("parse yahoo chart json")?;
                let Some(mut results) = parsed.chart.result else {
                    return Ok(Vec::new());
                };
                if results.is_empty() {
                    return Ok(Vec::new());
                }
                let res = results.remove(0);
                let splits: Vec<(i64, f64)> = res
                    .events
                    .and_then(|e| e.splits)
                    .map(|m| {
                        m.into_values()
                            .filter(|s| s.numerator.is_finite() && s.denominator.is_finite() && s.numerator > 0.0 && s.denominator > 0.0)
                            .map(|s| (s.date, s.numerator / s.denominator))
                            .collect()
                    })
                    .unwrap_or_default();
                let Some(timestamps) = res.timestamp else {
                    return Ok(Vec::new());
                };
                let Some(mut quotes) = res.indicators.quote else {
                    return Ok(Vec::new());
                };
                if quotes.is_empty() {
                    return Ok(Vec::new());
                }
                let q = quotes.remove(0);
                let (Some(opens), Some(highs), Some(lows), Some(closes), Some(vols)) =
                    (q.open, q.high, q.low, q.close, q.volume)
                else {
                    return Ok(Vec::new());
                };
                let adjcloses = res
                    .indicators
                    .adjclose
                    .and_then(|mut v| (!v.is_empty()).then(|| v.remove(0)))
                    .and_then(|a| a.adjclose);

                let n = timestamps
                    .len()
                    .min(opens.len())
                    .min(highs.len())
                    .min(lows.len())
                    .min(closes.len())
                    .min(vols.len());
                let mut by_ts: BTreeMap<i64, PackedBar> = BTreeMap::new();
                for i in 0..n {
                    let (Some(o), Some(h), Some(l), Some(c)) = (opens[i], highs[i], lows[i], closes[i]) else {
                        continue;
                    };
                    if !(o.is_finite() && h.is_finite() && l.is_finite() && c.is_finite() && o > 0.0 && h > 0.0 && l > 0.0 && c > 0.0) {
                        continue;
                    }
                    let v = vols[i].unwrap_or(0.0);
                    let v = if v.is_finite() && v > 0.0 { v } else { 0.0 };
                    let (ao, ah, al, ac, av, ts_ms) = if is_hourly {
                        // Yahoo 60m prices are already split-adjusted, whereas pre-split volumes are raw.
                        // Multiply pre-split volumes by cumulative forward split ratios so dollar_vol = close * vol is continuous!
                        let mut vol_mult = 1.0f64;
                        let ts_s = timestamps[i];
                        for &(sp_date, ratio) in &splits {
                            if sp_date > ts_s {
                                vol_mult *= ratio;
                            }
                        }
                        let ah = h.max(o).max(c);
                        let al = l.min(o).min(c);
                        (o, ah, al, c, v * vol_mult, ts_s * 1000)
                    } else {
                        // Total-return split & dividend adjustment factor for daily bars
                        let factor = adjcloses
                            .as_ref()
                            .and_then(|ac| ac.get(i).copied().flatten())
                            .filter(|ac| ac.is_finite() && *ac > 0.0)
                            .map(|ac| ac / c)
                            .unwrap_or(1.0);
                        let ao = o * factor;
                        let ah = (h * factor).max(ao).max(c * factor);
                        let al = (l * factor).min(ao).min(c * factor);
                        let ac = c * factor;
                        let av = if factor > 1e-8 { v / factor } else { v };
                        let day_secs = timestamps[i].div_euclid(86_400) * 86_400;
                        (ao, ah, al, ac, av, day_secs * 1000)
                    };
                    if !(ao.is_finite() && ah.is_finite() && al.is_finite() && ac.is_finite() && ao > 0.0 && al > 0.0) {
                        continue;
                    }
                    by_ts.insert(
                        ts_ms,
                        PackedBar {
                            ts_ms,
                            open: ao as f32,
                            high: ah as f32,
                            low: al as f32,
                            close: ac as f32,
                            volume: av as f32,
                            vwap: ((ao + ah + al + ac) * 0.25) as f32,
                            trades: 0,
                        },
                    );
                }
                return Ok(by_ts.into_values().collect());
            }
            Err(err) => {
                last_err = err.into();
                tokio::time::sleep(Duration::from_millis(750 * (1u64 << attempt))).await;
            }
        }
    }
    Err(last_err)
}

pub fn run(args: YahooIngestArgs) -> Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("build tokio runtime")?;
    rt.block_on(run_async(args))
}

pub async fn run_async(args: YahooIngestArgs) -> Result<()> {
    std::fs::create_dir_all(&args.out_dir)?;
    if let Some(parent) = args.meta_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let client = Client::builder()
        .user_agent(USER_AGENT)
        .timeout(Duration::from_secs(30))
        .pool_max_idle_per_host(args.concurrency * 2)
        .build()?;

    let auth = Arc::new(fetch_yahoo_auth(&client).await?);
    let res_secs = args.res_secs;
    let daily_meta_path = PathBuf::from(shared::paths::DATA_PATH).join("universe_daily.json");
    let targets: Vec<(String, String, String)> = if res_secs == HOURLY_RES_SECS && daily_meta_path.is_file() {
        let raw = std::fs::read_to_string(&daily_meta_path)?;
        let prev: DailyUniverseMeta = serde_json::from_str(&raw)?;
        let mut t = Vec::new();
        let mut eq_count = 0usize;
        for s in prev.symbols {
            if s.role == "equity" {
                if eq_count >= args.max_equities {
                    continue;
                }
                eq_count += 1;
            }
            t.push((s.yf_symbol, s.role, s.sector));
        }
        t
    } else {
        let equity_sectors = fetch_universe(&client).await;
        let macro_map: BTreeMap<String, String> = MACRO_AND_SECTOR
            .iter()
            .map(|(s, r)| ((*s).to_owned(), (*r).to_owned()))
            .collect();

        let mut t: Vec<(String, String, String)> = Vec::new();
        for (sym, role) in MACRO_AND_SECTOR {
            t.push(((*sym).to_owned(), (*role).to_owned(), (*role).to_owned()));
        }
        let mut eq_count = 0usize;
        for (sym, sector) in &equity_sectors {
            if macro_map.contains_key(sym) {
                continue;
            }
            if eq_count >= args.max_equities {
                break;
            }
            t.push((sym.clone(), "equity".to_owned(), sector.clone()));
            eq_count += 1;
        }
        t
    };

    let eq_count = targets.iter().filter(|(_, r, _)| r == "equity").count();
    println!(
        "Ingesting res={res_secs}s PackedBar corpus: {} total targets ({} macro/ETFs + {} equities) -> {}",
        targets.len(),
        targets.len() - eq_count,
        eq_count,
        args.out_dir.display()
    );

    let end_secs = chrono::Utc::now().timestamp();
    let sem = Arc::new(Semaphore::new(args.concurrency.max(1)));
    let done = Arc::new(AtomicUsize::new(0));
    let written = Arc::new(AtomicUsize::new(0));
    let skipped = Arc::new(AtomicUsize::new(0));
    let total = targets.len();
    let started = Instant::now();

    let mut set = JoinSet::new();
    for (yf_sym, role, _sector) in targets.clone() {
        let client = client.clone();
        let auth = auth.clone();
        let sem = sem.clone();
        let done = done.clone();
        let written = written.clone();
        let skipped = skipped.clone();
        let out_dir = args.out_dir.clone();
        let min_req = if role == "equity" { args.min_bars } else { 200 };
        let skip_existing = args.skip_existing;

        set.spawn(async move {
            let file_sym = sanitize_symbol(&yf_sym);
            let path = bar_file_path(&out_dir, &file_sym, res_secs);
            if skip_existing && path.is_file() && path.metadata().map_or(false, |m| m.len() > 64) {
                skipped.fetch_add(1, Ordering::Relaxed);
                done.fetch_add(1, Ordering::Relaxed);
                return;
            }
            let _permit = sem.acquire_owned().await.expect("semaphore");
            match fetch_symbol_bars(&client, &auth, &yf_sym, end_secs, res_secs).await {
                Ok(bars) if bars.len() >= min_req => {
                    if let Err(err) = write_bar_file(&path, &file_sym, res_secs, &bars) {
                        eprintln!("Failed to write {}: {err}", path.display());
                    } else {
                        written.fetch_add(1, Ordering::Relaxed);
                    }
                }
                Ok(_) => {}
                Err(err) => {
                    eprintln!("Fetch error for {yf_sym}: {err}");
                }
            }
            tokio::time::sleep(Duration::from_millis(60)).await;
            let d = done.fetch_add(1, Ordering::Relaxed) + 1;
            if d % 100 == 0 || d == total {
                println!(
                    "  progress {d}/{total} | written={} skipped={} | {:.1}s",
                    written.load(Ordering::Relaxed),
                    skipped.load(Ordering::Relaxed),
                    started.elapsed().as_secs_f64()
                );
            }
        });
    }
    while set.join_next().await.is_some() {}

    // Build authenticated universe catalog from written files on disk
    let mut symbols_meta: Vec<DailySymbolMeta> = Vec::new();
    for (yf_sym, role, sector) in targets {
        let file_sym = sanitize_symbol(&yf_sym);
        let path = bar_file_path(&args.out_dir, &file_sym, res_secs);
        if !path.is_file() {
            continue;
        }
        let Ok(file) = BarFile::open(&path) else {
            continue;
        };
        let bars = file.bars();
        if bars.is_empty() {
            continue;
        }
        let mut dvs: Vec<f64> = bars
            .iter()
            .filter_map(|b| {
                let dv = f64::from(b.close) * f64::from(b.volume);
                (dv.is_finite() && dv > 0.0).then_some(dv)
            })
            .collect();
        dvs.sort_by(|a, b| a.total_cmp(b));
        let med_dv = if dvs.is_empty() {
            0.0
        } else {
            dvs[dvs.len() / 2]
        };
        symbols_meta.push(DailySymbolMeta {
            symbol: file_sym,
            yf_symbol: yf_sym,
            role,
            sector,
            count: bars.len(),
            first_ts_ms: bars.first().unwrap().ts(),
            last_ts_ms: bars.last().unwrap().ts(),
            median_dollar_vol: med_dv,
        });
    }

    let equities = symbols_meta.iter().filter(|m| m.role == "equity").count();
    let macro_and_etfs = symbols_meta.len() - equities;
    let meta = DailyUniverseMeta {
        schema: if res_secs == HOURLY_RES_SECS {
            "packed-bar-hourly-universe-v1".to_owned()
        } else {
            "packed-bar-daily-universe-v1".to_owned()
        },
        res_secs,
        total_symbols: symbols_meta.len(),
        equities,
        macro_and_etfs,
        symbols: symbols_meta,
    };
    std::fs::write(&args.meta_path, serde_json::to_string_pretty(&meta)?)?;
    println!(
        "Corpus (res={res_secs}s) ready in {:.1}s: {equities} equities + {macro_and_etfs} macro/ETFs -> {}",
        started.elapsed().as_secs_f64(),
        args.meta_path.display()
    );
    Ok(())
}
