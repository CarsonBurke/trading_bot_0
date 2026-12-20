//! Pure-Rust 10-year native 5-minute (`300s`) synchronized cross-sectional intraday alpha
//! and Boyd–Gârleanu–Pedersen Multi-Period Convex MPC execution engine.

pub mod backtest;
pub mod bar_exec;
pub mod costate;
pub mod costate_learn;
pub mod baselines;
pub mod dataset;
pub mod dense_axial;
pub mod eval_truth;
pub mod eval_truth_bar;
pub mod mmap_store;
pub mod model;
pub mod mpc;
pub mod ntp_mtp;
pub mod pure_e2e;
pub mod runner;
pub mod swing_e2e;
pub mod swing_hybrid;

#[cfg(test)]
mod tests {
    use super::dataset::{
        bf16_to_f32, f32_to_bf16, Intraday5mPanel, N_HORIZONS_5M, N_PRIM_5M, N_RISK_FACTORS_5M,
        N_SECTORS_5M,
    };
    use super::dense_axial::{DenseAxialConfig, DenseAxialNet};
    use super::model::{
        block_smoothness_loss, cs_icir_loss, qlike_vol_loss_5m, within_sector_icir_loss,
        Intraday5mArch, Intraday5mModelConfig, Intraday5mNet,
    };
    use super::mpc::{
        project_box_l1, prox_l1_power32, run_mpc_backtest_5m, tod_spread_mult, MpcConfig,
        ReturnCalibrator5m, N_TOD_BUCKETS,
    };
    use tch::{nn, Device, Kind, Tensor};

    #[test]
    fn bf16_roundtrip_is_accurate() {
        for &v in &[0.0f32, 1.0, -3.5, 0.00234, -0.00071, 6.0] {
            let r = bf16_to_f32(f32_to_bf16(v));
            assert!((r - v).abs() <= v.abs() * 0.005 + 1e-6, "v={v} r={r}");
        }
        assert_eq!(bf16_to_f32(f32_to_bf16(f32::NAN)), 0.0);
    }

    #[test]
    fn prox_l1_power32_satisfies_exact_kkt_optimality() {
        // Inside L1 no-trade band -> exact zero!
        assert_eq!(prox_l1_power32(0.0005, 0.001, 0.02), 0.0);
        assert_eq!(prox_l1_power32(-0.0009, 0.001, 0.02), 0.0);
        // Outside band -> exact KKT: u - v + c1*sign(u) + 1.5*c32*sqrt(|u|)*sign(u) == 0
        for &(v, c1, c32) in &[
            (0.015, 0.001, 0.02),
            (-0.022, 0.002, 0.05),
            (0.008, 0.0005, 0.0),
        ] {
            let u = prox_l1_power32(v, c1, c32);
            assert!(u * v > 0.0);
            let grad = (u - v) + c1 * u.signum() + 1.5 * c32 * u.abs().sqrt() * u.signum();
            assert!(grad.abs() < 1e-12, "KKT residual too large: {grad}");
        }
        // Box + L1 ball projection enforces exact feasibility
        let v = vec![0.05, -0.04, 0.03, -0.02, 0.01];
        let elig = vec![true; 5];
        let mut out = vec![0.0; 5];
        project_box_l1(&v, 0.025, 0.06, &elig, &mut out);
        let l1: f64 = out.iter().map(|x| x.abs()).sum();
        assert!(l1 <= 0.06 + 1e-9, "L1 exceeded cap: {l1}");
        for &x in &out {
            assert!(x.abs() <= 0.025 + 1e-12);
        }
    }

    #[test]
    fn all_three_5m_architectures_forward_and_backward_cpu() {
        let dev = Device::Cpu;
        for (arch, latent_moe) in [
            (Intraday5mArch::CrossFactorMoe, false),
            (Intraday5mArch::NeuralTrees, false),
            (Intraday5mArch::PathTcn, false),
            (Intraday5mArch::AxialPatch, false),
            (Intraday5mArch::AxialConv, false),
            (Intraday5mArch::NanoTransformer, false),
            (Intraday5mArch::NanoTransformer, true),
        ] {
            let cfg = Intraday5mModelConfig {
                f_stock: 16,
                f_macro: 12,
                n_sectors: 4,
                seq_len: 12,
                d_model: 32,
                n_cross_layers: 2,
                n_dcn_layers: 2,
                n_experts: 4,
                n_latent_factors: 4,
                n_trees: 8,
                tree_depth: 3,
                dropout: 0.1,
                arch,
                dual_overnight: true,
                latent_moe,
            };
            let vs = nn::VarStore::new(dev);
            let net = Intraday5mNet::new(&vs.root(), &cfg);
            let b = 4i64;
            let n = 24i64;
            let x_s = Tensor::randn([b, n, 16], (Kind::Float, dev));
            let x_seq = Tensor::randn([b, n, 12, N_PRIM_5M as i64], (Kind::Float, dev));
            let x_m = Tensor::randn([b, 12], (Kind::Float, dev));
            let is_ov = Tensor::from_slice(&[false, false, false, true]).to_device(dev);
            let sec = Tensor::randint(4, [b, n], (Kind::Int64, dev));
            let mask = Tensor::ones([b, n], (Kind::Bool, dev));
            let y = Tensor::randn([b, n, N_HORIZONS_5M as i64], (Kind::Float, dev));
            let yv = Tensor::ones([b, n, N_HORIZONS_5M as i64], (Kind::Bool, dev));
            let ylrv = Tensor::randn([b, n, N_HORIZONS_5M as i64], (Kind::Float, dev)) * 0.2;

            let out = net.forward(&x_s, &x_seq, &x_m, &is_ov, &sec, &mask, true);
            assert_eq!(out.mu_z.size(), vec![b, n, N_HORIZONS_5M as i64]);
            assert_eq!(out.pred_log_rv.size(), vec![b, n, N_HORIZONS_5M as i64]);

            let hw = [0.05, 0.07, 0.10, 0.13, 0.15, 0.17, 0.18, 0.15];
            let l1 = within_sector_icir_loss(&out.mu_z, &y, &sec, &yv, 4, &hw, 0.5, None);
            let (l2, _) = cs_icir_loss(&out.mu_z, &y, &yv, &hw, 0.5, None);
            let l3 = qlike_vol_loss_5m(&out.pred_log_rv, &ylrv, &yv);
            let l4 = block_smoothness_loss(&out.mu_z, &yv, 2);
            let loss = l1 + l2 + l3 + l4 * 0.1;
            let lv = loss.double_value(&[]);
            assert!(lv.is_finite(), "non-finite loss for {arch:?}: {lv}");
            loss.backward();
            let grad_sum: f64 = vs
                .variables()
                .values()
                .filter_map(|t| {
                    let g = t.grad();
                    g.defined().then(|| g.abs().sum(Kind::Float).double_value(&[]))
                })
                .sum();
            assert!(grad_sum > 0.0 && grad_sum.is_finite(), "bad grads for {arch:?}");
        }
    }

    #[test]
    fn within_sector_icir_is_sector_shift_invariant() {
        let dev = Device::Cpu;
        let b = 4i64;
        let n = 40i64;
        let h = N_HORIZONS_5M as i64;
        let p = Tensor::randn([b, n, h], (Kind::Float, dev));
        let y = Tensor::randn([b, n, h], (Kind::Float, dev));
        let sec = Tensor::randint(4, [b, n], (Kind::Int64, dev));
        let mask = Tensor::ones([b, n, h], (Kind::Bool, dev));
        let hw = [0.05, 0.07, 0.10, 0.13, 0.15, 0.17, 0.18, 0.15];

        let l0 = within_sector_icir_loss(&p, &y, &sec, &mask, 4, &hw, 0.5, None).double_value(&[]);
        let shifts = sec
            .one_hot(4)
            .to_kind(Kind::Float)
            .matmul(&Tensor::from_slice(&[10.0f32, -25.0, 50.0, -7.0]).reshape([4, 1]));
        let p_shifted = &p + shifts;
        let l1 = within_sector_icir_loss(&p_shifted, &y, &sec, &mask, 4, &hw, 0.5, None).double_value(&[]);
        assert!((l0 - l1).abs() < 1e-4, "sector shift changed loss: {l0} vs {l1}");
    }

    #[test]
    fn dense_axial_is_strictly_causal_and_differentiable_cpu() {
        let dev = Device::Cpu;
        for (latent_moe, use_cross_stock, cross_stock_attn, hybrid_cross_stock) in [
            (false, true, false, false),
            (false, true, true, false),
            (false, true, false, true),
            (true, true, false, false),
            (false, false, false, false),
        ] {
            let cfg = DenseAxialConfig {
                f_in: 16,
                f_macro: 10,
                n_sectors: 4,
                seg_len: 8,
                warmup_bars: 2,
                d_model: 32,
                n_heads: 2,
                n_layers: 2,
                n_latent_factors: 4,
                dropout: 0.0,
                dual_overnight: true,
                latent_moe,
                n_experts: 4,
                use_cross_stock,
                cross_stock_attn,
                hybrid_cross_stock,
            };
            let vs = nn::VarStore::new(dev);
            let net = DenseAxialNet::new(&vs.root(), &cfg);
            let (b, l, n) = (2i64, 8i64, 16i64);
            let x_in = Tensor::randn([b, l, n, 16], (Kind::Float, dev));
            let x_m = Tensor::randn([b, l, 10], (Kind::Float, dev));
            let is_ov = Tensor::zeros([b, l], (Kind::Bool, dev));
            let sec = Tensor::randint(4, [b, l, n], (Kind::Int64, dev));
            let mask = Tensor::ones([b, l, n], (Kind::Bool, dev));

            let out1 = net.forward(&x_in, &x_m, &is_ov, &sec, &mask, false);
            assert_eq!(out1.mu_z.size(), vec![b, l, n, N_HORIZONS_5M as i64]);

            // Perturb ONLY future bars t >= 5 and verify bars t = 0..5 are BIT-EXACTLY unchanged!
            let x_pert = Tensor::cat(
                &[
                    x_in.narrow(1, 0, 5),
                    x_in.narrow(1, 5, 3) + Tensor::randn([b, 3, n, 16], (Kind::Float, dev)) * 10.0,
                ],
                1,
            );
            let out2 = net.forward(&x_pert, &x_m, &is_ov, &sec, &mask, false);
            let max_past_diff = (out1.mu_z.narrow(1, 0, 5) - out2.mu_z.narrow(1, 0, 5))
                .abs()
                .max()
                .double_value(&[]);
            assert!(
                max_past_diff < 1e-5,
                "CAUSALITY LEAK in DenseAxial (latent_moe={latent_moe}): max_past_diff={max_past_diff}"
            );

            // Backward pass check against non-zero targets (since output heads are zero-init!)
            let y_tgt = Tensor::randn_like(&out1.mu_z);
            let loss = (&out1.mu_z - &y_tgt).square().mean(Kind::Float)
                + (&out1.pred_log_rv - &y_tgt).square().mean(Kind::Float);
            loss.backward();
            let grad_sum: f64 = vs
                .variables()
                .values()
                .filter_map(|t| {
                    let g = t.grad();
                    g.defined().then(|| g.abs().sum(Kind::Float).double_value(&[]))
                })
                .sum();
            assert!(grad_sum > 0.0 && grad_sum.is_finite(), "bad grads in DenseAxial");
        }
    }

    #[test]
    fn mpc_enforces_neutrality_tod_spreads_no_trade_band_and_cost_monotonicity() {
        assert!(tod_spread_mult(0) > tod_spread_mult(30));
        assert!(tod_spread_mult(76) > tod_spread_mult(30));

        let n_dec = 120usize; // 6 days x 20 slots
        let n_s = 66usize;    // 6 stocks per each of 11 sectors
        let dn = n_dec * n_s;
        let mut step_ret = vec![0.0f32; dn];
        let mut preds = vec![0.0f32; dn * N_HORIZONS_5M];
        let mut betas = vec![1.0f32; dn];
        let mut sfeats = vec![0u16; dn * 5];
        for k in 0..n_dec {
            for j in 0..n_s {
                let b = 0.7 + 0.6 * (j as f32 / n_s as f32);
                betas[k * n_s + j] = b;
                let s = ((k * 3 + j * 11) % 17) as f32 - 8.0;
                step_ret[k * n_s + j] = s * 1.2e-4;
                for hi in 0..N_HORIZONS_5M {
                    preds[(k * n_s + j) * N_HORIZONS_5M + hi] = s;
                }
                for q in 0..5 {
                    sfeats[(k * n_s + j) * 5 + q] = f32_to_bf16(((j + q * 3) % 7) as f32 - 3.0);
                }
            }
        }
        let panel = Intraday5mPanel {
            n_5m: n_dec,
            n_dec,
            decision_stride: 1,
            n_slots_per_day: 20,
            n_stocks: n_s,
            n_sectors: N_SECTORS_5M as i64,
            f_stock: 5,
            f_macro: 1,
            symbols: (0..n_s).map(|j| format!("S{j}")).collect(),
            delisted: vec![false; n_s],
            sector_ids: (0..n_s).map(|j| (j % N_SECTORS_5M) as i64).collect(),
            stock_feature_names: vec![
                "log_adv_cs".into(),
                "cs_rank_vol1d".into(),
                "cs_rank_r1d".into(),
                "cs_rank_r5d".into(),
                "cum_on_5d_z".into(),
            ],
            macro_feature_names: vec!["m".into()],
            ts_5m_ms: vec![0; n_dec],
            dec_to_5m: (0..n_dec).collect(),
            dec_ts_ms: (0..n_dec).map(|k| k as i64 * 300_000).collect(),
            dec_tod_slot: (0..n_dec).map(|k| k % 20).collect(),
            dec_tod_5m: (0..n_dec).map(|k| ((k % 20) * 3) as u8).collect(),
            is_overnight_step: (0..n_dec).map(|k| k % 20 == 19).collect(),
            prim_5m: vec![],
            stock_features: sfeats,
            macro_features: vec![0.0; n_dec],
            y_exec_raw: vec![],
            y_exec_z: vec![],
            y_sec_resid_z: vec![],
            y_valid: vec![],
            y_fwd_log_rv: vec![],
            step_exec_ret: step_ret,
            sigma_bar: vec![0.0025; dn],
            bar_adv_5m: vec![500_000.0; dn],
            daily_adv: vec![39_000_000.0; dn],
            beta_mkt: betas,
            eligible: vec![true; dn],
            spy_step_ret: vec![0.0; n_dec],
            factor_past_ret: vec![0.0; n_dec * N_RISK_FACTORS_5M],
            train_idx: vec![],
            inner_train_idx: vec![],
            inner_cal_idx: vec![],
            val_idx: (0..n_dec).collect(),
            test_idx: vec![],
        };

        let cal = ReturnCalibrator5m {
            beta: [[0.03; N_HORIZONS_5M]; N_TOD_BUCKETS],
            global_beta: [0.03; N_HORIZONS_5M],
            global_tstat: [5.0; N_HORIZONS_5M],
            shrink_kappa: 4.0,
        };
        let cfg = MpcConfig::default();
        let (sum, _) = run_mpc_backtest_5m(&panel, &panel.val_idx, &preds, None, &cal, &cfg, "val");
        assert!(sum.avg_gross > 0.10, "MPC failed to enter strong calibrated alpha: {}", sum.avg_gross);
        assert!(sum.avg_abs_net < 1e-4, "dollar neutrality violated: {}", sum.avg_abs_net);
        assert!(sum.avg_abs_beta < 1e-3, "beta neutrality violated: {}", sum.avg_abs_beta);
        assert!(sum.avg_gross <= cfg.max_gross_leverage + 1e-6);
        assert!(
            sum.gross_sharpe >= sum.net_sharpe
                && sum.net_sharpe >= sum.net_sharpe_2x
                && sum.net_sharpe_2x >= sum.net_sharpe_3x,
            "cost stress not monotonic: gross={} net={} 2x={} 3x={}",
            sum.gross_sharpe, sum.net_sharpe, sum.net_sharpe_2x, sum.net_sharpe_3x
        );

        // Zero-signal calibrator must sit strictly inside the analytical L1 no-trade band (zero turnover!)
        let zero_cal = ReturnCalibrator5m {
            beta: [[0.0; N_HORIZONS_5M]; N_TOD_BUCKETS],
            global_beta: [0.0; N_HORIZONS_5M],
            global_tstat: [0.0; N_HORIZONS_5M],
            shrink_kappa: 4.0,
        };
        let (zsum, _) = run_mpc_backtest_5m(&panel, &panel.val_idx, &preds, None, &zero_cal, &cfg, "val");
        assert!(zsum.daily_turnover < 1e-9, "zero-alpha traded outside no-trade band: {}", zsum.daily_turnover);

        // Pure-intraday `160m` horizon mode must trade intraday cleanly while maintaining neutrality & monotonic costs!
        let intra_cfg = MpcConfig {
            intraday_only_horizon: true,
            ..Default::default()
        };
        let (isum, _) = run_mpc_backtest_5m(&panel, &panel.val_idx, &preds, None, &cal, &intra_cfg, "val");
        assert!(isum.avg_gross > 0.05, "pure-intraday MPC failed to deploy: {}", isum.avg_gross);
        assert!(isum.avg_abs_net < 1e-4, "pure-intraday dollar neutrality violated: {}", isum.avg_abs_net);
        assert!(isum.avg_abs_beta < 1e-3, "pure-intraday beta neutrality violated: {}", isum.avg_abs_beta);
        assert!(
            isum.gross_sharpe >= isum.net_sharpe && isum.net_sharpe >= isum.net_sharpe_2x,
            "pure-intraday cost stress not monotonic: gross={} net={} 2x={}",
            isum.gross_sharpe, isum.net_sharpe, isum.net_sharpe_2x
        );

        // Session-bounded EOD-flat (`overnight_max_gross = 0.0`) must have EXACTLY zero overnight exposure!
        let eod_cfg = MpcConfig {
            intraday_only_horizon: true,
            overnight_max_gross: 0.0,
            ..Default::default()
        };
        let (esum, _) = run_mpc_backtest_5m(&panel, &panel.val_idx, &preds, None, &cal, &eod_cfg, "val");
        assert!(esum.avg_gross > 0.03, "EOD-flat MPC failed to deploy intraday: {}", esum.avg_gross);
        assert!(
            esum.overnight_gross_sharpe.abs() < 1e-9,
            "EOD-flat MPC leaked overnight exposure: ov_sharpe={}",
            esum.overnight_gross_sharpe
        );
        assert!(esum.avg_abs_net < 1e-4, "EOD-flat dollar neutrality violated: {}", esum.avg_abs_net);
        assert!(esum.avg_abs_beta < 1e-3, "EOD-flat beta neutrality violated: {}", esum.avg_abs_beta);
        assert!(
            esum.gross_sharpe >= esum.net_sharpe && esum.net_sharpe >= esum.net_sharpe_2x,
            "EOD-flat cost stress not monotonic: gross={} net={} 2x={}",
            esum.gross_sharpe, esum.net_sharpe, esum.net_sharpe_2x
        );
    }

    #[test]
    fn e2e_neural_portfolio_causality_margin_and_grad_check() {
        use super::swing_e2e::{diff_e2e_wealth_loss, MacroRiskNet, NeuralPortfolioHead};
        let dev = Device::Cpu;
        tch::manual_seed(42);
        let (b, l, n, f_in, f_mac, d) = (2i64, 10i64, 16i64, 24i64, 12i64, 32i64);
        let mcfg = DenseAxialConfig {
            f_in,
            f_macro: f_mac,
            n_sectors: 4,
            seg_len: l,
            warmup_bars: 2,
            d_model: d,
            n_heads: 2,
            n_layers: 1,
            n_latent_factors: 8,
            dropout: 0.0,
            dual_overnight: false,
            latent_moe: false,
            n_experts: 4,
            use_cross_stock: true,
            cross_stock_attn: false,
            hybrid_cross_stock: true,
        };
        let vs = nn::VarStore::new(dev);
        let root = vs.root();
        let backbone = DenseAxialNet::new(&(&root / "bb"), &mcfg);
        let mac_net = MacroRiskNet::new(&(&root / "mac"));
        let policy = NeuralPortfolioHead::new(&(&root / "pol"), 2.4, 0.05);

        let x = Tensor::randn([b, l, n, f_in], (Kind::Float, dev));
        let mac = Tensor::randn([b, l, f_mac], (Kind::Float, dev));
        let is_ov = Tensor::zeros([b, l], (Kind::Bool, dev));
        let sec = Tensor::arange(n, (Kind::Int64, dev)).remainder(4).reshape([1, 1, n]).expand([b, l, n], false).contiguous();
        let sec_oh = Tensor::arange(n, (Kind::Int64, dev)).remainder(4).reshape([1, 1, n]).one_hot(4).to_kind(Kind::Float);
        let elig = Tensor::ones([b, l, n], (Kind::Bool, dev));
        let econ = Tensor::randn([b, l, n, NeuralPortfolioHead::N_ECON], (Kind::Float, dev)) * 0.5;
        let beta = Tensor::ones([b, l, n], (Kind::Float, dev));
        let har5 = Tensor::full([b, l, MacroRiskNet::N_HAR], -1.8, (Kind::Float, dev))
            + Tensor::randn([b, l, MacroRiskNet::N_HAR], (Kind::Float, dev)) * 0.1;
        let str8 = Tensor::randn([b, l, MacroRiskNet::N_STRESS], (Kind::Float, dev)) * 0.3;

        // 1. Forward + strict broker-physics stock cap & exact L==S dollar neutrality check
        let out1 = backbone.forward(&x, &mac, &is_ov, &sec, &elig, false);
        let pv1 = mac_net.forward(&har5, &str8);
        let mu_a = &out1.mu_z + Tensor::randn_like(&out1.mu_z) * 0.5;
        let mu_b = &out1.mu_z + Tensor::randn_like(&out1.mu_z) * 0.5;
        let mu_std = Tensor::rand_like(&out1.mu_z) * 0.25;
        let ret = Tensor::randn([b, l, n], (Kind::Float, dev)) * 0.02;
        let spy = Tensor::randn([b, l], (Kind::Float, dev)) * 0.01;
        let pol1 = policy.forward(&mu_a, &mu_b, &mu_std, &out1.pred_log_rv, &econ, &beta, &sec_oh, &pv1, &elig, false);
        let max_w: f64 = f64::try_from(pol1.w_aim_stock.abs().max()).unwrap();
        let max_g: f64 = f64::try_from(pol1.w_aim_stock.abs().sum_dim_intlist(-1, false, Kind::Float).max()).unwrap();
        let max_net: f64 = f64::try_from(pol1.w_aim_stock.sum_dim_intlist(-1, false, Kind::Float).abs().max()).unwrap();
        assert!(max_w <= 0.05 + 1e-5, "single-stock cap violated: {max_w}");
        assert!(max_g <= 2.4 + 1e-4, "stock gross cap violated: {max_g}");
        assert!(max_net <= 1e-3, "stock book L==S dollar neutrality violated: {max_net}");

        // 2. Strict temporal causality proof for BOTH Backbone and Convex HAR-X MacroRiskNet!
        let x2 = x.copy();
        let mac2 = mac.copy();
        let har2 = har5.copy();
        let str2 = str8.copy();
        let _ = x2.select(1, l - 1).fill_(9.0);
        let _ = mac2.select(1, l - 1).fill_(-9.0);
        let _ = har2.select(1, l - 1).fill_(-0.5);
        let _ = str2.select(1, l - 1).fill_(3.0);
        let out2 = backbone.forward(&x2, &mac2, &is_ov, &sec, &elig, false);
        let pv2 = mac_net.forward(&har2, &str2);
        let diff_bb: f64 = f64::try_from((out1.h_final.narrow(1, 0, l - 1) - out2.h_final.narrow(1, 0, l - 1)).abs().max()).unwrap();
        let diff_mac: f64 = f64::try_from((pv1.narrow(1, 0, l - 1) - pv2.narrow(1, 0, l - 1)).abs().max()).unwrap();
        assert!(diff_bb < 1e-5 && diff_mac < 1e-5, "CAUSALITY LEAK: diff_bb={diff_bb} diff_mac={diff_mac}");

        // 3. Exact end-to-end backward pass through differentiable proximal-L1 IBKR wealth loss + QLIKE vol loss
        let cr = Tensor::full([b, l, n], 2.5e-4, (Kind::Float, dev));
        let ic = Tensor::full([b, l, n], 0.01, (Kind::Float, dev));
        let bd = Tensor::full([b, l, n], 100e-4 / 252.0, (Kind::Float, dev));
        let (loss, cagr, ash) = diff_e2e_wealth_loss(
            &pol1.w_aim_stock, &pol1.target_beta, &pol1.alpha_stock, &pol1.delta_stock, &pol1.alpha_spy,
            &pol1.sigma_alpha_target,
            &elig, &ret, &spy, &beta, &cr, &ic, &bd,
            2.0, 0.30, 0.30,
        );
        let l_q = ((&pv1 + 1.8) * 2.0).square().mean(Kind::Float);
        let tot_loss = loss + l_q;
        let lv = f64::try_from(&tot_loss).unwrap();
        assert!(lv.is_finite() && cagr.is_finite() && ash.is_finite());
        tot_loss.backward();
        let mut grad_ok = 0usize;
        for (name, p) in vs.variables() {
            let g = p.grad();
            if g.defined() {
                let gn = f64::try_from(g.abs().sum(Kind::Float)).unwrap();
                assert!(gn.is_finite(), "non-finite grad in {name}");
                if gn > 0.0 { grad_ok += 1; }
            }
        }
        assert!(grad_ok >= 15, "too few parameters received gradients: {grad_ok}");
    }
}
