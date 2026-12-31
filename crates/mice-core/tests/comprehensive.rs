use mice_core::dist::{f_sf, normal_cdf, normal_ppf, t_cdf, t_ppf};
use mice_core::linalg::{rev_sweep, sweep};
use mice_core::{
    fit_logit, fit_mlogit, fit_ologit, fit_ols, fit_poisson, fit_truncreg, impute_chained,
    impute_mvn, mi_estimate, mi_test_d1, mi_test_d2, mi_test_d3_from_stats, mi_test_d3_nested,
    mvn_em, pool_estimates, AnalysisModel, ChainedConfig, ColumnType, CompletedEstimate, Dataset,
    ImputeMethod, ImputeVarSpec, KdTree, MiceError, MvnConfig, MvnPrior, PassiveVarSpec,
    PmmMatchType, Rng,
};

#[test]
fn test_distributions_and_sweep_identities() {
    for &p in &[0.001, 0.025, 0.1, 0.5, 0.9, 0.975, 0.999] {
        let z = normal_ppf(p).expect("normal_ppf");
        let back = normal_cdf(z);
        assert!((back - p).abs() < 1e-13, "p={p}, back={back}");
    }
    // Student-t with df=1 is Cauchy: CDF(1) = 0.75
    let c1 = t_cdf(1.0, 1.0).expect("t_cdf df=1");
    assert!((c1 - 0.75).abs() < 1e-12);
    let q975 = t_ppf(0.975, 10.0).expect("t_ppf");
    assert!((q975 - 2.2281388519649385).abs() < 1e-10);
    // F(1, df2) survival equals two-sided t(df2) survival at sqrt(F)
    let f_val = 4.5_f64;
    let sf_f = f_sf(f_val, 1.0, 12.0).expect("f_sf");
    let sf_t = 2.0 * (1.0 - t_cdf(f_val.sqrt(), 12.0).expect("t_cdf"));
    assert!((sf_f - sf_t).abs() < 1e-12);

    // Sweep / rev_sweep roundtrip and Schur complement check
    let mut g = vec![
        4.0, 1.2, -0.6, //
        1.2, 2.5, 0.8, //
        -0.6, 0.8, 3.0,
    ];
    let orig = g.clone();
    sweep(&mut g, 3, 0).expect("sweep 0");
    sweep(&mut g, 3, 1).expect("sweep 1");
    // Conditional variance of col 2 given (0, 1)
    let sig_oo = vec![4.0, 1.2, 1.2, 2.5];
    let sig_om = vec![-0.6, 0.8];
    let slopes = mice_core::linalg::cholesky_solve(&sig_oo, 2, &sig_om).expect("solve");
    let cond_var = 3.0 - (sig_om[0] * slopes[0] + sig_om[1] * slopes[1]);
    assert!((g[6] - slopes[0]).abs() < 1e-13);
    assert!((g[2 * 3 + 1] - slopes[1]).abs() < 1e-13);
    assert!((g[2 * 3 + 2] - cond_var).abs() < 1e-13);

    rev_sweep(&mut g, 3, 1).expect("rev_sweep 1");
    rev_sweep(&mut g, 3, 0).expect("rev_sweep 0");
    for (a, b) in g.iter().zip(orig.iter()) {
        assert!((a - b).abs() < 1e-13);
    }
}

#[test]
fn test_kdtree_exact_knn_and_pmm_types() {
    let mut rng = Rng::from_seed(101);
    let mut pts = Vec::new();
    for i in 0..80 {
        let p = vec![rng.normal(), rng.normal()];
        pts.push((p, i as f64));
    }
    let tree = KdTree::build(pts.clone()).expect("build kdtree");
    let q = [0.25, -0.4];
    let got = tree.knn(&q, 5).expect("knn");
    let mut brute: Vec<(f64, f64)> = pts
        .iter()
        .map(|(p, val)| {
            let d = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2);
            (d, *val)
        })
        .collect();
    brute.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut got_ids: Vec<i64> = got.iter().map(|x| x.1.round() as i64).collect();
    let mut exp_ids: Vec<i64> = brute.iter().take(5).map(|x| x.1.round() as i64).collect();
    got_ids.sort();
    exp_ids.sort();
    assert_eq!(got_ids, exp_ids);

    // PMM Types 0, 1, 2 must only draw values that exist in y_obs
    let n = 200;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut obs_vals = Vec::new();
    for i in 0..n {
        let xi = rng.normal();
        x.push(Some(xi));
        if i % 4 == 0 {
            y.push(None);
        } else {
            let yi = (1.0 + 2.0 * xi + 0.5 * rng.normal()).round() * 0.5;
            obs_vals.push(yi);
            y.push(Some(yi));
        }
    }
    let ds = Dataset::from_columns(
        vec!["x".to_string(), "y".to_string()],
        vec![ColumnType::Continuous, ColumnType::Continuous],
        vec![x, y],
    )
    .expect("dataset");

    for (mt, kd) in [
        (PmmMatchType::Type0, false),
        (PmmMatchType::Type1, false),
        (PmmMatchType::Type2, true),
    ] {
        let res = impute_chained(
            &ds,
            &ChainedConfig {
                m: 3,
                burn_in: 5,
                seed: 77,
                threads: Some(2),
                specs: vec![ImputeVarSpec {
                    target: "y".to_string(),
                    method: ImputeMethod::Pmm {
                        k_donors: 5,
                        match_type: mt,
                        use_kdtree: kd,
                    },
                    predictors: Some(vec!["x".to_string()]),
                }],
                passive: Vec::new(),
                sort_by_missingness: true,
            },
        )
        .expect("pmm chained");
        for imp in &res.imputations {
            for r in 0..n {
                let v = imp.columns[1][r];
                assert!(
                    obs_vals.iter().any(|&ov| (ov - v).abs() < 1e-12),
                    "PMM imputed value {v} not in observed donor pool"
                );
            }
        }
    }
}

#[test]
fn test_chained_all_seven_models_passive_and_thread_determinism() {
    let mut rng = Rng::from_seed(2026);
    let n = 360;

    let mut x_comp = Vec::with_capacity(n);
    let mut y_reg = Vec::with_capacity(n);
    let mut y_pmm = Vec::with_capacity(n);
    let mut y_bin = Vec::with_capacity(n);
    let mut y_ord = Vec::with_capacity(n);
    let mut y_nom = Vec::with_capacity(n);
    let mut y_cnt = Vec::with_capacity(n);
    let mut y_trunc = Vec::with_capacity(n);

    for i in 0..n {
        let x = rng.normal();
        let reg_v = 1.0 + 1.5 * x + 0.7 * rng.normal();
        let pmm_v = -0.5 + 1.2 * x + 0.5 * reg_v + 0.6 * rng.normal();
        let prob = 1.0 / (1.0 + (-(0.3 + 1.4 * x)).exp());
        let bin_v = if rng.uniform_open01() < prob {
            1.0
        } else {
            0.0
        };
        let ord_lat = 0.9 * x + rng.normal();
        let ord_v = if ord_lat < -0.5 {
            1.0
        } else if ord_lat < 0.7 {
            2.0
        } else {
            3.0
        };
        let u_nom = rng.uniform_open01();
        let p1 = (0.8 * x).exp();
        let p2 = (-0.7 * x).exp();
        let denom = 1.0 + p1 + p2;
        let nom_v = if u_nom < 1.0 / denom {
            0.0
        } else if u_nom < (1.0 + p1) / denom {
            1.0
        } else {
            2.0
        };
        let rate = (0.4 + 0.45 * x).clamp(-3.0, 4.0).exp();
        let cnt_v = rng.poisson(rate).expect("poisson") as f64;
        let tr_v = rng
            .truncated_normal(3.0 + 1.1 * x, 1.0, 0.5, 10.0)
            .expect("truncreg");

        // Arbitrary MAR missingness across all 7 variables (~15-20%)
        x_comp.push(Some(x));
        y_reg.push(if i % 7 == 0 { None } else { Some(reg_v) });
        y_pmm.push(if i % 6 == 1 { None } else { Some(pmm_v) });
        y_bin.push(if i % 5 == 2 { None } else { Some(bin_v) });
        y_ord.push(if i % 8 == 3 { None } else { Some(ord_v) });
        y_nom.push(if i % 9 == 4 { None } else { Some(nom_v) });
        y_cnt.push(if i % 7 == 5 { None } else { Some(cnt_v) });
        y_trunc.push(if i % 6 == 4 { None } else { Some(tr_v) });
    }

    let ds = Dataset::from_columns(
        vec![
            "x".to_string(),
            "y_reg".to_string(),
            "y_pmm".to_string(),
            "y_bin".to_string(),
            "y_ord".to_string(),
            "y_nom".to_string(),
            "y_cnt".to_string(),
            "y_trunc".to_string(),
        ],
        vec![
            ColumnType::Continuous,
            ColumnType::Continuous,
            ColumnType::Continuous,
            ColumnType::Binary,
            ColumnType::Ordinal(vec![1.0, 2.0, 3.0]),
            ColumnType::Nominal(vec![0.0, 1.0, 2.0]),
            ColumnType::Count,
            ColumnType::Continuous,
        ],
        vec![x_comp, y_reg, y_pmm, y_bin, y_ord, y_nom, y_cnt, y_trunc],
    )
    .expect("dataset");

    let summary = ds.summarize_missingness();
    assert!(!summary.is_monotone);
    assert!(summary.patterns.len() > 2);

    let make_cfg = |threads: usize| ChainedConfig {
        m: 6,
        burn_in: 6,
        seed: 999,
        threads: Some(threads),
        specs: vec![
            ImputeVarSpec {
                target: "y_reg".to_string(),
                method: ImputeMethod::Regress,
                predictors: None,
            },
            ImputeVarSpec {
                target: "y_pmm".to_string(),
                method: ImputeMethod::Pmm {
                    k_donors: 5,
                    match_type: PmmMatchType::Type1,
                    use_kdtree: false,
                },
                predictors: None,
            },
            ImputeVarSpec {
                target: "y_bin".to_string(),
                method: ImputeMethod::Logit,
                predictors: Some(vec!["x".to_string(), "y_reg".to_string()]),
            },
            ImputeVarSpec {
                target: "y_ord".to_string(),
                method: ImputeMethod::Ologit,
                predictors: Some(vec!["x".to_string(), "y_reg".to_string()]),
            },
            ImputeVarSpec {
                target: "y_nom".to_string(),
                method: ImputeMethod::Mlogit,
                predictors: Some(vec!["x".to_string(), "y_reg".to_string()]),
            },
            ImputeVarSpec {
                target: "y_cnt".to_string(),
                method: ImputeMethod::Poisson,
                predictors: Some(vec!["x".to_string(), "y_reg".to_string()]),
            },
            ImputeVarSpec {
                target: "y_trunc".to_string(),
                method: ImputeMethod::Truncreg {
                    lower: 0.5,
                    upper: 10.0,
                },
                predictors: Some(vec!["x".to_string(), "y_reg".to_string()]),
            },
        ],
        passive: vec![PassiveVarSpec {
            name: "reg_sq".to_string(),
            expr: "y_reg ^ 2 + 1".to_string(),
            col_type: ColumnType::Continuous,
        }],
        sort_by_missingness: true,
    };

    let res_1t = impute_chained(&ds, &make_cfg(1)).expect("chained 1t");
    let res_4t = impute_chained(&ds, &make_cfg(4)).expect("chained 4t");
    assert_eq!(res_1t.threads_used, 1);
    assert_eq!(res_4t.threads_used, 4);
    assert_eq!(res_1t.imputations, res_4t.imputations);
    assert_eq!(res_1t.traces, res_4t.traces);

    let c_reg = res_1t.imputations[0].col_index("y_reg").expect("y_reg");
    let c_bin = res_1t.imputations[0].col_index("y_bin").expect("y_bin");
    let c_ord = res_1t.imputations[0].col_index("y_ord").expect("y_ord");
    let c_nom = res_1t.imputations[0].col_index("y_nom").expect("y_nom");
    let c_cnt = res_1t.imputations[0].col_index("y_cnt").expect("y_cnt");
    let c_trn = res_1t.imputations[0].col_index("y_trunc").expect("y_trunc");
    let c_psv = res_1t.imputations[0].col_index("reg_sq").expect("reg_sq");

    for imp in &res_1t.imputations {
        for r in 0..n {
            for col in &imp.columns {
                assert!(col[r].is_finite(), "non-finite imputed cell");
            }
            let b = imp.columns[c_bin][r];
            assert!(b == 0.0 || b == 1.0);
            let o = imp.columns[c_ord][r];
            assert!(o == 1.0 || o == 2.0 || o == 3.0);
            let nm = imp.columns[c_nom][r];
            assert!(nm == 0.0 || nm == 1.0 || nm == 2.0);
            let ct = imp.columns[c_cnt][r];
            assert!(ct >= 0.0 && (ct - ct.round()).abs() < 1e-12);
            let tr = imp.columns[c_trn][r];
            assert!((0.5..=10.0).contains(&tr), "tr={tr} out of [0.5, 10.0]");
            let psv = imp.columns[c_psv][r];
            let reg_v = imp.columns[c_reg][r];
            assert!((psv - (reg_v * reg_v + 1.0)).abs() < 1e-11);
        }
    }

    // Pool OLS of y_reg ~ 1 + x and verify true slope 1.5 is recovered within 3 SE
    let (pooled, ests) = mi_estimate(
        &res_1t.imputations,
        &AnalysisModel::Ols {
            outcome: "y_reg".to_string(),
            predictors: vec!["x".to_string()],
        },
        0.05,
        Some(2),
    )
    .expect("mi_estimate");
    assert!((pooled.params[0].estimate - 1.0).abs() < 3.0 * pooled.params[0].std_error);
    assert!((pooled.params[1].estimate - 1.5).abs() < 3.0 * pooled.params[1].std_error);

    // D1 and D2 tests on slope x == 0 must reject strongly
    let contrast = vec![0.0, 1.0];
    let d1 = mi_test_d1(&pooled, &contrast, 1, None).expect("d1");
    let d2 = mi_test_d2(&ests, &contrast, 1, None).expect("d2");
    assert!((d1.f_stat - pooled.params[1].t_stat.powi(2)).abs() < 1e-10);
    assert!(d1.p_value < 1e-6);
    assert!(d2.p_value < 1e-6);

    // D3 nested LR test comparing y_pmm ~ x + y_reg vs y_pmm ~ x
    let d3 = mi_test_d3_nested(
        &res_1t.imputations,
        "y_pmm",
        &["x".to_string(), "y_reg".to_string()],
        &["x".to_string()],
        "ols",
    )
    .expect("d3 nested");
    assert!(d3.f_stat > 5.0);
    assert!(d3.p_value < 0.05);
}

#[test]
fn test_mvn_em_monotonicity_and_mcmc_diagnostics() {
    let mut rng = Rng::from_seed(31415);
    let n = 400;
    let mut c0 = Vec::with_capacity(n);
    let mut c1 = Vec::with_capacity(n);
    let mut c2 = Vec::with_capacity(n);
    for i in 0..n {
        let z0 = rng.normal();
        let z1 = rng.normal();
        let z2 = rng.normal();
        let y0 = 1.0 + z0;
        let y1 = -2.0 + 0.8 * z0 + 0.6 * z1;
        let y2 = 0.5 + 0.5 * z0 + 0.5 * z1 + 0.7 * z2;
        c0.push(Some(y0));
        c1.push(if i % 5 == 0 { None } else { Some(y1) });
        c2.push(if y0 > 1.8 && i % 2 == 0 {
            None
        } else {
            Some(y2)
        });
    }
    let ds = Dataset::from_columns(
        vec!["v0".to_string(), "v1".to_string(), "v2".to_string()],
        vec![ColumnType::Continuous; 3],
        vec![c0, c1, c2],
    )
    .expect("mvn dataset");

    let em = mvn_em(
        &ds.columns,
        &ds.missing,
        &ds.names,
        ds.n_rows,
        300,
        1e-9,
        MvnPrior::Jeffreys,
    )
    .expect("mvn_em");
    assert!(em.converged);
    // Observed-data log-likelihood must be monotonically non-decreasing in EM
    for w in em.log_lik_history.windows(2) {
        assert!(
            w[1] >= w[0] - 1e-8,
            "EM log-lik decreased: {} -> {}",
            w[0],
            w[1]
        );
    }
    assert!((em.mu[0] - 1.0).abs() < 0.15);
    assert!((em.mu[1] + 2.0).abs() < 0.15);
    assert!((em.mu[2] - 0.5).abs() < 0.15);

    let mvn_res = impute_mvn(
        &ds,
        &MvnConfig {
            variables: None,
            m: 4,
            burn_in: 60,
            burn_between: 0,
            seed: 555,
            prior: MvnPrior::Jeffreys,
            em_max_iter: 300,
            em_tol: 1e-8,
            threads: Some(2),
        },
    )
    .expect("impute_mvn");
    for rhat in &mvn_res.diagnostics.rhat_means {
        let r = rhat.expect("rhat present");
        assert!(r < 1.15, "MVN Rhat too large: {r}");
    }
    for acf in &mvn_res.diagnostics.acf_means {
        assert!(!acf.is_empty());
        assert!(acf
            .iter()
            .all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
    }
}

#[test]
fn test_rubin_barnard_rubin_and_d1_d2_d3_exact() {
    // Hand-verifiable 2-parameter, m=5 completed-data estimates
    let ests: Vec<CompletedEstimate> = [
        ([1.0, 2.0], [0.04, 0.01, 0.01, 0.09]),
        ([1.2, 1.8], [0.05, 0.01, 0.01, 0.08]),
        ([0.9, 2.1], [0.04, 0.00, 0.00, 0.10]),
        ([1.1, 2.3], [0.03, 0.01, 0.01, 0.09]),
        ([1.3, 1.8], [0.04, 0.01, 0.01, 0.09]),
    ]
    .iter()
    .map(|(b, v)| CompletedEstimate {
        names: vec!["b0".to_string(), "b1".to_string()],
        beta: b.to_vec(),
        vce: v.to_vec(),
        df_complete: Some(40.0),
    })
    .collect();

    let pooled = pool_estimates(&ests, 0.05).expect("pool");
    // Q_bar[0] = (1.0+1.2+0.9+1.1+1.3)/5 = 1.1
    assert!((pooled.params[0].estimate - 1.1).abs() < 1e-14);
    // Q_bar[1] = (2.0+1.8+2.1+2.3+1.8)/5 = 2.0
    assert!((pooled.params[1].estimate - 2.0).abs() < 1e-14);
    // W[0,0] = (0.04+0.05+0.04+0.03+0.04)/5 = 0.04
    assert!((pooled.params[0].within_var - 0.04).abs() < 1e-14);
    // B[0,0] = ((-0.1)^2 + 0.1^2 + (-0.2)^2 + 0^2 + 0.2^2)/4 = 0.10/4 = 0.025
    assert!((pooled.params[0].between_var - 0.025).abs() < 1e-14);
    // T[0,0] = 0.04 + 1.2 * 0.025 = 0.07
    assert!((pooled.params[0].total_var - 0.07).abs() < 1e-14);
    // RVI[0] = 0.03 / 0.04 = 0.75
    assert!((pooled.params[0].rvi - 0.75).abs() < 1e-14);
    // df_rubin = 4 * (1 + 1/0.75)^2 = 4 * (7/3)^2 = 196/9
    let df_old = 196.0 / 9.0;
    assert!((pooled.params[0].df_rubin - df_old).abs() < 1e-12);
    // Barnard-Rubin: gamma_small = 0.03/0.07 = 3/7; nu_obs = (41/43)*40*(4/7)
    let nu_obs = (41.0 / 43.0) * 40.0 * (4.0 / 7.0);
    let nu_br = 1.0 / (1.0 / df_old + 1.0 / nu_obs);
    assert!((pooled.params[0].df - nu_br).abs() < 1e-12);

    // Joint D1 and D2 for H0: b0 = 0, b1 = 0
    let c_id = vec![1.0, 0.0, 0.0, 1.0];
    let d1 = mi_test_d1(&pooled, &c_id, 2, None).expect("d1 joint");
    let d2 = mi_test_d2(&ests, &c_id, 2, None).expect("d2 joint");
    assert!(
        (d1.f_stat - 18.975_316_661_253_66).abs() < 1e-10
            && (d1.p_value - 0.000_325_735_001_750_306_67).abs() < 1e-10
    );
    assert!(d2.f_stat > 15.0 && d2.p_value < 1e-3);

    // D3 from exact stats
    let d3 = mi_test_d3_from_stats(5, 2, 12.0, 10.0).expect("d3 stats");
    // r3 = (6 / (2 * 4)) * (12 - 10) = 1.5; D3 = 10 / (2 * 2.5) = 2.0
    assert!((d3.r_stat - 1.5).abs() < 1e-14);
    assert!((d3.f_stat - 2.0).abs() < 1e-14);
}

#[test]
fn test_collinearity_and_error_guards() {
    // Collinear matrix: col 2 == col 0 + 2 * col 1
    let n = 40;
    let mut x = Vec::with_capacity(n * 3);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let x1 = (i as f64) * 0.1;
        let x2 = 1.0 + 2.0 * x1;
        x.extend_from_slice(&[1.0, x1, x2]);
        y.push(0.5 + 1.2 * x1);
    }
    let ols = fit_ols(&x, &y, n, 3).expect("collinear ols");
    assert_eq!(ols.kept_cols, vec![0, 1]);
    assert!(ols.beta[2] == 0.0);

    let y_bin: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
    assert!(fit_logit(&x, &y_bin, n, 3).is_ok());
    assert!(fit_poisson(&x, &y_bin, None, n, 3).is_ok());
    let y_cat: Vec<f64> = (0..n).map(|i| (i % 3) as f64).collect();
    assert!(fit_mlogit(&x, &y_cat, None, n, 3).is_ok());
    // ologit without intercept column
    let mut x_no_int = Vec::with_capacity(n * 2);
    for i in 0..n {
        let x1 = (i as f64) * 0.1;
        x_no_int.extend_from_slice(&[x1, 2.0 * x1]);
    }
    assert!(fit_ologit(&x_no_int, &y_cat, None, n, 2).is_ok());
    let y_pos: Vec<f64> = (0..n).map(|i| 1.0 + (i as f64) * 0.2).collect();
    assert!(fit_truncreg(&x, &y_pos, n, 3, 0.0, 20.0).is_ok());

    // Malformed / singular inputs return Err cleanly
    let bad_ds = Dataset::from_columns(
        vec!["a".to_string(), "b".to_string()],
        vec![ColumnType::Continuous; 2],
        vec![
            vec![None, None, None],
            vec![Some(1.0), Some(2.0), Some(3.0)],
        ],
    )
    .expect("bad_ds");
    let err = impute_chained(
        &bad_ds,
        &ChainedConfig {
            m: 2,
            burn_in: 2,
            specs: vec![ImputeVarSpec {
                target: "a".to_string(),
                method: ImputeMethod::Regress,
                predictors: None,
            }],
            ..Default::default()
        },
    )
    .expect_err("zero observed error");
    assert!(matches!(err, MiceError::InvalidInput(_)));

    let tr_err = fit_truncreg(&x, &y_pos, n, 3, 5.0, 5.0).expect_err("invalid trunc bounds");
    assert!(matches!(tr_err, MiceError::InvalidInput(_)));
}
