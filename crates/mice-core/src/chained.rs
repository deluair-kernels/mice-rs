//! Parallel Fully Conditional Specification (`mi impute chained` / FCS / MICE).

use crate::data::{ColumnType, Dataset};
use crate::error::{MiceError, Result};
use crate::expr::Expr;
use crate::models::{
    impute_logit, impute_mlogit, impute_ologit, impute_pmm, impute_poisson, impute_regress,
    impute_truncreg, PmmMatchType,
};
use crate::rng::{derive_chain_seed, Rng};
use std::collections::HashSet;

/// Univariate conditional imputation specification.
#[derive(Debug, Clone, PartialEq)]
pub enum ImputeMethod {
    /// Predictive Mean Matching (`pmm`).
    Pmm {
        /// Number of nearest donors (`k`).
        k_donors: usize,
        /// Donor-matching type (`Type0`, `Type1`, or `Type2`).
        match_type: PmmMatchType,
        /// Whether to use the multi-D `KdTree` structure (`true`) or 1D binary search (`false`).
        use_kdtree: bool,
    },
    /// Bayesian linear regression (`regress`).
    Regress,
    /// Bayesian binary logistic regression (`logit`).
    Logit,
    /// Bayesian proportional-odds ordered logistic regression (`ologit`).
    Ologit,
    /// Bayesian multinomial logistic regression (`mlogit`).
    Mlogit,
    /// Bayesian Poisson count regression (`poisson`).
    Poisson,
    /// Bayesian truncated normal regression (`truncreg`).
    Truncreg {
        /// Lower truncation bound (`f64::NEG_INFINITY` for unbounded below).
        lower: f64,
        /// Upper truncation bound (`f64::INFINITY` for unbounded above).
        upper: f64,
    },
}

/// Target variable specification for chained imputation.
#[derive(Debug, Clone, PartialEq)]
pub struct ImputeVarSpec {
    /// Column name to impute.
    pub target: String,
    /// Conditional imputation method.
    pub method: ImputeMethod,
    /// Optional explicit predictor column names. `None` uses all other active columns.
    pub predictors: Option<Vec<String>>,
}

/// Passive / derived variable specification updated during each FCS iteration.
#[derive(Debug, Clone, PartialEq)]
pub struct PassiveVarSpec {
    /// Name of derived column (created if absent, overwritten if present).
    pub name: String,
    /// Expression string (e.g. `"age * age"` or `"log(income + 1)"`).
    pub expr: String,
    /// Column type of the derived variable.
    pub col_type: ColumnType,
}

/// Configuration for `mi impute chained`.
#[derive(Debug, Clone, PartialEq)]
pub struct ChainedConfig {
    /// Number of completed imputed datasets `m`.
    pub m: usize,
    /// Number of burn-in cycles per chain.
    pub burn_in: usize,
    /// Base deterministic PRNG seed.
    pub seed: u64,
    /// Number of worker threads (`None` -> `available_parallelism()`).
    pub threads: Option<usize>,
    /// Imputed variable specifications.
    pub specs: Vec<ImputeVarSpec>,
    /// Passive / derived variable specifications.
    pub passive: Vec<PassiveVarSpec>,
    /// Visit variables in ascending order of missingness count (`true` matches Stata default).
    pub sort_by_missingness: bool,
}

impl Default for ChainedConfig {
    fn default() -> Self {
        Self {
            m: 5,
            burn_in: 10,
            seed: 42,
            threads: None,
            specs: Vec::new(),
            passive: Vec::new(),
            sort_by_missingness: true,
        }
    }
}

/// Per-cycle convergence summary for one imputed variable across all `m` chains.
#[derive(Debug, Clone, PartialEq)]
pub struct VariableTrace {
    /// Variable name.
    pub variable: String,
    /// Mean of imputed entries across cycles `[chain][cycle]`.
    pub chain_means: Vec<Vec<f64>>,
    /// Standard deviation of imputed entries across cycles `[chain][cycle]`.
    pub chain_sds: Vec<Vec<f64>>,
    /// Gelman-Rubin potential scale reduction factor `Rhat` on second-half cycle means (if `m >= 2 && burn_in >= 4`).
    pub rhat: Option<f64>,
}

/// Result of `mi impute chained`.
#[derive(Debug, Clone, PartialEq)]
pub struct ChainedResult {
    /// `m` completed datasets.
    pub imputations: Vec<Dataset>,
    /// Convergence traces per imputed variable.
    pub traces: Vec<VariableTrace>,
    /// Ordered variable visit sequence actually used.
    pub visit_order: Vec<String>,
    /// Number of OS threads used.
    pub threads_used: usize,
}

#[derive(Debug, Clone)]
struct BoundPassive {
    col_idx: usize,
    expr: Expr,
    deps: Vec<usize>,
}

#[derive(Debug, Clone)]
struct BoundTarget {
    fixed: Option<crate::models::FixedPmm>,
    name: String,
    col_idx: usize,
    method: ImputeMethod,
    pred_cols: Vec<usize>,
    obs_rows: Vec<usize>,
    mis_rows: Vec<usize>,
}

/// Compute Gelman-Rubin `Rhat` across `m >= 2` chains of length `n_half >= 2`.
pub fn gelman_rubin_rhat(chains: &[Vec<f64>]) -> Option<f64> {
    let m = chains.len();
    if m < 2 {
        return None;
    }
    let total_len = chains[0].len();
    let start = total_len / 2;
    let n = total_len - start;
    if n < 2 {
        return None;
    }
    let mut chain_means = Vec::with_capacity(m);
    let mut chain_vars = Vec::with_capacity(m);
    for ch in chains {
        if ch.len() != total_len {
            return None;
        }
        let slice = &ch[start..];
        let mean = slice.iter().sum::<f64>() / (n as f64);
        let var = slice.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / ((n - 1) as f64);
        chain_means.push(mean);
        chain_vars.push(var);
    }
    let w = chain_vars.iter().sum::<f64>() / (m as f64);
    let grand_mean = chain_means.iter().sum::<f64>() / (m as f64);
    let b = (n as f64)
        * chain_means
            .iter()
            .map(|&cm| (cm - grand_mean) * (cm - grand_mean))
            .sum::<f64>()
        / ((m - 1) as f64);
    if w <= 1e-18 {
        return Some(1.0);
    }
    let var_hat = ((n - 1) as f64 / (n as f64)) * w + b / (n as f64);
    Some((var_hat / w).sqrt().max(1.0))
}

fn evaluate_passives(ds: &mut Dataset, passives: &[BoundPassive]) -> Result<()> {
    for p in passives {
        let mut vals = Vec::with_capacity(ds.n_rows);
        for r in 0..ds.n_rows {
            vals.push(p.expr.eval_row(&ds.columns, r)?);
        }
        for (r, &v) in vals.iter().enumerate() {
            ds.missing[p.col_idx][r] = !v.is_finite();
        }
        ds.columns[p.col_idx] = vals;
    }
    Ok(())
}

/// Run `mi impute chained` (FCS/MICE) across `m` parallel deterministic chains.
pub fn impute_chained(dataset: &Dataset, config: &ChainedConfig) -> Result<ChainedResult> {
    if config.m == 0 {
        return Err(MiceError::InvalidInput("m must be >= 1".to_string()));
    }
    if config.burn_in == 0 {
        return Err(MiceError::InvalidInput("burn_in must be >= 1".to_string()));
    }
    if config.specs.is_empty() {
        return Err(MiceError::InvalidInput(
            "chained imputation requires at least one variable spec".to_string(),
        ));
    }

    // Prepare template dataset with inferred categorical levels and passive columns registered
    let mut template = dataset.clone();
    template.infer_levels();

    let mut passive_col_indices = HashSet::new();
    let mut bound_passives = Vec::with_capacity(config.passive.len());
    for p in &config.passive {
        let col_idx = match template.col_index(&p.name) {
            Ok(idx) => idx,
            Err(_) => {
                let init_vals = vec![f64::NAN; template.n_rows];
                template.add_column(p.name.clone(), p.col_type.clone(), init_vals)?
            }
        };
        passive_col_indices.insert(col_idx);
        let parsed = Expr::parse(&p.expr)?;
        let bound = parsed.bind(template.name_map())?;
        let mut deps = Vec::new();
        bound.referenced_columns(&mut deps);
        bound_passives.push(BoundPassive {
            col_idx,
            expr: bound,
            deps,
        });
    }

    // Bind targets & predictors
    let mut seen_targets = HashSet::new();
    let mut bound_targets = Vec::with_capacity(config.specs.len());
    for spec in &config.specs {
        let col_idx = template.col_index(&spec.target)?;
        if !seen_targets.insert(col_idx) {
            return Err(MiceError::InvalidInput(format!(
                "duplicate target variable '{}' in chained specs",
                spec.target
            )));
        }
        if passive_col_indices.contains(&col_idx) {
            return Err(MiceError::InvalidInput(format!(
                "variable '{}' cannot be both passive and actively imputed",
                spec.target
            )));
        }
        let (obs_rows, mis_rows) = template.observed_and_missing_rows(col_idx);
        if obs_rows.is_empty() {
            return Err(MiceError::InvalidInput(format!(
                "target variable '{}' has zero observed values",
                spec.target
            )));
        }

        let pred_cols: Vec<usize> = match &spec.predictors {
            Some(names) => {
                let mut cols = Vec::with_capacity(names.len());
                for name in names {
                    let idx = template.col_index(name)?;
                    if idx == col_idx {
                        return Err(MiceError::InvalidInput(format!(
                            "variable '{}' cannot predict itself",
                            spec.target
                        )));
                    }
                    cols.push(idx);
                }
                cols
            }
            None => {
                // Default predictors: all columns except target and any passive var that directly depends on target
                let mut cols = Vec::new();
                for c in 0..template.n_cols {
                    if c == col_idx {
                        continue;
                    }
                    if let Some(p) = bound_passives.iter().find(|bp| bp.col_idx == c) {
                        if p.deps.contains(&col_idx) {
                            continue;
                        }
                    }
                    cols.push(c);
                }
                cols
            }
        };

        bound_targets.push(BoundTarget {
            fixed: None,
            name: spec.target.clone(),
            col_idx,
            method: spec.method.clone(),
            pred_cols,
            obs_rows,
            mis_rows,
        });
    }

    for t in &bound_targets {
        if matches!(t.method, ImputeMethod::Pmm { k_donors: 0, .. }) {
            return Err(MiceError::InvalidInput(
                "PMM requires at least one donor".into(),
            ));
        }
        for &c in &t.pred_cols {
            if !seen_targets.contains(&c)
                && !passive_col_indices.contains(&c)
                && template.missing[c].contains(&true)
            {
                return Err(MiceError::InvalidInput(format!(
                    "incomplete predictor '{}' must be imputed or excluded",
                    template.names[c]
                )));
            }
        }
    }
    for t in &mut bound_targets {
        if let ImputeMethod::Pmm {
            k_donors,
            match_type: PmmMatchType::Type1,
            use_kdtree: false,
        } = t.method
        {
            if !t.mis_rows.is_empty()
                && t.pred_cols
                    .iter()
                    .all(|c| !seen_targets.contains(c) && !passive_col_indices.contains(c))
            {
                let (x, p) = template.build_design_matrix(&t.obs_rows, &t.pred_cols, true);
                let (xm, _) = template.build_design_matrix(&t.mis_rows, &t.pred_cols, true);
                let y: Vec<_> = t
                    .obs_rows
                    .iter()
                    .map(|&r| template.columns[t.col_idx][r])
                    .collect();
                t.fixed = Some(crate::models::FixedPmm::new(&x, &y, &xm, p, k_donors)?);
            }
        }
    }
    if config.sort_by_missingness {
        bound_targets.sort_by_key(|t| t.mis_rows.len());
    }
    let visit_order: Vec<String> = bound_targets.iter().map(|t| t.name.clone()).collect();

    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let threads_used = config.threads.unwrap_or(avail).max(1).min(config.m);

    // Parallel execution across m chains via std::thread::scope
    type ChainResult = (Dataset, Vec<Vec<f64>>, Vec<Vec<f64>>);
    let mut chain_outputs: Vec<Option<Result<ChainResult>>> = (0..config.m).map(|_| None).collect();

    let chunk_size = config.m.div_ceil(threads_used);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads_used);
        for (worker_idx, chunk) in chain_outputs.chunks_mut(chunk_size).enumerate() {
            let base_idx = worker_idx * chunk_size;
            let tpl = &template;
            let targets = &bound_targets;
            let passives = &bound_passives;
            let burn_in = config.burn_in;
            let base_seed = config.seed;
            handles.push(scope.spawn(move || {
                for (offset, slot) in chunk.iter_mut().enumerate() {
                    let chain_idx = base_idx + offset;
                    let res =
                        run_single_chain(tpl, targets, passives, burn_in, base_seed, chain_idx);
                    *slot = Some(res);
                }
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    let n_targets = bound_targets.len();
    let mut imputations = Vec::with_capacity(config.m);
    let mut all_means: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); config.m]; n_targets];
    let mut all_sds: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); config.m]; n_targets];

    for (chain_idx, slot) in chain_outputs.into_iter().enumerate() {
        let res = slot.ok_or_else(|| {
            MiceError::NumericalError(format!("missing output for chain {chain_idx}"))
        })??;
        let (ds, means, sds) = res;
        imputations.push(ds);
        for t in 0..n_targets {
            all_means[t][chain_idx] = means[t].clone();
            all_sds[t][chain_idx] = sds[t].clone();
        }
    }

    let mut traces = Vec::with_capacity(n_targets);
    for t in 0..n_targets {
        let rhat = if !bound_targets[t].mis_rows.is_empty() {
            gelman_rubin_rhat(&all_means[t])
        } else {
            None
        };
        traces.push(VariableTrace {
            variable: bound_targets[t].name.clone(),
            chain_means: std::mem::take(&mut all_means[t]),
            chain_sds: std::mem::take(&mut all_sds[t]),
            rhat,
        });
    }

    Ok(ChainedResult {
        imputations,
        traces,
        visit_order,
        threads_used,
    })
}

type SingleChainOutput = (Dataset, Vec<Vec<f64>>, Vec<Vec<f64>>);

fn run_single_chain(
    template: &Dataset,
    targets: &[BoundTarget],
    passives: &[BoundPassive],
    burn_in: usize,
    base_seed: u64,
    chain_idx: usize,
) -> Result<SingleChainOutput> {
    let mut ds = template.clone();
    let mut rng = Rng::from_seed(derive_chain_seed(base_seed, chain_idx));

    // Step 1: Initialize all missing entries of active targets by random draw from observed values
    for t in targets {
        for &r in &t.mis_rows {
            let pick = rng.uniform_index(t.obs_rows.len());
            ds.columns[t.col_idx][r] = ds.columns[t.col_idx][t.obs_rows[pick]];
        }
    }
    evaluate_passives(&mut ds, passives)?;

    let n_targets = targets.len();
    let mut trace_means = vec![Vec::with_capacity(burn_in); n_targets];
    let mut trace_sds = vec![Vec::with_capacity(burn_in); n_targets];

    // Step 2: FCS burn-in cycles
    for _cycle in 0..burn_in {
        for (t_idx, t) in targets.iter().enumerate() {
            if t.mis_rows.is_empty() {
                trace_means[t_idx].push(0.0);
                trace_sds[t_idx].push(0.0);
                continue;
            }
            let n_mis = t.mis_rows.len();
            let draws = if let Some(fixed) = &t.fixed {
                fixed.draw(&mut rng)?
            } else {
                let include_intercept = !matches!(t.method, ImputeMethod::Ologit);
                let (x_obs, p) =
                    ds.build_design_matrix(&t.obs_rows, &t.pred_cols, include_intercept);
                let (x_mis, _) =
                    ds.build_design_matrix(&t.mis_rows, &t.pred_cols, include_intercept);
                let y_obs: Vec<f64> = t
                    .obs_rows
                    .iter()
                    .map(|&r| ds.columns[t.col_idx][r])
                    .collect();
                let n_obs = t.obs_rows.len();

                let lvls_opt = match &ds.types[t.col_idx] {
                    ColumnType::Nominal(lvls) | ColumnType::Ordinal(lvls) if lvls.len() >= 2 => {
                        Some(lvls.as_slice())
                    }
                    _ => None,
                };

                match &t.method {
                    ImputeMethod::Pmm {
                        k_donors,
                        match_type,
                        use_kdtree,
                    } => impute_pmm(
                        &x_obs,
                        &y_obs,
                        n_obs,
                        &x_mis,
                        n_mis,
                        p,
                        *k_donors,
                        *match_type,
                        *use_kdtree,
                        &mut rng,
                    )?,
                    ImputeMethod::Regress => {
                        impute_regress(&x_obs, &y_obs, n_obs, &x_mis, n_mis, p, &mut rng)?
                    }
                    ImputeMethod::Logit => {
                        impute_logit(&x_obs, &y_obs, n_obs, &x_mis, n_mis, p, &mut rng)?
                    }
                    ImputeMethod::Ologit => {
                        impute_ologit(&x_obs, &y_obs, n_obs, &x_mis, n_mis, p, lvls_opt, &mut rng)?
                    }
                    ImputeMethod::Mlogit => {
                        impute_mlogit(&x_obs, &y_obs, n_obs, &x_mis, n_mis, p, lvls_opt, &mut rng)?
                    }
                    ImputeMethod::Poisson => {
                        impute_poisson(&x_obs, &y_obs, n_obs, &x_mis, n_mis, p, &mut rng)?
                    }
                    ImputeMethod::Truncreg { lower, upper } => impute_truncreg(
                        &x_obs, &y_obs, n_obs, &x_mis, n_mis, p, *lower, *upper, &mut rng,
                    )?,
                }
            };

            let mut sum = 0.0_f64;
            for (&r, &val) in t.mis_rows.iter().zip(draws.iter()) {
                if !val.is_finite() {
                    return Err(MiceError::NumericalError(format!(
                        "nonfinite draw for {}",
                        t.name
                    )));
                }
                ds.columns[t.col_idx][r] = val;
                sum += val;
            }
            let mean = sum / (n_mis as f64);
            let var = if n_mis > 1 {
                draws.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / ((n_mis - 1) as f64)
            } else {
                0.0
            };
            trace_means[t_idx].push(mean);
            trace_sds[t_idx].push(var.sqrt());

            // Keep passive variables in sync immediately after active column update
            evaluate_passives(&mut ds, passives)?;
        }
    }

    Ok((ds, trace_means, trace_sds))
}
