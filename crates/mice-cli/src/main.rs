//! Zero-dependency CLI for `mice-rs` (`mice`).

#![forbid(unsafe_code)]

use mice_core::json::JsonValue;
use mice_core::{
    impute_chained, impute_mvn, mi_estimate, mi_test_d1, mi_test_d2, mi_test_d3_from_stats,
    mi_test_d3_nested, pool_estimates, AnalysisModel, ChainedConfig, ColumnType, CompletedEstimate,
    Dataset, ImputeMethod, ImputeVarSpec, MiceError, MvnConfig, MvnPrior, PassiveVarSpec,
    PmmMatchType, PooledResult, Result,
};
use std::collections::BTreeMap;
use std::fs;
use std::process::ExitCode;

fn print_usage() {
    println!(
        "mice {} | Parallel MICE / Schafer MVN / Rubin Pooling Engine\n\
         \n\
         USAGE:\n\
           mice <SUBCOMMAND> --input <path.json> [--pretty]\n\
         \n\
         SUBCOMMANDS:\n\
           chained    Run `mi impute chained` (FCS/MICE) and optional `mi estimate` / `mi test`\n\
           mvn        Run `mi impute mvn` (Schafer EM + DA MCMC) and optional `mi estimate`\n\
           estimate   Pool completed-data estimates or fit+pool across imputed datasets\n\
           test       Run multivariate D1 / D2 / D3 Wald & LR pooling tests\n\
           patterns   Summarize missingness patterns and check monotonicity\n\
         \n\
         FLAGS:\n\
           --input <FILE>   Input JSON request path ('-' for stdin)\n\
           --pretty         Pretty-print JSON output\n\
           -h, --help       Show help\n\
           -V, --version    Show version",
        env!("CARGO_PKG_VERSION")
    );
}

fn read_input(path: &str) -> Result<String> {
    if path == "-" {
        use std::io::Read;
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| MiceError::InvalidInput(format!("failed reading stdin: {e}")))?;
        Ok(buf)
    } else {
        fs::read_to_string(path)
            .map_err(|e| MiceError::InvalidInput(format!("failed reading '{path}': {e}")))
    }
}

fn parse_col_type(s: &str, levels: Option<Vec<f64>>) -> Result<ColumnType> {
    match s {
        "continuous" | "cont" => Ok(ColumnType::Continuous),
        "binary" | "bin" => Ok(ColumnType::Binary),
        "ordinal" | "ord" => Ok(ColumnType::Ordinal(levels.unwrap_or_default())),
        "nominal" | "nom" => Ok(ColumnType::Nominal(levels.unwrap_or_default())),
        "count" => Ok(ColumnType::Count),
        other => Err(MiceError::InvalidInput(format!(
            "unknown column type '{other}'"
        ))),
    }
}

fn parse_dataset(obj: &BTreeMap<String, JsonValue>) -> Result<Dataset> {
    let names_arr = obj
        .get("names")
        .ok_or_else(|| MiceError::InvalidInput("dataset missing 'names'".to_string()))?
        .as_array()?;
    let mut names = Vec::with_capacity(names_arr.len());
    for v in names_arr {
        names.push(v.as_str()?.to_string());
    }

    let levels_map: BTreeMap<String, Vec<f64>> = match obj.get("levels") {
        Some(v) => {
            let m = v.as_object()?;
            let mut out = BTreeMap::new();
            for (k, arr) in m {
                let mut lvls = Vec::new();
                for item in arr.as_array()? {
                    lvls.push(item.as_f64()?);
                }
                out.insert(k.clone(), lvls);
            }
            out
        }
        None => BTreeMap::new(),
    };

    let types = match obj.get("types") {
        Some(v) => {
            let arr = v.as_array()?;
            let mut out = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                let cname = names.get(idx).cloned().unwrap_or_default();
                let lvls = levels_map.get(&cname).cloned();
                out.push(parse_col_type(item.as_str()?, lvls)?);
            }
            out
        }
        None => vec![ColumnType::Continuous; names.len()],
    };

    if let Some(csv) = obj.get("csv") {
        if obj.contains_key("columns") {
            return Err(MiceError::InvalidInput("choose csv or columns".into()));
        }
        return Dataset::from_csv(&read_input(csv.as_str()?)?, names, types);
    }
    let cols_val = obj
        .get("columns")
        .ok_or_else(|| MiceError::InvalidInput("dataset missing 'columns'".to_string()))?;
    let cols_obj = cols_val.as_object()?;
    let mut cols = Vec::with_capacity(names.len());
    for name in &names {
        let arr = cols_obj
            .get(name)
            .ok_or_else(|| MiceError::InvalidInput(format!("missing column '{name}'")))?
            .as_array()?;
        let mut col = Vec::with_capacity(arr.len());
        for item in arr {
            col.push(item.as_opt_f64()?);
        }
        cols.push(col);
    }

    Dataset::from_columns(names, types, cols)
}

fn dataset_to_json(ds: &Dataset) -> JsonValue {
    let mut root = BTreeMap::new();
    root.insert(
        "names".to_string(),
        JsonValue::Array(ds.names.iter().cloned().map(JsonValue::String).collect()),
    );
    let mut cols = BTreeMap::new();
    for (c, name) in ds.names.iter().enumerate() {
        let arr: Vec<JsonValue> = ds.columns[c]
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    JsonValue::Number(v)
                } else {
                    JsonValue::Null
                }
            })
            .collect();
        cols.insert(name.clone(), JsonValue::Array(arr));
    }
    root.insert("columns".to_string(), JsonValue::Object(cols));
    JsonValue::Object(root)
}

fn parse_analysis_model(obj: &BTreeMap<String, JsonValue>) -> Result<AnalysisModel> {
    let kind = obj
        .get("model")
        .ok_or_else(|| MiceError::InvalidInput("estimate missing 'model'".to_string()))?
        .as_str()?;
    if kind != "ols" && obj.contains_key("vce") {
        return Err(MiceError::InvalidInput("vce options require OLS".into()));
    }
    match kind {
        "mean" => {
            let variable = obj
                .get("variable")
                .ok_or_else(|| {
                    MiceError::InvalidInput("mean model missing 'variable'".to_string())
                })?
                .as_str()?
                .to_string();
            Ok(AnalysisModel::Mean { variable })
        }
        "ols" | "logit" | "poisson" | "ologit" => {
            let outcome = obj
                .get("outcome")
                .ok_or_else(|| MiceError::InvalidInput("model missing 'outcome'".to_string()))?
                .as_str()?
                .to_string();
            let pred_arr = obj
                .get("predictors")
                .ok_or_else(|| MiceError::InvalidInput("model missing 'predictors'".to_string()))?
                .as_array()?;
            let mut predictors = Vec::with_capacity(pred_arr.len());
            for v in pred_arr {
                predictors.push(v.as_str()?.to_string());
            }
            Ok(match kind {
                "ols" if obj.contains_key("vce") => {
                    use mice_core::Covariance;
                    let required = |key: &str| {
                        obj.get(key)
                            .ok_or_else(|| MiceError::InvalidInput(format!("missing {key}")))
                    };
                    let covariance = match required("vce")?.as_str()? {
                        v @ ("hc0" | "hc1" | "hc2" | "hc3") => {
                            Covariance::Hc(v.as_bytes()[2] - b'0')
                        }
                        v @ ("crv1" | "crv2" | "crv3") => Covariance::Cluster(
                            required("cluster")?.as_str()?.into(),
                            v.as_bytes()[3] - b'0',
                        ),
                        "hac" => Covariance::Hac(required("lags")?.as_usize()?),
                        "bootstrap" => Covariance::Bootstrap(
                            required("reps")?.as_usize()?,
                            required("seed")?.as_u64()?,
                        ),
                        v => return Err(MiceError::InvalidInput(format!("unknown vce {v}"))),
                    };
                    AnalysisModel::RobustOls {
                        outcome,
                        predictors,
                        covariance,
                    }
                }
                "ols" => AnalysisModel::Ols {
                    outcome,
                    predictors,
                },
                "logit" => AnalysisModel::Logit {
                    outcome,
                    predictors,
                },
                "poisson" => AnalysisModel::Poisson {
                    outcome,
                    predictors,
                },
                _ => AnalysisModel::Ologit {
                    outcome,
                    predictors,
                },
            })
        }
        other => Err(MiceError::InvalidInput(format!(
            "unsupported analysis model '{other}'"
        ))),
    }
}

fn pooled_to_json(pooled: &PooledResult) -> JsonValue {
    let mut root = BTreeMap::new();
    root.insert("m".to_string(), JsonValue::Number(pooled.m as f64));
    root.insert("alpha".to_string(), JsonValue::Number(pooled.alpha));
    root.insert("avg_rvi".to_string(), JsonValue::Number(pooled.avg_rvi));
    root.insert(
        "largest_fmi".to_string(),
        JsonValue::Number(pooled.largest_fmi),
    );
    root.insert(
        "df_complete".to_string(),
        match pooled.df_complete {
            Some(df) => JsonValue::Number(df),
            None => JsonValue::Null,
        },
    );

    let rows: Vec<JsonValue> = pooled
        .params
        .iter()
        .map(|p| {
            let mut m = BTreeMap::new();
            m.insert("name".to_string(), JsonValue::String(p.name.clone()));
            m.insert("estimate".to_string(), JsonValue::Number(p.estimate));
            m.insert("std_error".to_string(), JsonValue::Number(p.std_error));
            m.insert("within_var".to_string(), JsonValue::Number(p.within_var));
            m.insert("between_var".to_string(), JsonValue::Number(p.between_var));
            m.insert("total_var".to_string(), JsonValue::Number(p.total_var));
            m.insert("t_stat".to_string(), JsonValue::Number(p.t_stat));
            m.insert(
                "df".to_string(),
                if p.df.is_finite() {
                    JsonValue::Number(p.df)
                } else {
                    JsonValue::Null
                },
            );
            m.insert(
                "df_rubin".to_string(),
                if p.df_rubin.is_finite() {
                    JsonValue::Number(p.df_rubin)
                } else {
                    JsonValue::Null
                },
            );
            m.insert("p_value".to_string(), JsonValue::Number(p.p_value));
            m.insert("ci_low".to_string(), JsonValue::Number(p.ci_low));
            m.insert("ci_high".to_string(), JsonValue::Number(p.ci_high));
            m.insert(
                "rvi".to_string(),
                if p.rvi.is_finite() {
                    JsonValue::Number(p.rvi)
                } else {
                    JsonValue::Null
                },
            );
            m.insert("fmi".to_string(), JsonValue::Number(p.fmi));
            m.insert("re".to_string(), JsonValue::Number(p.re));
            JsonValue::Object(m)
        })
        .collect();
    root.insert("params".to_string(), JsonValue::Array(rows));
    root.insert(
        "within_cov".to_string(),
        JsonValue::Array(
            pooled
                .within_cov
                .iter()
                .copied()
                .map(JsonValue::Number)
                .collect(),
        ),
    );
    root.insert(
        "between_cov".to_string(),
        JsonValue::Array(
            pooled
                .between_cov
                .iter()
                .copied()
                .map(JsonValue::Number)
                .collect(),
        ),
    );
    root.insert(
        "total_cov".to_string(),
        JsonValue::Array(
            pooled
                .total_cov
                .iter()
                .copied()
                .map(JsonValue::Number)
                .collect(),
        ),
    );
    JsonValue::Object(root)
}

fn multitest_to_json(res: &mice_core::MultiTestResult) -> JsonValue {
    let mut m = BTreeMap::new();
    let kind_str = match res.kind {
        mice_core::MultiTestKind::D1 => "D1",
        mice_core::MultiTestKind::D2 => "D2",
        mice_core::MultiTestKind::D3 => "D3",
    };
    m.insert("kind".to_string(), JsonValue::String(kind_str.to_string()));
    m.insert("f_stat".to_string(), JsonValue::Number(res.f_stat));
    m.insert("df1".to_string(), JsonValue::Number(res.df1));
    m.insert(
        "df2".to_string(),
        if res.df2.is_finite() {
            JsonValue::Number(res.df2)
        } else {
            JsonValue::Null
        },
    );
    m.insert("p_value".to_string(), JsonValue::Number(res.p_value));
    m.insert("r_stat".to_string(), JsonValue::Number(res.r_stat));
    m.insert("fmi".to_string(), JsonValue::Number(res.fmi));
    JsonValue::Object(m)
}

fn maybe_run_tests(
    req: &BTreeMap<String, JsonValue>,
    pooled: &PooledResult,
    estimates: Option<&[CompletedEstimate]>,
    imputations: Option<&[Dataset]>,
) -> Result<Option<JsonValue>> {
    let Some(test_val) = req.get("test") else {
        return Ok(None);
    };
    let test_obj = test_val.as_object()?;
    let mut out = BTreeMap::new();
    if let (Some(c_val), Some(k_val)) = (test_obj.get("contrast"), test_obj.get("k")) {
        let k = k_val.as_usize()?;
        let c_arr = c_val.as_array()?;
        let mut contrast = Vec::with_capacity(c_arr.len());
        for v in c_arr {
            contrast.push(v.as_f64()?);
        }
        let h0: Option<Vec<f64>> = match test_obj.get("h0") {
            Some(hv) => {
                let arr = hv.as_array()?;
                let mut vec = Vec::with_capacity(arr.len());
                for item in arr {
                    vec.push(item.as_f64()?);
                }
                Some(vec)
            }
            None => None,
        };
        let d1 = mi_test_d1(pooled, &contrast, k, h0.as_deref())?;
        out.insert("d1".to_string(), multitest_to_json(&d1));
        if let Some(ests) = estimates {
            let d2 = mi_test_d2(ests, &contrast, k, h0.as_deref())?;
            out.insert("d2".to_string(), multitest_to_json(&d2));
        }
    }
    if let (Some(d3_val), Some(imps)) = (test_obj.get("d3_nested"), imputations) {
        let d3_obj = d3_val.as_object()?;
        let outcome = d3_obj
            .get("outcome")
            .ok_or_else(|| MiceError::InvalidInput("d3_nested missing 'outcome'".to_string()))?
            .as_str()?;
        let model = d3_obj
            .get("model")
            .ok_or_else(|| MiceError::InvalidInput("d3_nested missing 'model'".to_string()))?
            .as_str()?;
        let full_arr = d3_obj
            .get("full_predictors")
            .ok_or_else(|| {
                MiceError::InvalidInput("d3_nested missing 'full_predictors'".to_string())
            })?
            .as_array()?;
        let red_arr = d3_obj
            .get("reduced_predictors")
            .ok_or_else(|| {
                MiceError::InvalidInput("d3_nested missing 'reduced_predictors'".to_string())
            })?
            .as_array()?;
        let mut full_preds = Vec::with_capacity(full_arr.len());
        for v in full_arr {
            full_preds.push(v.as_str()?.to_string());
        }
        let mut red_preds = Vec::with_capacity(red_arr.len());
        for v in red_arr {
            red_preds.push(v.as_str()?.to_string());
        }
        let d3 = mi_test_d3_nested(imps, outcome, &full_preds, &red_preds, model)?;
        out.insert("d3".to_string(), multitest_to_json(&d3));
    }
    Ok(Some(JsonValue::Object(out)))
}

fn cmd_chained(req: &BTreeMap<String, JsonValue>) -> Result<JsonValue> {
    let ds_obj = req
        .get("dataset")
        .ok_or_else(|| MiceError::InvalidInput("request missing 'dataset'".to_string()))?
        .as_object()?;
    let ds = parse_dataset(ds_obj)?;

    let m = match req.get("m") {
        Some(v) => v.as_usize()?,
        None => 5,
    };
    let burn_in = match req.get("burn_in") {
        Some(v) => v.as_usize()?,
        None => 10,
    };
    let seed = match req.get("seed") {
        Some(v) => v.as_u64()?,
        None => 42,
    };
    let threads = match req.get("threads") {
        Some(JsonValue::Null) | None => None,
        Some(v) => Some(v.as_usize()?),
    };
    let sort_by_missingness = match req.get("sort_by_missingness") {
        Some(v) => v.as_bool()?,
        None => true,
    };

    let specs_arr = req
        .get("specs")
        .ok_or_else(|| MiceError::InvalidInput("chained missing 'specs'".to_string()))?
        .as_array()?;
    let mut specs = Vec::with_capacity(specs_arr.len());
    for item in specs_arr {
        let obj = item.as_object()?;
        let target = obj
            .get("target")
            .ok_or_else(|| MiceError::InvalidInput("spec missing 'target'".to_string()))?
            .as_str()?
            .to_string();
        let method_str = obj
            .get("method")
            .ok_or_else(|| MiceError::InvalidInput("spec missing 'method'".to_string()))?
            .as_str()?;
        let method = match method_str {
            "pmm" => {
                let k_donors = match obj.get("k_donors") {
                    Some(v) => v.as_usize()?,
                    None => 5,
                };
                let match_type = match obj.get("match_type") {
                    Some(v) => match v.as_usize()? {
                        0 => PmmMatchType::Type0,
                        1 => PmmMatchType::Type1,
                        2 => PmmMatchType::Type2,
                        other => {
                            return Err(MiceError::InvalidInput(format!(
                                "invalid PMM match_type {other}"
                            )))
                        }
                    },
                    None => PmmMatchType::Type1,
                };
                let use_kdtree = match obj.get("use_kdtree") {
                    Some(v) => v.as_bool()?,
                    None => false,
                };
                ImputeMethod::Pmm {
                    k_donors,
                    match_type,
                    use_kdtree,
                }
            }
            "regress" => ImputeMethod::Regress,
            "logit" => ImputeMethod::Logit,
            "ologit" => ImputeMethod::Ologit,
            "mlogit" => ImputeMethod::Mlogit,
            "poisson" => ImputeMethod::Poisson,
            "truncreg" => {
                let lower = match obj.get("lower") {
                    Some(JsonValue::Null) | None => f64::NEG_INFINITY,
                    Some(v) => v.as_f64()?,
                };
                let upper = match obj.get("upper") {
                    Some(JsonValue::Null) | None => f64::INFINITY,
                    Some(v) => v.as_f64()?,
                };
                ImputeMethod::Truncreg { lower, upper }
            }
            other => {
                return Err(MiceError::InvalidInput(format!(
                    "unsupported imputation method '{other}'"
                )))
            }
        };
        let predictors = match obj.get("predictors") {
            Some(JsonValue::Null) | None => None,
            Some(v) => {
                let arr = v.as_array()?;
                let mut preds = Vec::with_capacity(arr.len());
                for p in arr {
                    preds.push(p.as_str()?.to_string());
                }
                Some(preds)
            }
        };
        specs.push(ImputeVarSpec {
            target,
            method,
            predictors,
        });
    }

    let mut passive = Vec::new();
    if let Some(p_val) = req.get("passive") {
        for item in p_val.as_array()? {
            let obj = item.as_object()?;
            let name = obj
                .get("name")
                .ok_or_else(|| MiceError::InvalidInput("passive missing 'name'".to_string()))?
                .as_str()?
                .to_string();
            let expr = obj
                .get("expr")
                .ok_or_else(|| MiceError::InvalidInput("passive missing 'expr'".to_string()))?
                .as_str()?
                .to_string();
            let col_type = match obj.get("type") {
                Some(v) => parse_col_type(v.as_str()?, None)?,
                None => ColumnType::Continuous,
            };
            passive.push(PassiveVarSpec {
                name,
                expr,
                col_type,
            });
        }
    }

    let cfg = ChainedConfig {
        m,
        burn_in,
        seed,
        threads,
        specs,
        passive,
        sort_by_missingness,
    };
    let res = impute_chained(&ds, &cfg)?;

    let mut out = BTreeMap::new();
    out.insert("m".to_string(), JsonValue::Number(m as f64));
    out.insert("burn_in".to_string(), JsonValue::Number(burn_in as f64));
    out.insert(
        "threads_used".to_string(),
        JsonValue::Number(res.threads_used as f64),
    );
    out.insert(
        "visit_order".to_string(),
        JsonValue::Array(
            res.visit_order
                .iter()
                .cloned()
                .map(JsonValue::String)
                .collect(),
        ),
    );
    let traces_json: Vec<JsonValue> = res
        .traces
        .iter()
        .map(|tr| {
            let mut m_tr = BTreeMap::new();
            m_tr.insert(
                "variable".to_string(),
                JsonValue::String(tr.variable.clone()),
            );
            m_tr.insert(
                "rhat".to_string(),
                match tr.rhat {
                    Some(r) => JsonValue::Number(r),
                    None => JsonValue::Null,
                },
            );
            let final_means: Vec<JsonValue> = tr
                .chain_means
                .iter()
                .filter_map(|c| c.last().copied().map(JsonValue::Number))
                .collect();
            let final_sds: Vec<JsonValue> = tr
                .chain_sds
                .iter()
                .filter_map(|c| c.last().copied().map(JsonValue::Number))
                .collect();
            m_tr.insert(
                "final_chain_means".to_string(),
                JsonValue::Array(final_means),
            );
            m_tr.insert("final_chain_sds".to_string(), JsonValue::Array(final_sds));
            JsonValue::Object(m_tr)
        })
        .collect();
    out.insert("traces".to_string(), JsonValue::Array(traces_json));

    if req
        .get("include_imputations")
        .map(|v| v.as_bool())
        .transpose()?
        .unwrap_or(false)
    {
        out.insert(
            "imputations".to_string(),
            JsonValue::Array(res.imputations.iter().map(dataset_to_json).collect()),
        );
    }

    if let Some(est_val) = req.get("estimate") {
        let est_obj = est_val.as_object()?;
        let model = parse_analysis_model(est_obj)?;
        let alpha = match est_obj.get("alpha") {
            Some(v) => v.as_f64()?,
            None => 0.05,
        };
        let (pooled, ests) = mi_estimate(&res.imputations, &model, alpha, threads)?;
        out.insert("estimate".to_string(), pooled_to_json(&pooled));
        if let Some(tests) = maybe_run_tests(req, &pooled, Some(&ests), Some(&res.imputations))? {
            out.insert("tests".to_string(), tests);
        }
    }

    Ok(JsonValue::Object(out))
}

fn cmd_mvn(req: &BTreeMap<String, JsonValue>) -> Result<JsonValue> {
    let ds_obj = req
        .get("dataset")
        .ok_or_else(|| MiceError::InvalidInput("request missing 'dataset'".to_string()))?
        .as_object()?;
    let ds = parse_dataset(ds_obj)?;

    let variables = match req.get("variables") {
        Some(JsonValue::Null) | None => None,
        Some(v) => {
            let arr = v.as_array()?;
            let mut vars = Vec::with_capacity(arr.len());
            for item in arr {
                vars.push(item.as_str()?.to_string());
            }
            Some(vars)
        }
    };
    let m = match req.get("m") {
        Some(v) => v.as_usize()?,
        None => 5,
    };
    let burn_in = match req.get("burn_in") {
        Some(v) => v.as_usize()?,
        None => 100,
    };
    let burn_between = match req.get("burn_between") {
        Some(v) => v.as_usize()?,
        None => 0,
    };
    let seed = match req.get("seed") {
        Some(v) => v.as_u64()?,
        None => 42,
    };
    let prior = match req.get("prior") {
        Some(v) => match v.as_str()? {
            "jeffreys" => MvnPrior::Jeffreys,
            "uniform" => MvnPrior::Uniform,
            "ridge" => {
                let df = match req.get("ridge_df") {
                    Some(dv) => dv.as_f64()?,
                    None => 1.0,
                };
                MvnPrior::Ridge(df)
            }
            other => {
                return Err(MiceError::InvalidInput(format!(
                    "unknown MVN prior '{other}'"
                )))
            }
        },
        None => MvnPrior::Jeffreys,
    };
    let em_max_iter = match req.get("em_max_iter") {
        Some(v) => v.as_usize()?,
        None => 500,
    };
    let em_tol = match req.get("em_tol") {
        Some(v) => v.as_f64()?,
        None => 1e-8,
    };
    let threads = match req.get("threads") {
        Some(JsonValue::Null) | None => None,
        Some(v) => Some(v.as_usize()?),
    };

    let cfg = MvnConfig {
        variables,
        m,
        burn_in,
        burn_between,
        seed,
        prior,
        em_max_iter,
        em_tol,
        threads,
    };
    let res = impute_mvn(&ds, &cfg)?;

    let mut out = BTreeMap::new();
    out.insert("m".to_string(), JsonValue::Number(m as f64));
    out.insert(
        "threads_used".to_string(),
        JsonValue::Number(res.threads_used as f64),
    );
    let mut em_obj = BTreeMap::new();
    em_obj.insert(
        "variables".to_string(),
        JsonValue::Array(
            res.em
                .variables
                .iter()
                .cloned()
                .map(JsonValue::String)
                .collect(),
        ),
    );
    em_obj.insert(
        "mu".to_string(),
        JsonValue::Array(res.em.mu.iter().copied().map(JsonValue::Number).collect()),
    );
    em_obj.insert(
        "sigma".to_string(),
        JsonValue::Array(
            res.em
                .sigma
                .iter()
                .copied()
                .map(JsonValue::Number)
                .collect(),
        ),
    );
    em_obj.insert(
        "iterations".to_string(),
        JsonValue::Number(res.em.iterations as f64),
    );
    em_obj.insert("converged".to_string(), JsonValue::Bool(res.em.converged));
    out.insert("em".to_string(), JsonValue::Object(em_obj));

    let mut diag_obj = BTreeMap::new();
    diag_obj.insert(
        "rhat_means".to_string(),
        JsonValue::Array(
            res.diagnostics
                .rhat_means
                .iter()
                .map(|r| match r {
                    Some(v) => JsonValue::Number(*v),
                    None => JsonValue::Null,
                })
                .collect(),
        ),
    );
    diag_obj.insert(
        "rhat_vars".to_string(),
        JsonValue::Array(
            res.diagnostics
                .rhat_vars
                .iter()
                .map(|r| match r {
                    Some(v) => JsonValue::Number(*v),
                    None => JsonValue::Null,
                })
                .collect(),
        ),
    );
    diag_obj.insert(
        "acf_means".to_string(),
        JsonValue::Array(
            res.diagnostics
                .acf_means
                .iter()
                .map(|row| JsonValue::Array(row.iter().copied().map(JsonValue::Number).collect()))
                .collect(),
        ),
    );
    out.insert("diagnostics".to_string(), JsonValue::Object(diag_obj));

    if req
        .get("include_imputations")
        .map(|v| v.as_bool())
        .transpose()?
        .unwrap_or(false)
    {
        out.insert(
            "imputations".to_string(),
            JsonValue::Array(res.imputations.iter().map(dataset_to_json).collect()),
        );
    }

    if let Some(est_val) = req.get("estimate") {
        let est_obj = est_val.as_object()?;
        let model = parse_analysis_model(est_obj)?;
        let alpha = match est_obj.get("alpha") {
            Some(v) => v.as_f64()?,
            None => 0.05,
        };
        let (pooled, ests) = mi_estimate(&res.imputations, &model, alpha, threads)?;
        out.insert("estimate".to_string(), pooled_to_json(&pooled));
        if let Some(tests) = maybe_run_tests(req, &pooled, Some(&ests), Some(&res.imputations))? {
            out.insert("tests".to_string(), tests);
        }
    }

    Ok(JsonValue::Object(out))
}

fn parse_completed_estimates(arr: &[JsonValue]) -> Result<Vec<CompletedEstimate>> {
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let obj = item.as_object()?;
        let beta_arr = obj
            .get("beta")
            .ok_or_else(|| MiceError::InvalidInput("estimate missing 'beta'".to_string()))?
            .as_array()?;
        let mut beta = Vec::with_capacity(beta_arr.len());
        for v in beta_arr {
            beta.push(v.as_f64()?);
        }
        let p = beta.len();
        let names = match obj.get("names") {
            Some(nv) => {
                let narr = nv.as_array()?;
                let mut res = Vec::with_capacity(narr.len());
                for item in narr {
                    res.push(item.as_str()?.to_string());
                }
                res
            }
            None => (0..p).map(|i| format!("b{i}")).collect(),
        };
        let vce_arr = obj
            .get("vce")
            .ok_or_else(|| MiceError::InvalidInput("estimate missing 'vce'".to_string()))?
            .as_array()?;
        let mut vce = Vec::with_capacity(vce_arr.len());
        for v in vce_arr {
            vce.push(v.as_f64()?);
        }
        let df_complete = match obj.get("df_complete") {
            Some(JsonValue::Null) | None => None,
            Some(v) => Some(v.as_f64()?),
        };
        out.push(CompletedEstimate {
            names,
            beta,
            vce,
            df_complete,
        });
    }
    Ok(out)
}

fn cmd_estimate(req: &BTreeMap<String, JsonValue>) -> Result<JsonValue> {
    let alpha = match req.get("alpha") {
        Some(v) => v.as_f64()?,
        None => 0.05,
    };
    let (pooled, ests, imps_opt) = if let Some(ests_val) = req.get("estimates") {
        let ests = parse_completed_estimates(ests_val.as_array()?)?;
        let pooled = pool_estimates(&ests, alpha)?;
        (pooled, ests, None)
    } else if let Some(imps_val) = req.get("imputations") {
        let imps_arr = imps_val.as_array()?;
        let mut imps = Vec::with_capacity(imps_arr.len());
        for item in imps_arr {
            imps.push(parse_dataset(item.as_object()?)?);
        }
        let model = parse_analysis_model(req)?;
        let (pooled, ests) = mi_estimate(&imps, &model, alpha, None)?;
        (pooled, ests, Some(imps))
    } else {
        return Err(MiceError::InvalidInput(
            "estimate requires either 'estimates' or 'imputations'".to_string(),
        ));
    };

    let mut out = BTreeMap::new();
    out.insert("estimate".to_string(), pooled_to_json(&pooled));
    if let Some(tests) = maybe_run_tests(req, &pooled, Some(&ests), imps_opt.as_deref())? {
        out.insert("tests".to_string(), tests);
    }
    Ok(JsonValue::Object(out))
}

fn cmd_test(req: &BTreeMap<String, JsonValue>) -> Result<JsonValue> {
    let alpha = match req.get("alpha") {
        Some(v) => v.as_f64()?,
        None => 0.05,
    };
    let mut out = BTreeMap::new();

    if let Some(ests_val) = req.get("estimates") {
        let ests = parse_completed_estimates(ests_val.as_array()?)?;
        let pooled = pool_estimates(&ests, alpha)?;
        let k = req
            .get("k")
            .ok_or_else(|| MiceError::InvalidInput("test missing 'k'".to_string()))?
            .as_usize()?;
        let c_arr = req
            .get("contrast")
            .ok_or_else(|| MiceError::InvalidInput("test missing 'contrast'".to_string()))?
            .as_array()?;
        let mut contrast = Vec::with_capacity(c_arr.len());
        for v in c_arr {
            contrast.push(v.as_f64()?);
        }
        let h0: Option<Vec<f64>> = match req.get("h0") {
            Some(hv) => {
                let arr = hv.as_array()?;
                let mut vec = Vec::with_capacity(arr.len());
                for item in arr {
                    vec.push(item.as_f64()?);
                }
                Some(vec)
            }
            None => None,
        };
        let d1 = mi_test_d1(&pooled, &contrast, k, h0.as_deref())?;
        let d2 = mi_test_d2(&ests, &contrast, k, h0.as_deref())?;
        out.insert("d1".to_string(), multitest_to_json(&d1));
        out.insert("d2".to_string(), multitest_to_json(&d2));
    }

    if let Some(d3_val) = req.get("d3_stats") {
        let obj = d3_val.as_object()?;
        let m = obj
            .get("m")
            .ok_or_else(|| MiceError::InvalidInput("d3_stats missing 'm'".to_string()))?
            .as_usize()?;
        let k = obj
            .get("k")
            .ok_or_else(|| MiceError::InvalidInput("d3_stats missing 'k'".to_string()))?
            .as_usize()?;
        let d_l_bar = obj
            .get("d_l_bar")
            .ok_or_else(|| MiceError::InvalidInput("d3_stats missing 'd_l_bar'".to_string()))?
            .as_f64()?;
        let d_l_tilde = obj
            .get("d_l_tilde")
            .ok_or_else(|| MiceError::InvalidInput("d3_stats missing 'd_l_tilde'".to_string()))?
            .as_f64()?;
        let d3 = mi_test_d3_from_stats(m, k, d_l_bar, d_l_tilde)?;
        out.insert("d3".to_string(), multitest_to_json(&d3));
    }

    Ok(JsonValue::Object(out))
}

fn cmd_patterns(req: &BTreeMap<String, JsonValue>) -> Result<JsonValue> {
    let ds_obj = req
        .get("dataset")
        .ok_or_else(|| MiceError::InvalidInput("request missing 'dataset'".to_string()))?
        .as_object()?;
    let ds = parse_dataset(ds_obj)?;
    let sum = ds.summarize_missingness();
    let mut out = BTreeMap::new();
    out.insert("n_rows".to_string(), JsonValue::Number(sum.n_rows as f64));
    out.insert(
        "complete_rows".to_string(),
        JsonValue::Number(sum.complete_rows as f64),
    );
    out.insert("is_monotone".to_string(), JsonValue::Bool(sum.is_monotone));
    out.insert(
        "missing_counts".to_string(),
        JsonValue::Array(
            sum.missing_counts
                .iter()
                .map(|&c| JsonValue::Number(c as f64))
                .collect(),
        ),
    );
    out.insert(
        "missing_pct".to_string(),
        JsonValue::Array(
            sum.missing_pct
                .iter()
                .copied()
                .map(JsonValue::Number)
                .collect(),
        ),
    );
    let pats: Vec<JsonValue> = sum
        .patterns
        .iter()
        .map(|p| {
            let mut m = BTreeMap::new();
            m.insert(
                "missing_cols".to_string(),
                JsonValue::Array(
                    p.missing_cols
                        .iter()
                        .copied()
                        .map(JsonValue::Bool)
                        .collect(),
                ),
            );
            m.insert("count".to_string(), JsonValue::Number(p.rows.len() as f64));
            JsonValue::Object(m)
        })
        .collect();
    out.insert("patterns".to_string(), JsonValue::Array(pats));
    Ok(JsonValue::Object(out))
}

fn run_cli() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Err(MiceError::InvalidInput("missing subcommand".to_string()));
    }
    let sub = args[1].as_str();
    if matches!(sub, "-h" | "--help") {
        print_usage();
        return Ok(());
    }
    if matches!(sub, "-V" | "--version") {
        println!("mice {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    let mut input_path: Option<String> = None;
    let mut pretty = false;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => {
                i += 1;
                if i >= args.len() {
                    return Err(MiceError::InvalidInput(
                        "--input requires a file path".to_string(),
                    ));
                }
                input_path = Some(args[i].clone());
            }
            "--pretty" => pretty = true,
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other => {
                return Err(MiceError::InvalidInput(format!("unknown flag '{other}'")));
            }
        }
        i += 1;
    }

    let path = input_path.ok_or_else(|| {
        MiceError::InvalidInput("missing required --input <path> argument".to_string())
    })?;
    let raw = read_input(&path)?;
    let parsed = JsonValue::parse(&raw)?;
    let req = parsed.as_object()?;

    let resp = match sub {
        "chained" => cmd_chained(req)?,
        "mvn" => cmd_mvn(req)?,
        "estimate" => cmd_estimate(req)?,
        "test" => cmd_test(req)?,
        "patterns" => cmd_patterns(req)?,
        other => {
            return Err(MiceError::InvalidInput(format!(
                "unknown subcommand '{other}'"
            )))
        }
    };

    if pretty {
        println!("{}", resp.to_pretty_string());
    } else {
        println!("{}", resp.to_json_string());
    }
    Ok(())
}

fn main() -> ExitCode {
    match run_cli() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Error: {err}");
            ExitCode::FAILURE
        }
    }
}
