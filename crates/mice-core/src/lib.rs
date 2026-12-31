//! Pure `std` Rust multiple imputation and pooling engine (`mice-core`).
//!
//! Implements:
//! - `mi impute chained` (FCS / MICE) parallelized across `m` chains via `std::thread::scope`
//!   with `pmm` (Bayesian regression draw + Type 0/1/2 matching + k-NN k-d tree / sorted donor pool),
//!   `regress`, `logit`, `ologit`, `mlogit`, `poisson`, `truncreg`, arbitrary missingness patterns,
//!   passive derived variables, and per-cycle convergence trace diagnostics (`mean`, `sd`, `Rhat`).
//! - Schafer (1997) `mi impute mvn` (EM starting values via sweep operator + Data Augmentation
//!   MCMC I-step / P-step with Inverse-Wishart & MVN draws, `Rhat` & lag-`k` ACF diagnostics).
//! - `mi estimate` & `mi test`: Rubin (1987) pooling (`W`, `B`, `T`), Barnard-Rubin (1999)
//!   small-sample degrees of freedom, FMI, RVI, RE, and Li-Meng-Raghunathan-Rubin (`D1`, `D2`, `D3`)
//!   multivariate Wald and likelihood-ratio tests.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod chained;
pub mod covariance;
pub mod data;
pub mod dist;
pub mod error;
pub mod estimate;
pub mod expr;
pub mod json;
pub mod linalg;
pub mod models;
pub mod mvn;
pub mod rng;

pub use chained::{
    gelman_rubin_rhat, impute_chained, ChainedConfig, ChainedResult, ImputeMethod, ImputeVarSpec,
    PassiveVarSpec, VariableTrace,
};
pub use covariance::Covariance;
pub use data::{ColumnType, Dataset, MissingPattern, MissingnessSummary};
pub use error::{MiceError, Result};
pub use estimate::{
    fit_completed_model, mi_estimate, mi_test_d1, mi_test_d2, mi_test_d3_from_stats,
    mi_test_d3_nested, pool_estimates, AnalysisModel, CompletedEstimate, MultiTestKind,
    MultiTestResult, PooledParam, PooledResult,
};
pub use expr::Expr;
pub use json::JsonValue;
pub use models::{
    fit_logit, fit_mlogit, fit_ologit, fit_ols, fit_poisson, fit_truncreg, impute_logit,
    impute_mlogit, impute_ologit, impute_pmm, impute_poisson, impute_regress, impute_truncreg,
    GlmFit, KdTree, OlsFit, PmmMatchType,
};
pub use mvn::{
    compute_acf, impute_mvn, mvn_em, EmResult, MvnConfig, MvnDiagnostics, MvnPrior, MvnResult,
};
pub use rng::{derive_chain_seed, Rng};
