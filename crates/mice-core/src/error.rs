//! Error types for `mice-core`.

use std::fmt;

/// Error returned by imputation, estimation, parsing, or numerical routines.
#[derive(Debug, Clone, PartialEq)]
pub enum MiceError {
    /// Invalid user configuration or parameter value.
    InvalidInput(String),
    /// Dimension mismatch between matrices, vectors, or dataset columns.
    DimensionMismatch(String),
    /// Numerical failure such as singular matrix or non-finite value.
    NumericalError(String),
    /// Expression parsing or evaluation error for passive variables.
    ExpressionError(String),
    /// JSON or CSV parsing error.
    ParseError(String),
}

impl fmt::Display for MiceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MiceError::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            MiceError::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            MiceError::NumericalError(msg) => write!(f, "numerical error: {msg}"),
            MiceError::ExpressionError(msg) => write!(f, "expression error: {msg}"),
            MiceError::ParseError(msg) => write!(f, "parse error: {msg}"),
        }
    }
}

impl std::error::Error for MiceError {}

/// Convenience result alias for `mice-core`.
pub type Result<T> = std::result::Result<T, MiceError>;
