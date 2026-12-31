//! Tabular dataset representation and arbitrary missingness-pattern diagnostics.

use crate::error::{MiceError, Result};
use std::collections::{BTreeMap, HashMap};

/// Variable measurement type.
#[derive(Debug, Clone, PartialEq)]
pub enum ColumnType {
    /// Continuous numeric variable.
    Continuous,
    /// Binary variable encoded as `{0.0, 1.0}`.
    Binary,
    /// Ordered categorical variable with sorted unique levels.
    Ordinal(Vec<f64>),
    /// Unordered nominal categorical variable with sorted unique levels (first is base).
    Nominal(Vec<f64>),
    /// Non-negative integer count variable.
    Count,
}

/// Column-major dataset with explicit missingness masks.
#[derive(Debug, Clone, PartialEq)]
pub struct Dataset {
    /// Ordered column names.
    pub names: Vec<String>,
    /// Column measurement types.
    pub types: Vec<ColumnType>,
    /// Column-major values `[col][row]`. Missing entries store `f64::NAN` prior to imputation.
    pub columns: Vec<Vec<f64>>,
    /// Original missingness mask `[col][row]` (`true` = originally missing).
    pub missing: Vec<Vec<bool>>,
    /// Number of observations.
    pub n_rows: usize,
    /// Number of columns.
    pub n_cols: usize,
    /// Name -> column index lookup.
    name_index: HashMap<String, usize>,
}

/// Summary of an individual missingness pattern.
#[derive(Debug, Clone, PartialEq)]
pub struct MissingPattern {
    /// Bitmask/boolean indicator per column (`true` = missing in this pattern).
    pub missing_cols: Vec<bool>,
    /// Row indices belonging to this missingness pattern.
    pub rows: Vec<usize>,
}

/// Full missingness pattern summary (`misstable patterns`).
#[derive(Debug, Clone, PartialEq)]
pub struct MissingnessSummary {
    /// Total observations.
    pub n_rows: usize,
    /// Complete observations (zero missing variables).
    pub complete_rows: usize,
    /// Missing count per column.
    pub missing_counts: Vec<usize>,
    /// Missing percentage per column.
    pub missing_pct: Vec<f64>,
    /// Distinct missingness patterns sorted by frequency descending.
    pub patterns: Vec<MissingPattern>,
    /// Whether the missingness pattern is monotone after ordering columns by missing count.
    pub is_monotone: bool,
}

impl Dataset {
    /// Select numeric columns from a comma-delimited table with a header.
    /// Supports quoted numeric fields, CRLF, blank cells and Stata missing codes.
    pub fn from_csv(text: &str, names: Vec<String>, types: Vec<ColumnType>) -> Result<Self> {
        fn fields<'a>(line: &'a str, row: &mut Vec<&'a str>) -> Result<()> {
            row.clear();
            if !line.as_bytes().contains(&b'"') {
                row.extend(line.split(','));
                return Ok(());
            }
            let mut start = 0;
            let mut quoted = false;
            for (i, b) in line.bytes().enumerate() {
                if b == b'"' {
                    quoted = !quoted;
                }
                if b == b',' && !quoted {
                    row.push(line[start..i].trim().trim_matches('"'));
                    start = i + 1;
                }
            }
            if quoted {
                return Err(MiceError::InvalidInput("unterminated CSV quote".into()));
            }
            row.push(line[start..].trim().trim_matches('"'));
            Ok(())
        }
        let mut lines = text.trim_start_matches('\u{feff}').lines();
        let mut header = Vec::new();
        fields(lines.next().unwrap_or_default(), &mut header)?;
        let mut index = HashMap::new();
        for (i, &name) in header.iter().enumerate() {
            let name = name.trim();
            if name.is_empty() || index.insert(name, i).is_some() {
                return Err(MiceError::InvalidInput(format!(
                    "empty or duplicate CSV header '{name}'"
                )));
            }
        }
        let indices = names
            .iter()
            .map(|s| {
                index
                    .get(s.as_str())
                    .copied()
                    .ok_or_else(|| MiceError::InvalidInput(format!("missing CSV column '{s}'")))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut cols = vec![Vec::new(); names.len()];
        let mut row = Vec::with_capacity(header.len());
        for (r, line) in lines.enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            fields(line, &mut row)?;
            if row.len() != header.len() {
                return Err(MiceError::DimensionMismatch(format!(
                    "CSV row {} has {} fields, expected {}",
                    r + 2,
                    row.len(),
                    header.len()
                )));
            }
            for (j, &i) in indices.iter().enumerate() {
                let v = row[i].trim();
                let missing = matches!(v, "" | "." | "?")
                    || ["na", "n/a", "nan", "null"]
                        .iter()
                        .any(|s| v.eq_ignore_ascii_case(s))
                    || (v.len() == 2 && v.starts_with('.') && v.as_bytes()[1].is_ascii_lowercase());
                cols[j].push(if missing {
                    None
                } else {
                    Some(
                        v.parse::<f64>()
                            .ok()
                            .filter(|x| x.is_finite())
                            .ok_or_else(|| {
                                MiceError::InvalidInput(format!(
                                    "invalid number at CSV row {}, column '{}'",
                                    r + 2,
                                    names[j]
                                ))
                            })?,
                    )
                });
            }
        }
        Self::from_columns(names, types, cols)
    }

    /// Build a `Dataset` from column names, types, and column-major `Option<f64>` vectors.
    pub fn from_columns(
        names: Vec<String>,
        types: Vec<ColumnType>,
        cols: Vec<Vec<Option<f64>>>,
    ) -> Result<Self> {
        let n_cols = names.len();
        if n_cols == 0 {
            return Err(MiceError::InvalidInput(
                "dataset must have at least one column".to_string(),
            ));
        }
        if types.len() != n_cols || cols.len() != n_cols {
            return Err(MiceError::DimensionMismatch(
                "names, types, and columns lengths must match".to_string(),
            ));
        }
        let n_rows = cols[0].len();
        if n_rows == 0 {
            return Err(MiceError::InvalidInput(
                "dataset must have at least one row".to_string(),
            ));
        }
        let mut name_index = HashMap::with_capacity(n_cols);
        for (idx, name) in names.iter().enumerate() {
            if name.trim().is_empty() {
                return Err(MiceError::InvalidInput(
                    "column names must be non-empty".to_string(),
                ));
            }
            if name_index.insert(name.clone(), idx).is_some() {
                return Err(MiceError::InvalidInput(format!(
                    "duplicate column name '{name}'"
                )));
            }
            if cols[idx].len() != n_rows {
                return Err(MiceError::DimensionMismatch(format!(
                    "column '{name}' has {} rows, expected {n_rows}",
                    cols[idx].len()
                )));
            }
        }
        let mut columns = Vec::with_capacity(n_cols);
        let mut missing = Vec::with_capacity(n_cols);
        for col in cols {
            let mut vals = Vec::with_capacity(n_rows);
            let mut mask = Vec::with_capacity(n_rows);
            for opt in col {
                match opt {
                    Some(v) if v.is_finite() => {
                        vals.push(v);
                        mask.push(false);
                    }
                    _ => {
                        vals.push(f64::NAN);
                        mask.push(true);
                    }
                }
            }
            columns.push(vals);
            missing.push(mask);
        }
        Ok(Self {
            names,
            types,
            columns,
            missing,
            n_rows,
            n_cols,
            name_index,
        })
    }

    /// Build a `Dataset` from row-major `f64` vectors where `NaN` indicates missingness.
    pub fn from_rows(
        names: Vec<String>,
        types: Vec<ColumnType>,
        rows: &[Vec<f64>],
    ) -> Result<Self> {
        let n_rows = rows.len();
        let n_cols = names.len();
        if n_rows == 0 || n_cols == 0 {
            return Err(MiceError::InvalidInput(
                "dataset must have non-zero rows and columns".to_string(),
            ));
        }
        let mut cols = vec![Vec::with_capacity(n_rows); n_cols];
        for (r_idx, row) in rows.iter().enumerate() {
            if row.len() != n_cols {
                return Err(MiceError::DimensionMismatch(format!(
                    "row {r_idx} has length {}, expected {n_cols}",
                    row.len()
                )));
            }
            for (c_idx, &val) in row.iter().enumerate() {
                if val.is_finite() {
                    cols[c_idx].push(Some(val));
                } else {
                    cols[c_idx].push(None);
                }
            }
        }
        Self::from_columns(names, types, cols)
    }

    /// Lookup column index by name.
    pub fn col_index(&self, name: &str) -> Result<usize> {
        self.name_index
            .get(name)
            .copied()
            .ok_or_else(|| MiceError::InvalidInput(format!("column '{name}' not found in dataset")))
    }

    /// Name -> index map reference.
    pub fn name_map(&self) -> &HashMap<String, usize> {
        &self.name_index
    }

    /// Append a new column (e.g. a passive derived variable) to the dataset.
    pub fn add_column(
        &mut self,
        name: String,
        col_type: ColumnType,
        values: Vec<f64>,
    ) -> Result<usize> {
        if values.len() != self.n_rows {
            return Err(MiceError::DimensionMismatch(format!(
                "new column '{name}' has {} rows, expected {}",
                values.len(),
                self.n_rows
            )));
        }
        if self.name_index.contains_key(&name) {
            return Err(MiceError::InvalidInput(format!(
                "column '{name}' already exists"
            )));
        }
        let idx = self.n_cols;
        let mask: Vec<bool> = values.iter().map(|v| !v.is_finite()).collect();
        self.names.push(name.clone());
        self.types.push(col_type);
        self.columns.push(values);
        self.missing.push(mask);
        self.n_cols += 1;
        self.name_index.insert(name, idx);
        Ok(idx)
    }

    /// Extract row-major design matrix `X` for the given `rows` and predictor `pred_cols`,
    /// prepending an intercept column (`1.0`). Nominal/ordinal predictors expand into
    /// indicator dummies (omitting the first sorted level as reference).
    pub fn build_design_matrix(
        &self,
        rows: &[usize],
        pred_cols: &[usize],
        include_intercept: bool,
    ) -> (Vec<f64>, usize) {
        let mut expanded_cols: Vec<Vec<f64>> = Vec::new();
        if include_intercept {
            expanded_cols.push(vec![1.0; rows.len()]);
        }
        for &c in pred_cols {
            let col_data = &self.columns[c];
            match &self.types[c] {
                ColumnType::Nominal(levels) | ColumnType::Ordinal(levels) if levels.len() >= 2 => {
                    for &lvl in levels.iter().skip(1) {
                        let mut dummy = Vec::with_capacity(rows.len());
                        for &r in rows {
                            dummy.push(if (col_data[r] - lvl).abs() <= 1e-9 {
                                1.0
                            } else if !col_data[r].is_finite() {
                                f64::NAN
                            } else {
                                0.0
                            });
                        }
                        expanded_cols.push(dummy);
                    }
                }
                _ => {
                    let mut v = Vec::with_capacity(rows.len());
                    for &r in rows {
                        v.push(col_data[r]);
                    }
                    expanded_cols.push(v);
                }
            }
        }
        let p = expanded_cols.len();
        let n = rows.len();
        let mut x = vec![0.0_f64; n * p];
        for (j, col) in expanded_cols.iter().enumerate() {
            for i in 0..n {
                x[i * p + j] = col[i];
            }
        }
        (x, p)
    }

    /// Observed and missing row indices for a given column index.
    pub fn observed_and_missing_rows(&self, col_idx: usize) -> (Vec<usize>, Vec<usize>) {
        let mut obs = Vec::new();
        let mut mis = Vec::new();
        for (r, &is_mis) in self.missing[col_idx].iter().enumerate() {
            if is_mis {
                mis.push(r);
            } else {
                obs.push(r);
            }
        }
        (obs, mis)
    }

    /// Summarize missingness patterns across all observations and columns.
    pub fn summarize_missingness(&self) -> MissingnessSummary {
        let mut missing_counts = vec![0_usize; self.n_cols];
        let mut pattern_map: BTreeMap<Vec<bool>, Vec<usize>> = BTreeMap::new();
        let mut complete_rows = 0_usize;

        for r in 0..self.n_rows {
            let mut pat = Vec::with_capacity(self.n_cols);
            let mut any_mis = false;
            for (c, cnt) in missing_counts.iter_mut().enumerate() {
                let m = self.missing[c][r];
                if m {
                    *cnt += 1;
                    any_mis = true;
                }
                pat.push(m);
            }
            if !any_mis {
                complete_rows += 1;
            }
            pattern_map.entry(pat).or_default().push(r);
        }

        let mut patterns: Vec<MissingPattern> = pattern_map
            .into_iter()
            .map(|(missing_cols, rows)| MissingPattern { missing_cols, rows })
            .collect();
        patterns.sort_by_key(|b| std::cmp::Reverse(b.rows.len()));

        // Check monotonicity: sort columns by ascending missing count;
        // a pattern is monotone iff for every row, if col k is missing then col k+1 is missing.
        let mut col_order: Vec<usize> = (0..self.n_cols).collect();
        col_order.sort_by_key(|&c| missing_counts[c]);
        let mut is_monotone = true;
        for pat in &patterns {
            let mut seen_missing = false;
            for &c in &col_order {
                if pat.missing_cols[c] {
                    seen_missing = true;
                } else if seen_missing {
                    is_monotone = false;
                    break;
                }
            }
            if !is_monotone {
                break;
            }
        }

        let missing_pct = missing_counts
            .iter()
            .map(|&cnt| 100.0 * (cnt as f64) / (self.n_rows as f64))
            .collect();

        MissingnessSummary {
            n_rows: self.n_rows,
            complete_rows,
            missing_counts,
            missing_pct,
            patterns,
            is_monotone,
        }
    }

    /// Infer sorted distinct levels for `Nominal` or `Ordinal` columns if declared with empty level list.
    pub fn infer_levels(&mut self) {
        for c in 0..self.n_cols {
            let needs = match &self.types[c] {
                ColumnType::Nominal(lvls) | ColumnType::Ordinal(lvls) => lvls.is_empty(),
                _ => false,
            };
            if needs {
                let mut vals = Vec::new();
                for r in 0..self.n_rows {
                    if !self.missing[c][r] {
                        let v = self.columns[c][r];
                        if !vals.iter().any(|&u: &f64| (u - v).abs() <= 1e-9) {
                            vals.push(v);
                        }
                    }
                }
                vals.sort_by(|a, b| a.total_cmp(b));
                match &mut self.types[c] {
                    ColumnType::Nominal(lvls) | ColumnType::Ordinal(lvls) => *lvls = vals,
                    _ => {}
                }
            }
        }
    }
}
