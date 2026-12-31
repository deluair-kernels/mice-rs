use mice_core::{
    estimate::pool_moments, fit_completed_model, impute_chained, AnalysisModel, ChainedConfig,
    ColumnType, Dataset, ImputeMethod, ImputeVarSpec, PmmMatchType,
};
use std::{
    env, fs,
    io::{BufWriter, Write},
    time::Instant,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    let mode = &args[1];
    let input = fs::read_to_string(&args[2])?;
    let names = vec!["tenure".into(), "ln_wage".into()];
    let types = vec![ColumnType::Continuous; 2];
    if mode == "pool" {
        let mut panels = Vec::new();
        let mut data = vec![Vec::new(); 2];
        for row in input.lines().skip(1) {
            let mut fields = row.split(',');
            let m = fields.next().ok_or("missing m")?.parse::<usize>()?;
            if m == 0 {
                continue;
            }
            fields.next();
            if m > panels.len() + 1 {
                panels.push(Dataset::from_columns(names.clone(), types.clone(), data)?);
                data = vec![Vec::new(); 2];
            }
            for col in &mut data {
                col.push(Some(fields.next().ok_or("short row")?.parse()?));
            }
        }
        panels.push(Dataset::from_columns(names, types, data)?);
        let model = AnalysisModel::Ols {
            outcome: "ln_wage".into(),
            predictors: vec!["tenure".into()],
        };
        let start = Instant::now();
        let estimates = panels
            .iter()
            .map(|d| fit_completed_model(d, &model))
            .collect::<mice_core::Result<Vec<_>>>()?;
        let pooled = pool_moments(&estimates)?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        println!(
            "{elapsed} {} {} {} {} {}",
            pooled.beta[0], pooled.beta[1], pooled.total[0], pooled.total[1], pooled.total[3]
        );
    } else {
        let ds = Dataset::from_csv(&input, names, types)?;
        let cfg = ChainedConfig {
            m: 10,
            burn_in: 1,
            seed: 42,
            threads: Some(1),
            specs: vec![ImputeVarSpec {
                target: "tenure".into(),
                predictors: Some(vec!["ln_wage".into()]),
                method: ImputeMethod::Pmm {
                    k_donors: 5,
                    match_type: PmmMatchType::Type1,
                    use_kdtree: false,
                },
            }],
            ..Default::default()
        };
        let start = Instant::now();
        let res = impute_chained(&ds, &cfg)?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        let mean = res.traces[0].chain_means.iter().map(|v| v[0]).sum::<f64>() / cfg.m as f64;
        println!("{elapsed} {mean}");
        if mode == "prepare" {
            let mut out = BufWriter::new(fs::File::create(&args[3])?);
            writeln!(out, "imp,personrow,tenure,ln_wage")?;
            for (m, d) in std::iter::once(&ds).chain(&res.imputations).enumerate() {
                for (i, (&x, &y)) in d.columns[0].iter().zip(&d.columns[1]).enumerate() {
                    write!(out, "{m},{},", i + 1)?;
                    if x.is_finite() {
                        write!(out, "{x}")?;
                    }
                    writeln!(out, ",{y}")?;
                }
            }
            out.flush()?;
        }
    }
    Ok(())
}
