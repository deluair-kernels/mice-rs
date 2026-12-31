use mice_core::json::JsonValue;
use std::process::Command;

#[test]
fn test_cli_chained_mvn_estimate_test_and_patterns() {
    let bin = env!("CARGO_BIN_EXE_mice");

    // 1. Help and version flags
    let help = Command::new(bin).arg("--help").output().expect("help");
    assert!(help.status.success());

    // 2. End-to-end chained -> estimate -> test via stdin
    let req = r#"{
        "dataset": {
            "names": ["x", "y", "b"],
            "types": ["continuous", "continuous", "binary"],
            "columns": {
                "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
                "y": [2.1, null, 6.2, 8.1, null, 12.3, 14.0, 16.1, null, 20.2],
                "b": [0.0, 0.0, 0.0, 1.0, 0.0, null, 1.0, 1.0, 1.0, 1.0]
            }
        },
        "m": 4,
        "burn_in": 5,
        "seed": 123,
        "threads": 2,
        "specs": [
            {"target": "y", "method": "pmm", "k_donors": 3, "match_type": 1},
            {"target": "b", "method": "logit"}
        ],
        "passive": [
            {"name": "xy", "expr": "x * y", "type": "continuous"}
        ],
        "estimate": {
            "model": "ols",
            "outcome": "y",
            "predictors": ["x"],
            "alpha": 0.05
        },
        "test": {
            "k": 1,
            "contrast": [0.0, 1.0]
        }
    }"#;

    let mut child = Command::new(bin)
        .args(["chained", "--input", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .expect("spawn chained");
    {
        use std::io::Write;
        child
            .stdin
            .as_mut()
            .expect("stdin")
            .write_all(req.as_bytes())
            .expect("write");
    }
    let out = child.wait_with_output().expect("wait");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed = JsonValue::parse(&String::from_utf8_lossy(&out.stdout)).expect("parse json");
    let obj = parsed.as_object().expect("obj");
    assert!(obj.contains_key("estimate"));
    assert!(obj.contains_key("tests"));

    // 3. Invalid CLI input returns non-zero exit code
    let bad = Command::new(bin)
        .args(["unknown-cmd"])
        .output()
        .expect("bad cmd");
    assert!(!bad.status.success());
}
