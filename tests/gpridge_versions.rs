//! Which functions of GPRidge the C file `src/gpridge/model.c` uses with each
//! version of the C interface. A stand-in header takes the place of GPRidge,
//! so these tests need a C compiler and neither the library nor the feature.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn cc() -> Option<String> {
    [
        std::env::var("CC").ok(),
        Some("cc".into()),
        Some("gcc".into()),
    ]
    .into_iter()
    .flatten()
    .find(|c| Command::new(c).arg("--version").output().is_ok())
}

fn scratch(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("rginstanton_gpridge_{name}_{}", std::process::id()))
}

fn build(cc: &str, macros: &[String], out: &Path) -> Output {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    Command::new(cc)
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror"])
        .args(macros.iter().map(|m| format!("-D{m}")))
        .arg("-I")
        .arg(root.join("tests/c/gpridge"))
        .arg("-I")
        .arg(root.join("src/gpridge"))
        .arg(root.join("tests/c/gpridge_versions.c"))
        .arg("-lm")
        .arg("-o")
        .arg(out)
        .output()
        .expect("run the C compiler")
}

fn version(major: u32, minor: u32) -> Vec<String> {
    vec![
        format!("GPR_C_ABI_MAJOR={major}"),
        format!("GPR_C_ABI_MINOR={minor}"),
    ]
}

/// A function that GPRidge has is used, and one that it lacks is refused with
/// a reason, by the major and the minor number together.
#[test]
fn every_version_uses_what_it_has() {
    let Some(cc) = cc() else {
        eprintln!("no C compiler; skipping");
        return;
    };
    // The name here, the function of GPRidge and the minor number of 1.x that
    // it came with, in the order of the reasons.
    let optional = [
        ("append", "append_fixed_checked", 13),
        ("product", "mean_hessian_action_batch_checked", 20),
        ("trace", "hessian_trace_variance_checked", 20),
        ("covariance", "posterior_covariance_batch_checked", 27),
    ];
    for (major, minor) in [
        (1, 10),
        (1, 12),
        (1, 13),
        (1, 18),
        (1, 19),
        (1, 20),
        (1, 26),
        (1, 27),
        (1, 29),
        (2, 0),
        (2, 1),
        (2, 40),
    ] {
        let has = |since: u32| major > 1 || minor >= since;
        let program = scratch(&format!("{major}_{minor}"));
        let built = build(&cc, &version(major, minor), &program);
        assert!(
            built.status.success(),
            "{major}.{minor}: {}",
            String::from_utf8_lossy(&built.stderr)
        );
        let ran = Command::new(&program).output().unwrap();
        let _ = std::fs::remove_file(&program);
        assert!(ran.status.success(), "{major}.{minor}");
        let text = String::from_utf8(ran.stdout).unwrap();
        let (calls, reasons) = text.split_at(text.find("\n0 ").unwrap() + 1);

        let mut expected = format!(
            "solver 0 {}\n",
            if has(19) {
                "set_hssvd_backend"
            } else {
                "nothing"
            }
        );
        for (name, function, since) in optional {
            expected += &if has(since) {
                format!("{name} 0 {function}\n")
            } else {
                format!("{name} -10 nothing\n")
            };
        }
        let either = |since, new, old| if has(since) { new } else { old };
        let predict = either(11, "predict_batch_checked", "predict_batch");
        expected += &format!("predict 0 {predict}\n");
        expected += &format!(
            "variance 0 {}\n",
            either(20, "posterior_variance_batch_checked", predict)
        );
        expected += &format!(
            "hessian 0 {}\n",
            either(20, "mean_hessian_batch_checked", "predict_hessian")
        );
        assert_eq!(calls, expected, "{major}.{minor}");

        let since = [19].into_iter().chain(optional.map(|(.., since)| since));
        for (reason, since) in reasons.lines().zip(since) {
            let reason = reason.split_once(' ').unwrap().1;
            if has(since) {
                assert_eq!(reason, "-", "{major}.{minor}");
            } else {
                let needs = format!(
                    " needs GPRidge with the C interface 1.{since} or later, \
                     and this build has {major}.{minor}"
                );
                assert!(reason.contains(&needs), "{major}.{minor}: {reason}");
            }
        }
        assert_eq!(reasons.lines().count(), 5);
    }
}

/// A major number stands for a changed interface, so an unknown one is
/// refused and not taken for an old library.
#[test]
fn an_unknown_major_version_is_refused() {
    let Some(cc) = cc() else {
        eprintln!("no C compiler; skipping");
        return;
    };
    for macros in [version(3, 0), version(3, 40), version(0, 30)] {
        let built = build(&cc, &macros, &scratch("refused"));
        let message = String::from_utf8_lossy(&built.stderr);
        assert!(!built.status.success(), "{macros:?}");
        assert!(
            message.contains("needs GPRidge with the C interface 1.x or 2.x"),
            "{macros:?}: {message}"
        );
    }
}
