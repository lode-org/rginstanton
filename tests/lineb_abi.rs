//! Compiles and runs the programs in tests/c against the built cdylib.

use std::path::PathBuf;
use std::process::Command;

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/common/cdylib.rs"
));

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

#[test]
#[cfg_attr(not(feature = "capi"), ignore)]
fn lineb_c_abi() {
    run_c_contract("lineb_abi", "RGINSTANTON_LINEB_ABI_OK");
}

#[test]
#[cfg_attr(not(feature = "capi"), ignore)]
fn levels_of_vibrations() {
    run_c_contract("vibration_levels", "RGINSTANTON_VIBRATION_LEVELS_OK");
}

#[cfg(all(feature = "gpridge", feature = "capi"))]
#[test]
fn configured_failure_counts() {
    run_c_contract("search_errors", "RGINSTANTON_GP_FAILURE_COUNTS_OK");
}

fn run_c_contract(case: &str, success: &str) {
    let Some(cc) = cc() else {
        eprintln!("no C compiler; skipping");
        return;
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out = std::env::temp_dir().join(format!("rginstanton_{case}_{}", std::process::id()));
    let libdir = cdylib_dir();

    let build = Command::new(&cc)
        .arg("-std=c11")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Werror")
        .arg(root.join(format!("tests/c/{case}.c")))
        .arg("-I")
        .arg(root.join("include"))
        .arg("-L")
        .arg(&libdir)
        .arg("-lrginstanton")
        .arg("-lm")
        .arg("-o")
        .arg(&out)
        .output()
        .expect("compile the lineb C ABI test");
    assert!(
        build.status.success(),
        "lineb C ABI test failed to build: {}",
        String::from_utf8_lossy(&build.stderr)
    );

    let run = Command::new(&out)
        .env(
            "LD_LIBRARY_PATH",
            std::env::join_paths(std::iter::once(libdir).chain(std::env::split_paths(
                &std::env::var_os("LD_LIBRARY_PATH").unwrap_or_default(),
            )))
            .expect("native library paths"),
        )
        .output()
        .expect("run the lineb C ABI test");
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success(),
        "lineb C ABI test failed:\nstdout: {stdout}\nstderr: {stderr}"
    );
    assert!(stdout.contains(success), "stdout: {stdout}");
    let _ = std::fs::remove_file(&out);
}
