fn main() {
    #[cfg(feature = "gpridge")]
    build_gpridge();
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        // Static dependency symbols belong to their own shared libraries.
        println!("cargo:rustc-cdylib-link-arg=-Wl,--exclude-libs,ALL");
        // The GPRidge library exports the C functions of the crates it bundles,
        // and the linker reads it before the crates of this package. It then
        // leaves out the copies here, while rustc still lists their names in the
        // version script of the shared library and asks for all of them.
        #[cfg(feature = "gpridge")]
        if linker_accepts("--undefined-version") {
            println!("cargo:rustc-cdylib-link-arg=-Wl,--undefined-version");
        }
    }
}

/// Whether the linker behind the C compiler knows an option. GNU ld has
/// `--undefined-version` from binutils 2.40 on.
#[cfg(feature = "gpridge")]
fn linker_accepts(option: &str) -> bool {
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let source = out.join("linker_probe.c");
    std::fs::write(&source, "int rginstanton_linker_probe;\n").is_ok()
        && cc::Build::new()
            .get_compiler()
            .to_command()
            .args(["-shared", "-fPIC", &format!("-Wl,{option}")])
            .arg(&source)
            .arg("-o")
            .arg(out.join("linker_probe.so"))
            .status()
            .is_ok_and(|status| status.success())
}

#[cfg(feature = "gpridge")]
fn build_gpridge() {
    use std::env;
    println!("cargo:rerun-if-env-changed=GPRIDGE_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=GPRIDGE_LIB_DIR");
    println!("cargo:rerun-if-changed=src/gpridge/model.c");
    let mut shim = cc::Build::new();
    let mut link_search: Vec<std::path::PathBuf> = Vec::new();
    let mut link_libs: Vec<String> = Vec::new();
    if let (Some(include), Some(lib)) = (
        env::var_os("GPRIDGE_INCLUDE_DIR"),
        env::var_os("GPRIDGE_LIB_DIR"),
    ) {
        let modern = std::path::Path::new(&include)
            .join("gpr/capi/gpridge_c.h")
            .exists();
        shim.include(include);
        link_search.push(std::path::PathBuf::from(lib));
        link_libs.push(if modern { "gpridge" } else { "gpr_optim" }.to_string());
    } else {
        let lib = pkg_config::Config::new()
            .cargo_metadata(false)
            .probe("gpridge")
            .or_else(|_| {
                pkg_config::Config::new()
                    .cargo_metadata(false)
                    .probe("gpr_optim")
            })
            .expect("install gpridge or set GPRIDGE_INCLUDE_DIR and GPRIDGE_LIB_DIR");
        for include in lib.include_paths {
            shim.include(include);
        }
        link_search.extend(lib.link_paths);
        link_libs.extend(lib.libs);
    }
    // Compile the static C shim BEFORE emitting dynamic gpridge link flags so
    // GNU ld / lld with --as-needed resolves gpr_* symbols from model.o.
    shim.file("src/gpridge/model.c")
        .compile("rginstanton_gpridge");
    for dir in link_search {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    for name in link_libs {
        println!("cargo:rustc-link-lib={name}");
    }
}
