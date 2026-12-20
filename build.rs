fn main() {
    #[cfg(feature = "gpridge")]
    build_gpridge();
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        // Static dependency symbols belong to their own shared libraries.
        println!("cargo:rustc-cdylib-link-arg=-Wl,--exclude-libs,ALL");
    }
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
