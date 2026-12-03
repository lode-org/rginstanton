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
    if let (Some(include), Some(lib)) = (
        env::var_os("GPRIDGE_INCLUDE_DIR"),
        env::var_os("GPRIDGE_LIB_DIR"),
    ) {
        let modern = std::path::Path::new(&include)
            .join("gpr/capi/gpridge_c.h")
            .exists();
        shim.include(include);
        println!(
            "cargo:rustc-link-search=native={}",
            std::path::Path::new(&lib).display()
        );
        println!(
            "cargo:rustc-link-lib={}",
            if modern { "gpridge" } else { "gpr_optim" }
        );
    } else {
        let lib = pkg_config::Config::new()
            .probe("gpridge")
            .or_else(|_| pkg_config::Config::new().probe("gpr_optim"))
            .expect("install gpridge or set GPRIDGE_INCLUDE_DIR and GPRIDGE_LIB_DIR");
        for include in lib.include_paths {
            let modern = std::path::Path::new(&include)
                .join("gpr/capi/gpridge_c.h")
                .exists();
            shim.include(include);
        }
    }
    shim.file("src/gpridge/model.c")
        .compile("rginstanton_gpridge");
}
