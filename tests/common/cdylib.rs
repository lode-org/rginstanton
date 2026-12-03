fn cdylib_dir() -> std::path::PathBuf {
    let exe = std::env::current_exe().expect("locate Rust test executable");
    exe.parent().expect("locate Cargo test library directory").to_owned()
}
