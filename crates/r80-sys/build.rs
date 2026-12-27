use std::env;
use std::path::{Path, PathBuf};

fn resolve_backend_and_dir(manifest_dir: &Path) -> (&'static str, PathBuf) {
    let explicit_backend = env::var("ONECAT_BACKEND")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty());

    let sm80_env = env::var("ONECAT_SM80_LIB_DIR")
        .ok()
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let sm70_env = env::var("ONECAT_SM70_LIB_DIR")
        .ok()
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let backend_env = env::var("ONECAT_BACKEND_LIB_DIR")
        .ok()
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);

    let prefer_sm80 = match explicit_backend.as_deref() {
        Some("sm80") => true,
        Some("sm70") => false,
        _ => {
            if sm80_env.is_some() {
                true
            } else if sm70_env.is_some() {
                false
            } else if let Some(ref d) = backend_env {
                d.join("lib1cat_sm80.so").is_file() && !d.join("lib1cat_sm70.so").is_file()
            } else {
                manifest_dir
                    .join("../../build/sm80/lib1cat_sm80.so")
                    .is_file()
                    && !manifest_dir
                        .join("../../build/cpp/lib1cat_sm70.so")
                        .is_file()
            }
        }
    };

    if prefer_sm80 {
        let dir = sm80_env.or(backend_env).unwrap_or_else(|| {
            let candidates = [
                manifest_dir.join("../../build/sm80"),
                manifest_dir.join("../../build/csrc/sm80"),
                manifest_dir.join("../../build/cpp"),
                manifest_dir.join("../../build"),
            ];
            candidates
                .into_iter()
                .find(|p| p.join("lib1cat_sm80.so").exists() || p.exists())
                .unwrap_or_else(|| manifest_dir.join("../../build/sm80"))
        });
        ("sm80", dir)
    } else {
        let dir = sm70_env.or(backend_env).unwrap_or_else(|| {
            let candidates = [
                manifest_dir.join("../../build/cpp"),
                manifest_dir.join("../../build/csrc/sm70"),
                manifest_dir.join("../../build/sm70"),
                manifest_dir.join("../../build"),
            ];
            candidates
                .into_iter()
                .find(|p| p.join("lib1cat_sm70.so").exists() || p.exists())
                .unwrap_or_else(|| manifest_dir.join("../../build/csrc/sm70"))
        });
        ("sm70", dir)
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=ONECAT_BACKEND");
    println!("cargo:rerun-if-env-changed=ONECAT_BACKEND_LIB_DIR");
    println!("cargo:rerun-if-env-changed=ONECAT_SM70_LIB_DIR");
    println!("cargo:rerun-if-env-changed=ONECAT_SM80_LIB_DIR");

    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));

    let (backend, lib_dir) = resolve_backend_and_dir(&manifest_dir);
    let header_dir = manifest_dir.join(format!("../../csrc/{backend}/include/onecat"));
    if header_dir.exists() {
        println!("cargo:rerun-if-changed={}", header_dir.display());
    }

    let canonical_dir = lib_dir.canonicalize().unwrap_or(lib_dir);
    let lib_dir_str = canonical_dir.to_string_lossy();

    println!("cargo:rustc-link-search=native={lib_dir_str}");
    println!("cargo:rustc-link-lib=dylib=1cat_{backend}");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir_str}");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib");
    } else if target_os == "macos" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir_str}");
    }
}
