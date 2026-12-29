use std::env;
use std::path::{Path, PathBuf};

fn env_var_first(keys: &[&str]) -> Option<String> {
    keys.iter()
        .find_map(|k| env::var(k).ok().filter(|v| !v.trim().is_empty()))
}

fn resolve_backend_and_dir(manifest_dir: &Path) -> (&'static str, PathBuf) {
    let explicit_backend =
        env_var_first(&["R80_BACKEND", "ONECAT_BACKEND"]).map(|v| v.trim().to_ascii_lowercase());

    let sm80_env = env_var_first(&["R80_SM80_LIB_DIR", "ONECAT_SM80_LIB_DIR"]).map(PathBuf::from);
    let sm70_env = env_var_first(&["R80_SM70_LIB_DIR", "ONECAT_SM70_LIB_DIR"]).map(PathBuf::from);
    let backend_env =
        env_var_first(&["R80_BACKEND_LIB_DIR", "ONECAT_BACKEND_LIB_DIR"]).map(PathBuf::from);

    let prefer_sm80 = match explicit_backend.as_deref() {
        Some("sm80") => true,
        Some("sm70") => false,
        _ => {
            if sm80_env.is_some() {
                true
            } else if sm70_env.is_some() {
                false
            } else if let Some(ref d) = backend_env {
                d.join("libr80_sm80.so").is_file() && !d.join("libr80_sm70.so").is_file()
            } else {
                manifest_dir
                    .join("../../build/sm80/libr80_sm80.so")
                    .is_file()
                    && !manifest_dir
                        .join("../../build/cpp/libr80_sm70.so")
                        .is_file()
                    && !manifest_dir
                        .join("../../build/sm70/libr80_sm70.so")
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
                .iter()
                .find(|p| p.join("libr80_sm80.so").exists())
                .or_else(|| candidates.iter().find(|p| p.exists()))
                .cloned()
                .unwrap_or_else(|| manifest_dir.join("../../build/sm80"))
        });
        ("sm80", dir)
    } else {
        let dir = sm70_env.or(backend_env).unwrap_or_else(|| {
            let candidates = [
                manifest_dir.join("../../build/sm70"),
                manifest_dir.join("../../build/cpp"),
                manifest_dir.join("../../build/csrc/sm70"),
                manifest_dir.join("../../build"),
            ];
            candidates
                .iter()
                .find(|p| p.join("libr80_sm70.so").exists())
                .or_else(|| candidates.iter().find(|p| p.exists()))
                .cloned()
                .unwrap_or_else(|| manifest_dir.join("../../build/sm70"))
        });
        ("sm70", dir)
    }
}

fn main() {
    for var in [
        "R80_BACKEND",
        "R80_BACKEND_LIB_DIR",
        "R80_SM70_LIB_DIR",
        "R80_SM80_LIB_DIR",
        "ONECAT_BACKEND",
        "ONECAT_BACKEND_LIB_DIR",
        "ONECAT_SM70_LIB_DIR",
        "ONECAT_SM80_LIB_DIR",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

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
    println!("cargo:rustc-link-lib=dylib=r80_{backend}");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir_str}");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib");
    } else if target_os == "macos" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir_str}");
    }
}
