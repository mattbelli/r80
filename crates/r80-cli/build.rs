// SPDX-License-Identifier: Apache-2.0
// Embed $ORIGIN and $ORIGIN/../lib RUNPATH into the `r80` executable so
// co-located `libr80_<arch>.so` (and bundled CUDA runtime libs) resolve with zero LD_LIBRARY_PATH.
// When `R80_RELEASE_BUILD=1` (or legacy `ONECAT_RELEASE_BUILD=1`) is set, omit the absolute
// build-directory RPATH so release binaries contain no build-host filesystem paths.

fn main() {
    for var in [
        "R80_BACKEND",
        "R80_BACKEND_LIB_DIR",
        "R80_SM70_LIB_DIR",
        "R80_SM80_LIB_DIR",
        "R80_RELEASE_BUILD",
        "ONECAT_BACKEND",
        "ONECAT_BACKEND_LIB_DIR",
        "ONECAT_SM70_LIB_DIR",
        "ONECAT_SM80_LIB_DIR",
        "ONECAT_RELEASE_BUILD",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN/../lib");
        let release_build = ["R80_RELEASE_BUILD", "ONECAT_RELEASE_BUILD"]
            .into_iter()
            .find_map(|k| std::env::var(k).ok())
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"));
        if !release_build {
            for var in [
                "R80_SM80_LIB_DIR",
                "R80_BACKEND_LIB_DIR",
                "R80_SM70_LIB_DIR",
                "ONECAT_SM80_LIB_DIR",
                "ONECAT_BACKEND_LIB_DIR",
                "ONECAT_SM70_LIB_DIR",
            ] {
                if let Ok(dir) = std::env::var(var)
                    && !dir.is_empty()
                {
                    println!("cargo:rustc-link-arg-bins=-Wl,-rpath,{dir}");
                }
            }
        }
    }
}
