//! `DLL` from `tinygrad/runtime/support/c.py`: find and load a shared library the way tinygrad does.

use std::path::{Path, PathBuf};

use libloading::Library;

/// `DLL.findlib(nm, paths, extra_paths)` on Linux: `<NM>_PATH` if it names a file, then each of `paths` in
/// order. An absolute path is taken if it is a file; a bare name `p` is the first ELF file named
/// `lib<p>.so[.0-9]*` in `LD_LIBRARY_PATH`, the system directories, then `extra_paths`.
pub fn findlib(nm: &str, paths: &[&str], extra_paths: &[&str]) -> Option<PathBuf> {
    let env =
        std::env::var(format!("{}_PATH", nm.replace('-', "_").to_uppercase())).unwrap_or_default();
    if !env.is_empty() && Path::new(&env).is_file() {
        return Some(PathBuf::from(env));
    }
    let ld: Vec<String> = std::env::var("LD_LIBRARY_PATH")
        .unwrap_or_default()
        .split(':')
        .filter(|d| !d.is_empty())
        .map(String::from)
        .collect();
    // os.name "posix", then sys.platform "linux"; MULTIARCH as the reference's Python reports it on x86-64
    let mut dirs: Vec<String> = vec![];
    if !env.is_empty() {
        dirs.push(env.clone());
    }
    dirs.extend(ld);
    dirs.extend(
        [
            "/usr/lib64",
            "/usr/lib",
            "/usr/local/lib",
            "/usr/lib/wsl/lib/",
            "/lib",
            "/lib64",
            "/lib/x86_64-linux-gnu",
        ]
        .map(String::from),
    );
    dirs.extend(extra_paths.iter().map(|s| s.to_string()));
    for p in paths {
        let pth = Path::new(p);
        if pth.is_absolute() {
            if pth.is_file() {
                return Some(pth.to_path_buf());
            }
            continue;
        }
        let pattern = regex::Regex::new(&format!(r"^lib{}\.so[.0-9]*$", regex::escape(p))).unwrap();
        for pre in dirs.iter().map(Path::new) {
            let Ok(entries) = std::fs::read_dir(pre) else {
                continue;
            };
            for e in entries.flatten() {
                let name = e.file_name();
                let l = pre.join(&name);
                // match the name before checking the file; filter out linker scripts
                if pattern.is_match(&name.to_string_lossy()) && l.is_file() {
                    let mut head = [0u8; 4];
                    if std::fs::File::open(&l)
                        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut head))
                        .is_ok()
                        && &head == b"\x7FELF"
                    {
                        return Some(l);
                    }
                }
            }
        }
    }
    None
}

/// `DLL._loaded_`: every library `DLL` loaded, under its name, in the order first loaded (a dict: loading a name
/// again replaces its library in place). `elf.link_sym` resolves a CPU program's external symbols through these.
static LOADED: std::sync::Mutex<Vec<(String, &'static Library)>> = std::sync::Mutex::new(vec![]);

/// The libraries `DLL` has loaded, in `DLL._loaded_` order.
pub fn loaded() -> Vec<(String, &'static Library)> {
    LOADED.lock().unwrap().clone()
}

fn register(nm: &str, lib: &'static Library) {
    let mut l = LOADED.lock().unwrap();
    match l.iter_mut().find(|(n, _)| n == nm) {
        Some(e) => e.1 = lib,
        None => l.push((nm.to_string(), lib)),
    }
}

/// `DLL(nm, paths)` kept for the life of the process, as tinygrad's are: the library, registered in
/// `DLL._loaded_`, or the error message tinygrad keeps in `emsg`.
pub fn load(nm: &str, paths: &[&str]) -> Result<&'static Library, String> {
    let path = findlib(nm, paths, &[])
        .ok_or_else(|| format!("try setting {}_PATH?", nm.to_uppercase()))?;
    // SAFETY: loading a shared library runs its initializers; these are the system's libraries
    let lib: &'static Library = Box::leak(Box::new(
        unsafe { Library::new(&path) }.map_err(|e| e.to_string())?,
    ));
    register(nm, lib);
    Ok(lib)
}

/// `DLL(nm, paths)`: the loaded library, or the error message tinygrad keeps in `emsg`. It is registered in
/// `DLL._loaded_` too (as a second handle of the same library, which the loader shares).
pub fn dll(nm: &str, paths: &[&str]) -> Result<Library, String> {
    let path = findlib(nm, paths, &[])
        .ok_or_else(|| format!("try setting {}_PATH?", nm.to_uppercase()))?;
    // SAFETY: loading a shared library runs its initializers; these are the system's LLVM and ROCm libraries
    let lib = unsafe { Library::new(&path) }.map_err(|e| e.to_string())?;
    // SAFETY: as above; the library is already loaded
    if let Ok(again) = unsafe { Library::new(&path) } {
        register(nm, Box::leak(Box::new(again)));
    }
    Ok(lib)
}

/// The `ROCM_PATH` directory, `/opt/rocm` by default.
pub fn rocm_path() -> String {
    std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into())
}
