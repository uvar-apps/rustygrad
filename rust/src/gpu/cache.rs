//! Validate the complete source key and binary checksum on every disk hit.
use super::option;
use std::{
    env, fs,
    hash::{DefaultHasher, Hash, Hasher},
    io::Write,
    path::PathBuf,
};

fn fingerprint(bytes: &[u8]) -> u64 {
    let mut h = DefaultHasher::new();
    bytes.hash(&mut h);
    h.finish()
}

pub(crate) struct Entry {
    path: PathBuf,
    key: String,
}

impl Entry {
    pub fn new(backend: &str, identity: &str, src: &str) -> Option<Self> {
        // External headers can change independently of the source.
        if option("CCACHE", 1) == 0
            || option("CACHELEVEL", 2) == 0
            || src.lines().any(|line| {
                line.trim_start()
                    .strip_prefix('#')
                    .is_some_and(|rest| rest.trim_start().starts_with("include"))
            })
        {
            return None;
        }
        let root = env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .or_else(|| {
                env::var_os("HOME")
                    .map(|s| PathBuf::from(s).join(".cache"))
                    .filter(|p| p.is_absolute())
            })?;
        let key = format!("v2\0{identity}\0{src}\0");
        let path = root
            .join("rustygrad")
            .join(backend)
            .join(format!("{:016x}", fingerprint(key.as_bytes())));
        Some(Self { path, key })
    }
    pub fn read(&self) -> Option<Vec<u8>> {
        let data = fs::read(&self.path).ok()?;
        let payload = data.strip_prefix(self.key.as_bytes())?;
        let (sum, payload) = payload.split_at_checked(8)?;
        if sum != fingerprint(payload).to_le_bytes() {
            return None;
        }
        Some(payload.to_vec())
    }
    pub fn write(&self, payload: &[u8]) -> std::io::Result<()> {
        let dir = self.path.parent().unwrap();
        fs::create_dir_all(dir)?;
        let mut f = tempfile::NamedTempFile::new_in(dir)?;
        f.write_all(self.key.as_bytes())?;
        f.write_all(&fingerprint(payload).to_le_bytes())?;
        f.write_all(payload)?;
        f.persist(&self.path)?;
        Ok(())
    }
}

#[test]
fn validates_source_and_payload() -> crate::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut entry = Entry {
        path: dir.path().join("cache"),
        key: "code one".to_owned(),
    };
    entry.write(b"object")?;
    assert_eq!(entry.read().as_deref(), Some(&b"object"[..]));
    entry.key = "code two".to_owned();
    assert!(entry.read().is_none());
    entry.write(b"new")?;
    let mut data = fs::read(&entry.path)?;
    data.pop();
    fs::write(&entry.path, data)?;
    assert!(entry.read().is_none());
    Ok(())
}
