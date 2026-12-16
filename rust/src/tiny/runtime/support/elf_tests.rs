//! The ELF loader and the AMD program image against tinygrad's.

use std::io::BufRead;

use super::oracle_tests::unhex;

/// SHA3-256 (`hashlib.sha3_256(...).hexdigest()`), over the crate's keccak permutation
pub(crate) fn sha3_256(data: &[u8]) -> String {
    const RATE: usize = 136;
    let mut out = [0u8; 32];
    keccak::Keccak::new().with_f1600(|permute| {
        let mut state = [0u64; 25];
        for off in (0..=data.len()).step_by(RATE) {
            for j in 0..RATE {
                let mut b = if off + j == data.len() {
                    0x06
                } else {
                    data.get(off + j).copied().unwrap_or_default()
                };
                if j + 1 == RATE && off + j >= data.len() {
                    b ^= 0x80;
                }
                state[j / 8] ^= (b as u64) << (8 * (j % 8));
            }
            permute(&mut state);
        }
        for (j, o) in out.iter_mut().enumerate() {
            *o = (state[j / 8] >> (8 * (j % 8))) as u8;
        }
    });
    out.iter().map(|b| format!("{b:02x}")).collect()
}

/// SHAKE-128 (`hashlib.shake_128(data).digest(n)`), over the crate's keccak permutation
pub(crate) fn shake_128(data: &[u8], n: usize) -> Vec<u8> {
    const RATE: usize = 168;
    let mut out = Vec::with_capacity(n);
    keccak::Keccak::new().with_f1600(|permute| {
        let mut state = [0u64; 25];
        for off in (0..=data.len()).step_by(RATE) {
            for j in 0..RATE {
                let mut b = if off + j == data.len() {
                    0x1f
                } else {
                    data.get(off + j).copied().unwrap_or_default()
                };
                if j + 1 == RATE && off + j >= data.len() {
                    b ^= 0x80;
                }
                state[j / 8] ^= (b as u64) << (8 * (j % 8));
            }
            permute(&mut state);
        }
        loop {
            for j in 0..RATE {
                if out.len() == n {
                    return;
                }
                out.push((state[j / 8] >> (8 * (j % 8))) as u8);
            }
            permute(&mut state);
        }
    });
    out
}

/// The hashes against Python's `hashlib`
#[test]
fn keccak_matches_hashlib() {
    assert_eq!(
        sha3_256(b""),
        "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"
    );
    assert_eq!(
        sha3_256(b"abc"),
        "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532"
    );
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    assert_eq!(
        hex(&shake_128(b"", 32)),
        "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26"
    );
    assert_eq!(
        sha3_256(&shake_128(b"abc", 1000)),
        "222b03fb9bee8d3ab642f1dafd392af23c93e55093698d92cb46ef4472f84313"
    );
    assert_eq!(
        sha3_256(&shake_128(&[b'x'; 168], 337)),
        "0c617fe1fee3a5a711f4f6da47155f03556f4118fc2968f48323d7b366ed42e6"
    );
}

/// tinygrad's address for an external symbol in `elf_dump.py`: fixed per name, in the 1 MiB below the near base
fn fake_sym(sym: &str) -> Option<u64> {
    let mut h: u32 = 0x811c9dc5;
    for b in sym.bytes() {
        h = (h ^ b as u32).wrapping_mul(0x01000193);
    }
    Some(0x7f0000000000 + (((h & 0xffff) as u64) << 4))
}

/// Every compiled census object (`COMPILE_ORACLE`) loaded as tinygrad loads it (`ELF_ORACLE`, from `elf_dump.py`):
/// `elf_loader`'s sections, relocations and image; `jit_loader`'s relocated image for the CPU objects at a near and a
/// far base; `_amd_program_image`'s launch data and image for the HIP objects (gfx11, 64 KiB of LDS).
#[test]
#[ignore = "needs COMPILE_ORACLE and ELF_ORACLE"]
fn elf_matches_tinygrad() {
    use super::super::ops_amd::amd_program_image;
    use super::elf::{elf_loader, jit_loader};
    let (Some(compiled), Some(want)) = (
        crate::tiny::oracle_env("COMPILE_ORACLE"),
        crate::tiny::oracle_env("ELF_ORACLE"),
    ) else {
        return;
    };
    let compiled = std::fs::File::open(compiled).unwrap();
    let want = std::fs::File::open(want).unwrap();
    // hashlib.sha3_256(b"") and (b"abc"), so a mismatch below is the loader's, not the hash's
    assert_eq!(
        sha3_256(b""),
        "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"
    );
    assert_eq!(
        sha3_256(b"abc"),
        "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532"
    );
    assert_eq!(sha3_256(&[0x61; 136]).len(), 64);
    let (mut n, mut bad, mut far_differs) = (0usize, vec![], 0usize);
    let syms: &dyn Fn(&str) -> Option<u64> = &fake_sym;
    for (c, w) in std::io::BufReader::new(compiled)
        .lines()
        .zip(std::io::BufReader::new(want).lines())
    {
        let (c, w): (serde_json::Value, serde_json::Value) = (
            serde_json::from_str(&c.unwrap()).unwrap(),
            serde_json::from_str(&w.unwrap()).unwrap(),
        );
        let blob = unhex(c["hex"].as_str().unwrap());
        assert_eq!(
            sha3_256(&blob),
            w["elf_sha"].as_str().unwrap(),
            "the two files are out of step"
        );
        n += 1;
        let what = format!(
            "{} {} ({})",
            w["run"].as_str().unwrap(),
            w["kernel"].as_str().unwrap(),
            w["renderer"].as_str().unwrap()
        );
        if let Some(e) = w.get("error") {
            bad.push(format!("{what}: tinygrad raised {e}"));
            continue;
        }
        let (image, sections, relocs) = elf_loader(&blob, 1, &[], Some(syms));
        let got_sections: Vec<serde_json::Value> = sections
            .iter()
            .map(|s| {
                serde_json::json!([s.name, s.header.sh_type, s.header.sh_addr, s.header.sh_size])
            })
            .collect();
        let got_relocs: Vec<serde_json::Value> = relocs
            .iter()
            .map(|&(a, b, t, d)| {
                serde_json::json!([a.to_string(), b.to_string(), t.to_string(), d.to_string()])
            })
            .collect();
        let mut check = |what_part: &str, ok: bool| {
            if !ok {
                bad.push(format!("{what}: {what_part} differs"));
            }
        };
        check(
            "the image",
            serde_json::json!([image.len(), sha3_256(&image)]) == w["image"],
        );
        check(
            "the sections",
            serde_json::Value::from(got_sections) == w["sections"],
        );
        check(
            "the relocations",
            serde_json::Value::from(got_relocs) == w["relocs"],
        );
        if w["renderer"] == "HIPRenderer" {
            let (d, img) = amd_program_image(64, 11, &blob);
            let got = serde_json::json!({
                "desc_offset": d.desc_offset, "entry_point_offset": d.entry_point_offset, "rsrc1": d.rsrc1, "rsrc2": d.rsrc2,
                "rsrc3": d.rsrc3, "wave32": d.wave32 as u32, "private_segment_size": d.private_segment_size,
                "group_segment_size": d.group_segment_size, "kernargs_segment_size": d.kernargs_segment_size,
                "enable_dispatch_ptr": d.enable_dispatch_ptr, "enable_private_segment_sgpr": d.enable_private_segment_sgpr,
                "image": [img.len(), sha3_256(&img)],
            });
            check("the AMD program data", got == w["amd"]);
        } else {
            let (near, far) = (
                jit_loader(&blob, 0x7f0000100000, &[], Some(syms)),
                jit_loader(&blob, 0x1000, &[], Some(syms)),
            );
            far_differs += (near != far) as usize;
            check(
                "the near jit image",
                sha3_256(&near) == w["jit_near"].as_str().unwrap(),
            );
            check(
                "the far jit image",
                sha3_256(&far) == w["jit_far"].as_str().unwrap(),
            );
        }
    }
    eprintln!(
        "{} of {n} objects load as tinygrad loads them",
        n - bad
            .iter()
            .map(|b| b.split(':').next().unwrap())
            .collect::<std::collections::HashSet<_>>()
            .len()
    );
    eprintln!("{far_differs} CPU objects relocate differently at the far base (its trampolines)");
    for b in bad.iter().take(30) {
        eprintln!("{b}");
    }
    assert!(bad.is_empty(), "{} differences", bad.len());
}
