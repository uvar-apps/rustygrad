//! Port of `tinygrad/runtime/support/elf.py`: lay an ELF object's sections out into one image, collect its
//! relocations (`elf_loader`), and apply the CPU ones for code that runs at a given address (`jit_loader`).

use std::collections::HashMap;

/// An ELF section header, either class, widened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shdr {
    pub sh_name: u32,
    pub sh_type: u32,
    pub sh_flags: u64,
    pub sh_addr: u64,
    pub sh_offset: u64,
    pub sh_size: u64,
    pub sh_link: u32,
    pub sh_info: u32,
    pub sh_addralign: u64,
    pub sh_entsize: u64,
}

/// `ElfSection(name, header, content)`. `elf_loader` sets the `sh_addr` of a section it places itself.
#[derive(Clone, Debug)]
pub struct ElfSection {
    pub name: String,
    pub header: Shdr,
    pub content: Vec<u8>,
}

/// A relocation: (offset in the image, target address, type, addend)
pub type Reloc = (u64, u64, u32, i64);

pub const SHT_PROGBITS: u32 = 1;
pub const SHT_SYMTAB: u32 = 2;
pub const SHT_RELA: u32 = 4;
pub const SHT_REL: u32 = 9;

pub const R_X86_64_PC32: u32 = 2;
pub const R_X86_64_PLT32: u32 = 4;
pub const R_AARCH64_ADR_PREL_PG_HI21: u32 = 275;
pub const R_AARCH64_ADD_ABS_LO12_NC: u32 = 277;
pub const R_AARCH64_JUMP26: u32 = 282;
pub const R_AARCH64_CALL26: u32 = 283;
pub const R_AARCH64_LDST16_ABS_LO12_NC: u32 = 284;
pub const R_AARCH64_LDST32_ABS_LO12_NC: u32 = 285;
pub const R_AARCH64_LDST64_ABS_LO12_NC: u32 = 286;
pub const R_AARCH64_LDST128_ABS_LO12_NC: u32 = 299;

fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

/// The class-dependent field reader: Elf32 or Elf64 layouts, little-endian
#[derive(Clone, Copy)]
struct Class {
    is64: bool,
}

impl Class {
    fn word(self, b: &[u8], o32: usize, o64: usize) -> u64 {
        if self.is64 {
            u64_at(b, o64)
        } else {
            u32_at(b, o32) as u64
        }
    }
    fn shdr(self, b: &[u8]) -> Shdr {
        if self.is64 {
            Shdr {
                sh_name: u32_at(b, 0),
                sh_type: u32_at(b, 4),
                sh_flags: u64_at(b, 8),
                sh_addr: u64_at(b, 16),
                sh_offset: u64_at(b, 24),
                sh_size: u64_at(b, 32),
                sh_link: u32_at(b, 40),
                sh_info: u32_at(b, 44),
                sh_addralign: u64_at(b, 48),
                sh_entsize: u64_at(b, 56),
            }
        } else {
            Shdr {
                sh_name: u32_at(b, 0),
                sh_type: u32_at(b, 4),
                sh_flags: u32_at(b, 8) as u64,
                sh_addr: u32_at(b, 12) as u64,
                sh_offset: u32_at(b, 16) as u64,
                sh_size: u32_at(b, 20) as u64,
                sh_link: u32_at(b, 24),
                sh_info: u32_at(b, 28),
                sh_addralign: u32_at(b, 32) as u64,
                sh_entsize: u32_at(b, 36) as u64,
            }
        }
    }
    fn shdr_size(self) -> usize {
        if self.is64 { 64 } else { 40 }
    }
    /// `Elf*_Sym`: (st_name, st_shndx, st_value)
    fn sym(self, b: &[u8]) -> (u32, u16, u64) {
        if self.is64 {
            (u32_at(b, 0), u16_at(b, 6), u64_at(b, 8))
        } else {
            (u32_at(b, 0), u16_at(b, 14), u32_at(b, 4) as u64)
        }
    }
    /// `Elf*_Rel` or `Elf*_Rela`: (r_offset, symbol index, type, addend)
    fn rel(self, b: &[u8], rela: bool) -> (u64, usize, u32, i64) {
        let off = self.word(b, 0, 0);
        let info = self.word(b, 4, 8);
        let (sym, typ) = if self.is64 {
            ((info >> 32) as usize, (info & 0xffff_ffff) as u32)
        } else {
            ((info >> 8) as usize, (info & 0xff) as u32)
        };
        let addend = if !rela {
            0
        } else if self.is64 {
            u64_at(b, 16) as i64
        } else {
            u32_at(b, 8) as i32 as i64
        };
        (off, sym, typ, addend)
    }
}

fn strtab(blob: &[u8], idx: usize) -> String {
    let end = blob[idx..]
        .iter()
        .position(|&c| c == 0)
        .map(|p| idx + p)
        .unwrap_or(blob.len());
    String::from_utf8(blob[idx..end].to_vec()).unwrap()
}

/// `link_syms`: the address of a symbol the caller provides (another program's code), or `None`.
pub type LinkSyms<'a> = Option<&'a dyn Fn(&str) -> Option<u64>>;

/// `link_sym(sym, libs, link_syms)`: an external symbol's address, from `link_syms` (a nonzero entry) or the
/// libraries, else tinygrad's RuntimeError.
pub fn link_sym(sym: &str, libs: &[&libloading::Library], link_syms: LinkSyms<'_>) -> u64 {
    if let Some(addr) = link_syms.and_then(|f| f(sym)).filter(|&a| a != 0) {
        return addr;
    }
    for lib in libs {
        // SAFETY: only the symbol's address is read
        if let Ok(s) = unsafe { lib.get::<*const ()>(sym.as_bytes()) } {
            let p = *s as u64;
            if p != 0 {
                return p;
            }
        }
    }
    panic!("RuntimeError: Attempting to relocate against an undefined symbol {sym}")
}

/// `elf_loader(blob, force_section_align, link_libs, link_syms)`: the image with every PROGBITS section in place
/// (at its address, or appended at its alignment), the sections, and the relocations to apply.
pub fn elf_loader(
    blob: &[u8],
    force_section_align: u64,
    link_libs: &[&libloading::Library],
    link_syms: LinkSyms<'_>,
) -> (Vec<u8>, Vec<ElfSection>, Vec<Reloc>) {
    assert!(
        &blob[..4] == b"\x7fELF",
        "blob is not an ELF, missing magic bytes"
    );
    let c = match blob[4] {
        1 => Class { is64: false },
        2 => Class { is64: true },
        x => panic!("KeyError: {x}"),
    };
    let (e_shoff, e_shnum, e_shstrndx) = if c.is64 {
        (
            u64_at(blob, 40) as usize,
            u16_at(blob, 60) as usize,
            u16_at(blob, 62) as usize,
        )
    } else {
        (
            u32_at(blob, 32) as usize,
            u16_at(blob, 48) as usize,
            u16_at(blob, 50) as usize,
        )
    };
    let headers: Vec<Shdr> = (0..e_shnum)
        .map(|i| c.shdr(&blob[e_shoff + i * c.shdr_size()..]))
        .collect();
    let sh_str = &headers[e_shstrndx];
    let sh_strtab = &blob[sh_str.sh_offset as usize..(sh_str.sh_offset + sh_str.sh_size) as usize];
    let mut sections: Vec<ElfSection> = headers
        .iter()
        .map(|sh| ElfSection {
            name: strtab(sh_strtab, sh.sh_name as usize),
            header: sh.clone(),
            // a Python slice: clamped to the blob (a NOBITS section's offset may lie past its end)
            content: {
                let (a, b) = (
                    (sh.sh_offset as usize).min(blob.len()),
                    ((sh.sh_offset + sh.sh_size) as usize).min(blob.len()),
                );
                blob[a..b.max(a)].to_vec()
            },
        })
        .collect();

    let entries = |sh: &ElfSection| -> Vec<Vec<u8>> {
        let n = (sh.header.sh_size / sh.header.sh_entsize) as usize;
        (0..n)
            .map(|i| {
                sh.content
                    [i * sh.header.sh_entsize as usize..(i + 1) * sh.header.sh_entsize as usize]
                    .to_vec()
            })
            .collect()
    };
    let symtab: Option<Vec<(u32, u16, u64)>> = sections
        .iter()
        .find(|sh| sh.header.sh_type == SHT_SYMTAB)
        .map(|sh| entries(sh).iter().map(|e| c.sym(e)).collect());
    let sym_strtab: Vec<u8> = sections
        .iter()
        .find(|sh| sh.header.sh_type == SHT_SYMTAB)
        .map(|sh| sections[sh.header.sh_link as usize].content.clone())
        .unwrap_or_default();

    // Prealloc image for all fixed addresses.
    let progbits: Vec<usize> = (0..sections.len())
        .filter(|&i| sections[i].header.sh_type == SHT_PROGBITS)
        .collect();
    let fixed_end = progbits
        .iter()
        .filter(|&&i| sections[i].header.sh_addr != 0)
        .map(|&i| sections[i].header.sh_addr + sections[i].header.sh_size)
        .max()
        .unwrap_or(0);
    let mut image = vec![0u8; fixed_end as usize];
    for &i in &progbits {
        let sh = &mut sections[i];
        if sh.header.sh_addr != 0 {
            let a = sh.header.sh_addr as usize;
            image[a..a + sh.content.len()].copy_from_slice(&sh.content);
        } else {
            let align = sh.header.sh_addralign.max(force_section_align) as usize;
            let pad = (align - image.len() % align) % align;
            image.extend(std::iter::repeat_n(0u8, pad));
            image.extend_from_slice(&sh.content);
            sh.header.sh_addr = (image.len() - sh.content.len()) as u64;
        }
    }

    // Relocations: the REL sections, then the RELA ones
    let mut relocs: Vec<Reloc> = vec![];
    for rela in [false, true] {
        let kind = if rela { SHT_RELA } else { SHT_REL };
        for sh in sections.iter().filter(|sh| sh.header.sh_type == kind) {
            let target_name = &sh.name[if rela { 5 } else { 4 }..];
            if target_name == ".eh_frame" {
                continue;
            }
            let target_image_off = sections
                .iter()
                .find(|t| t.name == target_name)
                .unwrap()
                .header
                .sh_addr;
            let symtab = symtab.as_ref().expect("a symbol table");
            for e in entries(sh) {
                let (roff, sym_i, rtype, raddend) = c.rel(&e, rela);
                let (st_name, st_shndx, st_value) = symtab[sym_i];
                let tgt = if st_shndx == 0 {
                    link_sym(&strtab(&sym_strtab, st_name as usize), link_libs, link_syms)
                } else {
                    sections[st_shndx as usize].header.sh_addr + st_value
                };
                relocs.push((target_image_off + roff, tgt, rtype, raddend));
            }
        }
    }
    (image, sections, relocs)
}

/// `getbits(value, start, end)`
fn getbits(value: i128, start: u32, end: u32) -> u32 {
    ((value >> start) & ((1i128 << (end - start + 1)) - 1)) as u32
}

/// `i2u(32, value)`, then `struct.pack("<I")`, which refuses a value that does not fit
fn u32_of(value: i128) -> u32 {
    let v = if value >= 0 {
        value
    } else {
        (1i128 << 32) + value
    };
    u32::try_from(v).unwrap_or_else(|_| {
        panic!("struct.error: 'I' format requires 0 <= number <= 4294967295 ({v})")
    })
}

/// `jit_loader(obj, base, link_libs, link_syms)`: the image of an object file, relocated to run at `base`. A call
/// out of rel32 (x86-64) or branch (arm64) range goes through a trampoline appended to the image.
pub fn jit_loader(
    obj: &[u8],
    base: u64,
    link_libs: &[&libloading::Library],
    link_syms: LinkSyms<'_>,
) -> Vec<u8> {
    let (mut image, _, relocs) = elf_loader(obj, 1, link_libs, link_syms);
    let base = base as i128;
    // This is needed because we have an object file, not a .so that has all internal references (like loads of constants from .rodata) resolved.
    for (ploc, tgt, r_type, r_addend) in relocs {
        let p = ploc as usize;
        let instr = u32_at(&image, p);
        let (ploc, tgt, addend) = (
            ploc as i128,
            tgt as i128 + r_addend as i128,
            r_addend as i128,
        );
        let v: u32 = match r_type {
            // https://refspecs.linuxfoundation.org/elf/x86_64-abi-0.95.pdf
            R_X86_64_PC32 => u32_of(tgt - ploc),
            R_X86_64_PLT32 => {
                if -(1i128 << 31) <= tgt - ploc - base && tgt - ploc - base < (1i128 << 31) {
                    u32_of(tgt - ploc - base)
                } else {
                    // ext lib address is out of rel32 range, create a trampoline: JMP [RIP+0] .quad target
                    image.extend_from_slice(&0x25FFu16.to_le_bytes());
                    image.extend_from_slice(&0u32.to_le_bytes());
                    image.extend_from_slice(&((tgt - addend) as u64).to_le_bytes());
                    u32_of(image.len() as i128 - 14 + addend - ploc)
                }
            }
            // https://github.com/ARM-software/abi-aa/blob/main/aaelf64/aaelf64.rst for definitions of relocations
            R_AARCH64_ADR_PREL_PG_HI21 => {
                let rel_pg = (tgt & !0xFFF) - (ploc & !0xFFF);
                instr | (getbits(rel_pg, 12, 13) << 29) | (getbits(rel_pg, 14, 32) << 5)
            }
            R_AARCH64_ADD_ABS_LO12_NC => instr | (getbits(tgt, 0, 11) << 10),
            R_AARCH64_LDST16_ABS_LO12_NC => instr | (getbits(tgt, 1, 11) << 10),
            R_AARCH64_LDST32_ABS_LO12_NC => instr | (getbits(tgt, 2, 11) << 10),
            R_AARCH64_LDST64_ABS_LO12_NC => instr | (getbits(tgt, 3, 11) << 10),
            R_AARCH64_LDST128_ABS_LO12_NC => instr | (getbits(tgt, 4, 11) << 10),
            R_AARCH64_CALL26 | R_AARCH64_JUMP26 => {
                if -(1i128 << 25) <= tgt - ploc - base
                    && tgt - ploc - base <= ((1i128 << 25) - 1) * 4
                {
                    instr | getbits(tgt - ploc - base, 2, 27)
                } else {
                    // create trampoline:         LDR x17, 8  BR x17
                    let pad = (4 - image.len() % 4) % 4;
                    image.extend(std::iter::repeat_n(0u8, pad));
                    image.extend_from_slice(&0x58000051u32.to_le_bytes());
                    image.extend_from_slice(&0xD61F0220u32.to_le_bytes());
                    image.extend_from_slice(&(tgt as u64).to_le_bytes());
                    instr | getbits(image.len() as i128 - ploc - 16, 2, 27)
                }
            }
            t => panic!("NotImplementedError: Encountered unknown relocation type {t}"),
        };
        image[p..p + 4].copy_from_slice(&v.to_le_bytes());
    }
    image
}

/// The sections by name, for callers that look one up
pub fn by_name(sections: &[ElfSection]) -> HashMap<&str, &ElfSection> {
    sections.iter().map(|s| (s.name.as_str(), s)).collect()
}
