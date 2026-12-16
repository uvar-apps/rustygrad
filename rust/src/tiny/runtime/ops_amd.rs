//! Port of `tinygrad/runtime/ops_amd.py`. So far: a program's image and launch data from its code object
//! (`AMDProgramData`, `_amd_program_image`).

use super::support::elf::elf_loader;

/// `AMDProgramData`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AMDProgramData {
    pub desc_offset: u64,
    pub entry_point_offset: u64,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    pub wave32: bool,
    pub private_segment_size: u32,
    pub group_segment_size: u32,
    pub kernargs_segment_size: u32,
    pub enable_dispatch_ptr: u32,
    pub enable_private_segment_sgpr: u32,
}

/// `hsa.AMD_KERNEL_CODE_PROPERTIES_ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER` and `..._DISPATCH_PTR`
const ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER: u32 = 1;
const ENABLE_SGPR_DISPATCH_PTR: u32 = 2;
/// `R_AMDGPU_REL64`
const R_AMDGPU_REL64: u32 = 5;

/// `_amd_program_image(dev, lib)`: the code object laid out and relocated, padded to whole dwords, and its kernel
/// descriptor's launch data. `lds_size_in_kb` is the device's (`iface.props`), `gfx_major` its `target[0]`.
pub fn amd_program_image(
    lds_size_in_kb: u32,
    gfx_major: u32,
    lib: &[u8],
) -> (AMDProgramData, Vec<u8>) {
    let (mut image, sections, relocs) = elf_loader(lib, 1, &[], None);
    let rodata = sections
        .iter()
        .find(|sh| sh.name == ".rodata")
        .unwrap()
        .header
        .sh_addr;
    for (off, sym, typ, addend) in relocs {
        assert!(typ == R_AMDGPU_REL64, "unknown AMD reloc {typ}");
        let o = off as usize;
        let v = (sym as i128 - off as i128 + addend as i128) as i64;
        image[o..o + 8].copy_from_slice(&v.to_le_bytes());
    }
    // amdgpu_kd.llvm_amdhsa_kernel_descriptor_t, 64 bytes
    let d = &image[rodata as usize..rodata as usize + 64];
    let u32_at = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
    let group_segment_fixed_size = u32_at(0);
    let private_segment_fixed_size = u32_at(4);
    let kernarg_size = u32_at(8);
    let kernel_code_entry_byte_offset = i64::from_le_bytes(d[16..24].try_into().unwrap());
    let (rsrc3, rsrc1, rsrc2) = (u32_at(44), u32_at(48), u32_at(52));
    let kernel_code_properties = u16::from_le_bytes(d[56..58].try_into().unwrap()) as u32;
    let lds = group_segment_fixed_size.div_ceil(512) & 0x1FF;
    if lds > (lds_size_in_kb * 1024) / 512 {
        panic!("RuntimeError: Too many resources requested: group_segment_size");
    }
    let data = AMDProgramData {
        desc_offset: rodata,
        entry_point_offset: (rodata as i64 + kernel_code_entry_byte_offset) as u64,
        // priv=1 on gfx11 for cwsr
        rsrc1: rsrc1 | if gfx_major == 11 { 1 << 20 } else { 0 },
        rsrc2: rsrc2 | (lds << 15),
        rsrc3,
        wave32: kernel_code_properties & 0x400 != 0,
        private_segment_size: private_segment_fixed_size,
        group_segment_size: group_segment_fixed_size,
        kernargs_segment_size: kernarg_size,
        enable_dispatch_ptr: kernel_code_properties & ENABLE_SGPR_DISPATCH_PTR,
        enable_private_segment_sgpr: kernel_code_properties & ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER,
    };
    // the program is uploaded as whole dwords
    image.resize(image.len().div_ceil(4) * 4, 0);
    (data, image)
}
