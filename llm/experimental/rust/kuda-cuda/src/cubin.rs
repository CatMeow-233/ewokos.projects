//! Kernel parameter sizes from a cubin (ELF) image.
//!
//! Recording a launch needs the byte size of every argument, which
//! `kuLaunchKernel` does not receive.  When the driver cannot be asked
//! (`cuFuncGetParamInfo`, CUDA 12.4+), the sizes come from the per-kernel
//! `.nv.info.<name>` sections: one `EIATTR_KPARAM_INFO` attribute per
//! parameter.  The decoding follows kuda/libs/kuda/src/cubin.c, except that
//! the two pointee fields are ignored instead of required to be 0: nvcc 13.5
//! fills them for sm_120.  A kernel whose table has a gap, a
//! repeated ordinal or an unknown encoding is left out: its launches are
//! issued directly, never guessed.
//!
//! Fatbin containers are not opened (the files the engine loads are plain
//! cubins from `nvcc -cubin`); a non-ELF image simply yields no table.

use std::collections::HashMap;

const SHT_CUDA_INFO: u32 = 0x7000_0000;
const EM_CUDA: u16 = 190;
const EIATTR_KPARAM_INFO: u8 = 0x17;
const MAX_PARAMS: usize = 256;

fn rd16(d: &[u8], o: usize) -> Option<u16> {
    let b = d.get(o..o.checked_add(2)?)?;
    Some(u16::from_le_bytes([b[0], b[1]]))
}

fn rd32(d: &[u8], o: usize) -> Option<u32> {
    let b = d.get(o..o.checked_add(4)?)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn rd64(d: &[u8], o: usize) -> Option<u64> {
    let b = d.get(o..o.checked_add(8)?)?;
    let mut a = [0u8; 8];
    a.copy_from_slice(b);
    Some(u64::from_le_bytes(a))
}

/// Parameter sizes in ordinal order, per kernel name.
pub type ParamTable = HashMap<String, Vec<u16>>;

/// Parses the parameter tables of every kernel in `image`.  Returns an empty
/// table for anything that is not a 64-bit little-endian CUDA ELF image.
pub fn param_table(image: &[u8]) -> ParamTable {
    parse(image).unwrap_or_default()
}

fn parse(d: &[u8]) -> Option<ParamTable> {
    if d.len() < 64 || &d[0..4] != b"\x7fELF" || d[4] != 2 || d[5] != 1 {
        return None;
    }
    if rd16(d, 18)? != EM_CUDA {
        return None;
    }
    let shoff = usize::try_from(rd64(d, 40)?).ok()?;
    let shentsize = rd16(d, 58)? as usize;
    let shnum = rd16(d, 60)? as usize;
    let shstrndx = rd16(d, 62)? as usize;
    if shentsize < 64 || shnum == 0 || shstrndx >= shnum {
        return None;
    }
    let sec = |i: usize| -> Option<(u32, u32, usize, usize)> {
        let h = shoff.checked_add(i.checked_mul(shentsize)?)?;
        let name = rd32(d, h)?;
        let ty = rd32(d, h + 4)?;
        let off = usize::try_from(rd64(d, h + 24)?).ok()?;
        let size = usize::try_from(rd64(d, h + 32)?).ok()?;
        Some((name, ty, off, size))
    };
    let (_, _, str_off, str_size) = sec(shstrndx)?;
    let strtab = d.get(str_off..str_off.checked_add(str_size)?)?;
    let name_of = |o: u32| -> Option<&str> {
        let s = strtab.get(o as usize..)?;
        let end = s.iter().position(|&b| b == 0)?;
        std::str::from_utf8(&s[..end]).ok()
    };
    let mut out = ParamTable::new();
    for i in 0..shnum {
        let (nm, ty, off, size) = sec(i)?;
        if ty != SHT_CUDA_INFO {
            continue;
        }
        let name = match name_of(nm) {
            Some(n) => n,
            None => continue,
        };
        let kernel = match name.strip_prefix(".nv.info.") {
            Some(k) if !k.is_empty() => k,
            _ => continue,
        };
        let body = match d.get(off..off.checked_add(size)?) {
            Some(b) => b,
            None => continue,
        };
        if let Some(t) = kernel_params(body) {
            out.insert(kernel.to_string(), t);
        }
    }
    Some(out)
}

/// Decodes one `.nv.info.<kernel>` attribute list into ordinal-ordered sizes.
/// `None` when the list is malformed or the table is not dense.
pub fn kernel_params(p: &[u8]) -> Option<Vec<u16>> {
    let mut sizes: Vec<u16> = Vec::new();
    let mut seen = 0usize;
    let mut pos = 0usize;
    while pos < p.len() {
        let fmt = *p.get(pos)?;
        let id = *p.get(pos + 1)?;
        pos += 2;
        match fmt {
            1 => pos += 2,
            2 | 3 => {
                rd16(p, pos)?;
                pos += 2;
            }
            4 => {
                let len = rd16(p, pos)? as usize;
                pos += 2;
                if len % 4 != 0 {
                    return None;
                }
                let v = p.get(pos..pos + len)?;
                if id == EIATTR_KPARAM_INFO {
                    if len % 12 != 0 {
                        return None;
                    }
                    for e in v.chunks_exact(12) {
                        let w1 = rd32(e, 4)?;
                        let w2 = rd32(e, 8)?;
                        let ordinal = (w1 & 0xffff) as usize;
                        // w2: bits 0-7 log2 of the pointee's alignment, 8-11
                        // the pointee's address space, 12-16 the constant bank
                        // (0x1f), 17 the parameter space (0 = constant bank),
                        // 18-31 the size.  nvcc 13.5 fills the pointee fields
                        // of every pointer (0x500 for "any space"), older
                        // compilers leave them 0; neither changes the layout.
                        if (w2 >> 12) & 0x3f != 0x1f {
                            return None;
                        }
                        let size = (w2 >> 18) as u16;
                        if size == 0 || ordinal >= MAX_PARAMS {
                            return None;
                        }
                        if sizes.len() <= ordinal {
                            sizes.resize(ordinal + 1, 0);
                        }
                        if sizes[ordinal] != 0 {
                            return None;
                        }
                        sizes[ordinal] = size;
                        seen += 1;
                    }
                }
                pos += len;
            }
            _ => return None,
        }
    }
    if pos != p.len() || seen != sizes.len() {
        return None;
    }
    Some(sizes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kparam(ordinal: u16, offset: u16, size: u16) -> Vec<u8> {
        kparam_w2(ordinal, offset, (u32::from(size) << 18) | 0x1f000)
    }

    fn kparam_w2(ordinal: u16, offset: u16, w2: u32) -> Vec<u8> {
        let mut v = vec![4u8, EIATTR_KPARAM_INFO, 12, 0];
        v.extend_from_slice(&0u32.to_le_bytes());
        v.extend_from_slice(&(u32::from(ordinal) | (u32::from(offset) << 16)).to_le_bytes());
        v.extend_from_slice(&w2.to_le_bytes());
        v
    }

    #[test]
    fn dense_table_in_any_order() {
        let mut p = Vec::new();
        p.extend(kparam(2, 16, 4));
        p.extend([3u8, 0x19, 20, 0]); // CBANK_PARAM_SIZE, fmt 3
        p.extend(kparam(0, 0, 8));
        p.extend(kparam(1, 8, 8));
        assert_eq!(kernel_params(&p), Some(vec![8, 8, 4]));
    }

    /// The words nvcc 13.5 wrote for x_scatter_add (sm_120): pointers carry a
    /// pointee address space, scalars do not.
    #[test]
    fn pointee_fields_of_new_compilers_are_ignored() {
        let mut p = Vec::new();
        for (i, (offset, w2)) in
            [(0, 0x21f500), (8, 0x11f000), (12, 0x11f000), (16, 0x21f500), (24, 0x11f000), (28, 0x11f000), (32, 0x21f500)]
                .into_iter()
                .enumerate()
        {
            p.extend(kparam_w2(i as u16, offset, w2));
        }
        assert_eq!(kernel_params(&p), Some(vec![8, 4, 4, 8, 4, 4, 8]));
    }

    /// Another constant bank or parameter space is not the layout this layer
    /// copies: the kernel is left out.
    #[test]
    fn other_bank_or_space_is_rejected() {
        assert_eq!(kernel_params(&kparam_w2(0, 0, 0x20f000)), None);
        assert_eq!(kernel_params(&kparam_w2(0, 0, 0x23f000)), None);
        assert_eq!(kernel_params(&kparam_w2(0, 0, 0x21e000)), None);
    }

    #[test]
    fn gap_or_duplicate_is_rejected() {
        let mut gap = Vec::new();
        gap.extend(kparam(0, 0, 8));
        gap.extend(kparam(2, 16, 4));
        assert_eq!(kernel_params(&gap), None);
        let mut dup = Vec::new();
        dup.extend(kparam(0, 0, 8));
        dup.extend(kparam(0, 0, 8));
        assert_eq!(kernel_params(&dup), None);
    }

    #[test]
    fn truncated_or_unknown_format_is_rejected() {
        let p = kparam(0, 0, 8);
        assert_eq!(kernel_params(&p[..p.len() - 1]), None);
        assert_eq!(kernel_params(&[9, 1, 0, 0]), None);
    }

    #[test]
    fn large_by_value_struct_size() {
        assert_eq!(kernel_params(&kparam(0, 0, 256)), Some(vec![256]));
    }

    #[test]
    fn non_elf_gives_empty_table() {
        assert!(param_table(b"not an elf image at all, but long enough to pass the size check....").is_empty());
        assert!(param_table(&[]).is_empty());
    }

    /// The shipped sm_87 cubin: KUDA_CUDA_TEST_CUBIN, else the one of the
    /// projects checkout this crate sits in.
    #[test]
    fn shipped_cubin_vec_add() {
        let p = std::env::var("KUDA_CUDA_TEST_CUBIN").unwrap_or_else(|_| {
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../kuda/cubin/ops.cubin").to_string()
        });
        let d = match std::fs::read(p) {
            Ok(d) => d,
            Err(_) => return, // not inside a checkout: nothing to check
        };
        let t = param_table(&d);
        assert_eq!(t.get("vec_add"), Some(&vec![8, 8, 8, 4]));
        assert!(t.len() > 10);
    }
}
