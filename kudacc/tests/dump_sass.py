#!/usr/bin/env python3
"""Dump sm_87 SASS from a cubin without nvdisasm.

Field positions are taken from nv_sass.c (encoder) and cross-checked against
nv_emu.c (independent decoder), so this reads the same bits the hardware does.
Unknown opcodes print raw rather than aborting, which keeps SHFL/BAR/LDS/STS
visible even though the host emulator does not model them.

  dump_sass.py <cubin> <kernel-name> [--raw]
"""
import struct
import sys

OPS = {
    0x002: "MOV", 0x021: "FADD", 0x020: "FMUL", 0x023: "FFMA", 0x009: "FMNMX",
    0x00b: "FSETP", 0x024: "IMAD", 0x025: "IMAD.WIDE", 0x010: "IADD3",
    0x017: "IMNMX", 0x00c: "ISETP", 0x012: "LOP3", 0x019: "SHF", 0x007: "SEL",
    0x108: "MUFU", 0x105: "F2I", 0x106: "I2F", 0x107: "FRND", 0x119: "S2R",
    0x005: "CS2R", 0x0b9: "ULDC", 0x082: "UMOV", 0x1c2: "R2UR",
    0x181: "LDG", 0x186: "STG", 0x184: "LDS", 0x188: "STS", 0x182: "LDC",
    0x1a8: "ATOMG", 0x189: "SHFL", 0x11d: "BAR", 0x192: "MEMBAR",
    0x037: "IMMA", 0x038: "IMMA.8",
    0x148: "WARPSYNC", 0x147: "BRA", 0x14d: "EXIT", 0x155: "BCLEAR",
    0x156: "BMOV", 0x141: "BSYNC", 0x142: "BREAK", 0x145: "BSSY", 0x118: "NOP",
}
MUFU = {0: "COS", 1: "SIN", 2: "EX2", 3: "LG2", 4: "RCP", 5: "RSQ", 8: "SQRT"}
ICMP = {0: "F", 1: "LT", 2: "EQ", 3: "LE", 4: "GT", 5: "NE", 6: "GE", 7: "T"}


def fld(w, lo, hi):
    v = int.from_bytes(w, "little")
    return (v >> lo) & ((1 << (hi - lo)) - 1)


def sections(blob):
    assert blob[:4] == b"\x7fELF", "not an ELF"
    is64 = blob[4] == 2
    assert is64, "expected ELF64"
    e_shoff = struct.unpack_from("<Q", blob, 0x28)[0]
    e_shentsize = struct.unpack_from("<H", blob, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", blob, 0x3C)[0]
    e_shstrndx = struct.unpack_from("<H", blob, 0x3E)[0]
    hdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        name, typ, flags, addr, offset, size = struct.unpack_from("<IIQQQQ", blob, off)
        hdrs.append((name, typ, offset, size))
    strtab_off = hdrs[e_shstrndx][2]
    out = {}
    for name, typ, offset, size in hdrs:
        end = blob.index(b"\0", strtab_off + name)
        out[blob[strtab_off + name:end].decode()] = (offset, size)
    return out


def regstr(w, lo, neg, abs_):
    r = fld(w, lo, lo + 8)
    if r == 255:
        return "RZ"
    s = "R%d" % r
    if fld(w, abs_, abs_ + 1):
        s = "|" + s + "|"
    if fld(w, neg, neg + 1):
        s = "-" + s
    return s


def disasm(w, idx):
    op9, form = fld(w, 0, 9), fld(w, 9, 12)
    g, ginv = fld(w, 12, 15), fld(w, 15, 16)
    guard = "" if g == 7 else ("@%sP%d " % ("!" if ginv else "", g))
    name = OPS.get(op9, "OP%03x" % op9)
    # memory access width lives in bits 73..76 (set_mem_access)
    if op9 in (0x181, 0x186, 0x184, 0x188):
        name += {0: ".U8", 1: ".I8", 2: ".U16", 3: ".I16",
                 4: "", 5: ".64", 6: ".128"}.get(fld(w, 73, 76),
                                                ".?%d" % fld(w, 73, 76))
    dst = fld(w, 16, 24)
    s0 = regstr(w, 24, 72, 73)
    if form == 1:
        s1 = regstr(w, 32, 62, 63)
        s2 = regstr(w, 64, 75, 74)
    elif form == 4:
        s1 = "0x%x" % fld(w, 32, 64)
        s2 = regstr(w, 64, 75, 74)
    elif form == 5:
        s1 = "c[0x%x][0x%x]" % (fld(w, 54, 59), fld(w, 38, 54))
        s2 = regstr(w, 64, 75, 74)
    elif form in (2, 3):
        s1 = regstr(w, 64, 75, 74)
        s2 = "0x%x" % fld(w, 32, 64) if form == 2 else "cb"
    else:
        s1 = s2 = "?"

    extra = ""
    if op9 == 0x108:
        extra = "." + MUFU.get(fld(w, 74, 80), "?%d" % fld(w, 74, 80))
        body = "R%d, %s" % (dst, s1)
    elif op9 in (0x00c, 0x00b):
        pd = fld(w, 81, 84)
        cmpop = fld(w, 76, 79) if op9 == 0x00c else fld(w, 76, 80)
        extra = "." + ICMP.get(cmpop, str(cmpop))
        body = "P%d, %s, %s" % (pd, s0, s1)
    elif op9 == 0x007:
        body = "R%d, %s, %s, P%d" % (dst, s0, s1, fld(w, 87, 90))
    elif op9 == 0x147:
        rel = fld(w, 34, 82)
        if rel & (1 << 47):
            rel -= 1 << 48
        body = "@0x%x" % (idx + 1 + rel // 4)
    elif op9 == 0x145:
        rel = fld(w, 34, 64)
        if rel & (1 << 29):
            rel -= 1 << 30
        body = "B%d, @0x%x" % (fld(w, 16, 20), idx + 1 + rel // 4)
    elif op9 == 0x141:
        body = "B%d" % fld(w, 16, 20)
    elif op9 == 0x155:
        body = "B%d, B%d" % (fld(w, 16, 24), fld(w, 24, 28))
    elif op9 == 0x119:
        body = "R%d, SR[%d]" % (dst, fld(w, 72, 80))
    elif op9 == 0x002:
        body = "R%d, %s" % (dst, s1)
    elif op9 == 0x021:
        body = "R%d, %s, %s" % (dst, s0, s2 if form == 2 else s1)
    elif op9 in (0x020, 0x009, 0x017):
        body = "R%d, %s, %s" % (dst, s0, s1)
    elif op9 in (0x023, 0x024, 0x025, 0x010, 0x012, 0x019):
        body = "R%d, %s, %s, %s" % (dst, s0, s1, s2)
    elif op9 in (0x181, 0x186):
        if op9 == 0x186:
            body = "[R%d+0x%x], R%d" % (fld(w, 24, 32), fld(w, 40, 64),
                                        fld(w, 32, 40))
        else:
            body = "R%d, [R%d+0x%x]" % (dst, fld(w, 24, 32), fld(w, 40, 64))
    else:
        body = "R%d, %s, %s, %s" % (dst, s0, s1, s2)

    ctrl = "delay=%d wr=%d rd=%d wt=0x%02x" % (
        fld(w, 105, 109), fld(w, 110, 113), fld(w, 113, 116), fld(w, 116, 122))
    return "%04x  %s%s %s   ; %s" % (idx * 16, guard, name + extra, body, ctrl)


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    blob = open(sys.argv[1], "rb").read()
    sec = sections(blob)
    key = ".text." + sys.argv[2]
    if key not in sec:
        print("no %s; have: %s" % (key, [k for k in sec if k.startswith(".text.")][:8]))
        return 1
    off, size = sec[key]
    raw = "--raw" in sys.argv
    for i in range(size // 16):
        w = blob[off + i * 16: off + i * 16 + 16]
        if raw:
            print("%04x  %s" % (i * 16, " ".join("%08x" % x for x in struct.unpack("<4I", w))))
        else:
            print(disasm(w, i))
    return 0


if __name__ == "__main__":
    sys.exit(main())