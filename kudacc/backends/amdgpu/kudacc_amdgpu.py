#!/usr/bin/env python3
"""kudacc-amdgpu: preprocessed CUDA TU -> gfx1151 KUDA image.
Uses an installed LLVM >= 23 with AMDGPU support (clang -cc1 HIP device mode,
llvm-mc, llvm-readelf)."""
import os, re, struct, subprocess, sys, tempfile, shutil

MAGIC = 0x4751314B
VERSION = 1
ARCH = 1151
NAME_MAX = 128
MAX_PARAMS = 32
MAX_HIDDEN = 16

HID = {
 'hidden_block_count_x':0,'hidden_block_count_y':1,'hidden_block_count_z':2,
 'hidden_group_size_x':3,'hidden_group_size_y':4,'hidden_group_size_z':5,
 'hidden_remainder_x':6,'hidden_remainder_y':7,'hidden_remainder_z':8,
 'hidden_global_offset_x':9,'hidden_global_offset_y':10,'hidden_global_offset_z':11,
 'hidden_dynamic_lds_size':12,'hidden_grid_dims':13,
}
KNAME = {v:k for k,v in HID.items()}

def die(msg):
    sys.stderr.write('kudacc-amdgpu: ' + msg + '\n'); sys.exit(1)

def find_llvm():
    env = os.environ.get('KUDACC_AMDGPU_LLVM')
    cands = []
    if env: cands.append(env)
    if shutil.which('kudacc-llvm'):
        cands.append(os.path.dirname(shutil.which('kudacc-llvm')))
    cands += ['/opt/homebrew/opt/llvm@23/bin', '/opt/homebrew/opt/llvm/bin',
              '/opt/homebrew/Cellar/llvm/23.1.6/bin',
              '/usr/lib/llvm-23/bin', '/usr/lib/llvm-22/bin', '/usr/lib/llvm-21/bin',
              '/usr/local/bin', '/usr/bin']
    for d in cands:
        cl = None
        for n in ('clang', 'clang-23', 'clang-22', 'clang-21'):
            p = os.path.join(d, n)
            if os.path.isfile(p) and os.access(p, os.X_OK): cl = p; break
        mc = os.path.join(d, 'llvm-mc'); re_ = os.path.join(d, 'llvm-readelf')
        if cl and os.path.isfile(mc) and os.path.isfile(re_):
            return d, cl, mc, re_
    die('no LLVM toolchain with AMDGPU gfx1151 support found (set KUDACC_AMDGPU_LLVM)')

def run(cmd, out=None):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        sys.stderr.write(' '.join(cmd) + '\n')
        sys.stderr.write(r.stdout.decode('utf-8','replace') + r.stderr.decode('utf-8','replace'))
        die('command failed')
    if out is not None:
        open(out,'wb').write(r.stdout)
    return r.stdout.decode('utf-8','replace')

def parse_meta(yaml):
    # Parse the small subset of llvm-readelf YAML for amdhsa.kernels.
    lines = yaml.splitlines()
    try:
        start = lines.index('amdhsa.kernels:')
    except ValueError:
        die('no amdhsa.kernels metadata')
    kernels = []
    cur = None; arg = None; in_args = False
    for ln in lines[start+1:]:
        if ln.startswith('  - .args:'):
            if cur is not None: kernels.append(cur)
            cur = {'args': []}; in_args = True; arg = None
            continue
        if cur is None: continue
        if ln.startswith('    .'):
            if in_args and arg is not None:
                cur['args'].append(arg); arg = None
            in_args = False
            m = re.match(r'^    \.([A-Za-z0-9_]+):\s*(.*)$', ln)
            if m:
                k, v = m.group(1), m.group(2).strip()
                if v.startswith("'") and v.endswith("'"): v = v[1:-1]
                cur[k] = v
            continue
        if ln.startswith('      - '):
            if arg is not None: cur['args'].append(arg)
            arg = {}
            rest = ln[8:]
            m = re.match(r'\.([A-Za-z0-9_]+):\s*(.*)$', rest)
            if m: arg[m.group(1)] = m.group(2).strip()
            continue
        if arg is not None and in_args:
            m = re.match(r'^        \.([A-Za-z0-9_]+):\s*(.*)$', ln)
            if m: arg[m.group(1)] = m.group(2).strip()
    if cur is not None:
        if in_args and arg is not None: cur['args'].append(arg)
        kernels.append(cur)
    if not kernels: die('empty kernel metadata')
    return kernels

def parse_asm_info(s):
    # extract .amdhsa_kernel directive blocks and code length comments
    info = {}
    cur = None
    for ln in s.splitlines():
        m = re.match(r'^\s*\.amdhsa_kernel\s+(\S+)', ln)
        if m:
            cur = {}; info[m.group(1)] = cur; continue
        if cur is not None:
            if '.end_amdhsa_kernel' in ln:
                cur = None; continue
            m = re.match(r'^\s*\.amdhsa_([A-Za-z0-9_]+)\s+(.*)$', ln)
            if m:
                k, v = m.group(1), m.group(2).strip()
                if k in ('group_segment_fixed_size','private_segment_fixed_size',
                         'kernarg_size','user_sgpr_count','wavefront_size32',
                         'system_sgpr_workgroup_id_x','system_sgpr_workgroup_id_y',
                         'system_sgpr_workgroup_id_z','system_vgpr_workitem_id',
                         'next_free_vgpr','next_free_sgpr','reserve_vcc',
                         'float_round_mode_32','float_round_mode_16_64',
                         'float_denorm_mode_32','float_denorm_mode_16_64',
                         'dx10_clamp','ieee_mode','fp16_overflow',
                         'workgroup_processor_mode','memory_ordered',
                         'forward_progress','shared_vgpr_count',
                         'enable_private_segment','uses_dynamic_stack'):
                    try: cur[k] = int(v, 0)
                    except ValueError: pass
    return info

def parse_elf(data):
    if data[:4] != b'\x7fELF' or data[4] != 2:
        die('not ELF64')
    e_shoff, = struct.unpack_from('<Q', data, 0x28)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from('<HHH', data, 0x3a)
    shdrs = []
    for i in range(e_shnum):
        off = e_shoff + i*e_shentsize
        sh = struct.unpack_from('<IIQQQQIIQQ', data, off)
        shdrs.append(sh)
    def shstr(idx):
        sh = shdrs[e_shstrndx]; base = sh[4]; end = base + sh[5]
        st = data[base:end]
        return st[idx:st.index(b'\0', idx)].decode()
    text = None; symtab = None; strtab = None
    for i, sh in enumerate(shdrs):
        nm = shstr(sh[0])
        if nm == '.text': text = (i, sh)
        elif nm == '.symtab': symtab = sh
        elif nm == '.strtab': strtab = sh
    if text is None or symtab is None or strtab is None:
        die('missing .text/.symtab/.strtab')
    ti, tsh = text
    tbase = tsh[4]; tsize = tsh[5]
    syms = {}
    sb = symtab[4]; ss = symtab[5]; sl = symtab[9]
    strbase = strtab[4]
    for off in range(sb, sb+ss, sl):
        nameidx, info, other, shndx, value, size = struct.unpack_from('<IBBHQQ', data, off)
        if shndx != ti or size == 0: continue
        if (info & 0xf) != 2: continue
        end = data.index(b'\0', strbase+nameidx)
        name = data[strbase+nameidx:end].decode()
        syms[name] = (value, size)
    return data[tbase:tbase+tsize], syms

def main():
    args = sys.argv[1:]
    if not args: die('usage: kudacc-amdgpu <preprocessed.i> -o <out.gfx1151> [-v] [-keep]')
    src = None; out = None; keep = False; verbose = False
    i = 0
    while i < len(args):
        a = args[i]
        if a == '-o' and i+1 < len(args): out = args[i+1]; i += 2
        elif a == '-v': verbose = True; i += 1
        elif a == '-keep': keep = True; i += 1
        elif a.startswith('-I') or a.startswith('--'): i += 1
        elif src is None: src = a; i += 1
        else: die('unexpected argument ' + a)
    if src is None or out is None: die('usage: kudacc-amdgpu <preprocessed.i> -o <out.gfx1151>')
    llvm_dir, clang, mc, readelf = find_llvm()
    resdir = subprocess.check_output([clang, '-print-resource-dir']).decode().strip()
    try: aux = subprocess.check_output([clang, '-print-target-triple'], stderr=subprocess.DEVNULL).decode().strip()
    except Exception: aux = ''
    work = tempfile.mkdtemp(prefix='kudacc-amdgpu.')
    try:
        spath = os.path.join(work, 'kernels.s')
        opath = os.path.join(work, 'kernels.o')
        cc1 = [clang, '-cc1', '-triple', 'amdgcn-amd-amdhsa']
        if aux: cc1 += ['-aux-triple', aux]
        cc1 += ['-O2', '-S', '-main-file-name', os.path.basename(src),
                '-fcuda-is-device', '-target-cpu', 'gfx1151',
                '-resource-dir', resdir, '-o', spath, '-x', 'hip', src]
        if verbose: sys.stderr.write('#$ ' + ' '.join(cc1) + '\n')
        run(cc1)
        asm = open(spath).read()
        if verbose: sys.stderr.write('#$ %s -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -filetype=obj\n' % mc)
        run([mc, '-triple=amdgcn-amd-amdhsa', '-mcpu=gfx1151', '-filetype=obj', spath, '-o', opath])
        yaml = run([readelf, '-n', opath])
        if not keep: pass
        else:
            for f in (spath, opath):
                shutil.copyfile(f, os.path.basename(f))
        obj = open(opath, 'rb').read()
        text, syms = parse_elf(obj)
        metas = parse_meta(yaml)
        ainfo = parse_asm_info(asm)
        recs = []
        payload = bytearray()
        base_hdr = 40
        rec_fmt = '<128sIIIIIIIIIIHHHH' + ('HHHH' * MAX_PARAMS) + ('HHHH' * MAX_HIDDEN)
        rec_size = struct.calcsize(rec_fmt)
        # verify pack size separately below; we build each record bytes
        rec_blob = bytearray()
        for k in metas:
            name = k.get('name','')
            if name not in syms:
                die('kernel %s not found in object symbols' % name)
            off, sz = syms[name]
            code = text[off:off+sz]
            words = (len(code) + 3)//4
            code += b'\0' * (words*4 - len(code))
            ai = ainfo.get(name, {})
            vgpr = int(k.get('vgpr_count','0'))
            vgprs = max(0, (vgpr - 1)//8) if vgpr > 0 else 0
            vgprs = min(vgprs, 0x3f)
            fmode = ai.get('float_round_mode_32',0) | (ai.get('float_round_mode_16_64',0)<<2) \
                  | (ai.get('float_denorm_mode_32',3)<<4) | (ai.get('float_denorm_mode_16_64',3)<<6)
            rsrc1 = vgprs | (fmode<<12) | (ai.get('dx10_clamp',1)<<21) \
                  | (ai.get('ieee_mode',1)<<23) | (ai.get('fp16_overflow',0)<<26) \
                  | (ai.get('workgroup_processor_mode',1)<<29) | (ai.get('memory_ordered',1)<<30) \
                  | (ai.get('forward_progress',1)<<31)
            user_sgpr = ai.get('user_sgpr_count',2)
            gseg = int(k.get('group_segment_fixed_size','0'))
            pseg = int(k.get('private_segment_fixed_size','0'))
            lds_blocks = (gseg + 511)//512 if gseg else 0
            if lds_blocks > 0x7f: lds_blocks = 0x7f
            rsrc2 = ((1 if pseg else 0) | (user_sgpr<<1)
                     | (ai.get('system_sgpr_workgroup_id_x',0)<<7)
                     | (ai.get('system_sgpr_workgroup_id_y',0)<<8)
                     | (ai.get('system_sgpr_workgroup_id_z',0)<<9)
                     | (ai.get('system_vgpr_workitem_id',0)<<11)
                     | (lds_blocks<<15))
            pref = min(63, (len(code) + 127)//128)
            rsrc3 = (pref << 4) | (ai.get('shared_vgpr_count',0) & 0xf)
            params = []; hidden = []
            for a in k.get('args', []):
                vk = a.get('value_kind','by_value')
                aoff = int(a.get('offset','0')); asz = int(a.get('size','0'))
                if vk.startswith('hidden_'):
                    if vk not in HID:
                        if verbose: sys.stderr.write('kudacc-amdgpu: %s: unknown %s\n' % (name, vk))
                        continue
                    hidden.append((aoff, asz, HID[vk], 0))
                else:
                    isptr = 1 if (vk == 'global_buffer' or a.get('address_space') == 'global') else 0
                    params.append((len(params), aoff, asz, isptr))
            nparams = len(params); nhidden = len(hidden)
            if nparams > MAX_PARAMS or nhidden > MAX_HIDDEN:
                die('too many params for %s' % name)
            code_off = base_hdr + len(recs)*rec_size + 0  # fixed later after all records
            recs.append({
                'name': name, 'code': code, 'words': words,
                'rsrc1': rsrc1, 'rsrc2': rsrc2, 'rsrc3': rsrc3,
                'kernarg_size': int(k.get('kernarg_segment_size','0')),
                'shared_size': gseg, 'private_size': pseg,
                'max_workgroup': int(k.get('max_flat_workgroup_size','1024')),
                'nparams': nparams, 'nhidden': nhidden,
                'params': params, 'hidden': hidden,
            })
        # layout: header, records, code payloads (4-byte aligned)
        rec_size = 128 + 4*9 + 2*4 + 8*MAX_PARAMS + 8*MAX_HIDDEN
        # 128 name + 9 u32? fields: code_offset,code_words,rsrc1,rsrc2,rsrc3,kernarg_size,shared_size,private_size,max_workgroup = 9
        hdr_size = 32
        cur = hdr_size + rec_size * len(recs)
        out_recs = bytearray()
        for r in recs:
            while cur % 4: cur += 1
            r['code_offset'] = cur
            cur += len(r['code'])
            nm = r['name'].encode()[:NAME_MAX-1]
            nm = nm + b'\0'*(NAME_MAX-len(nm))
            b = bytearray()
            b += struct.pack('<128s', nm)
            b += struct.pack('<9I', r['code_offset'], r['words'], r['rsrc1'], r['rsrc2'], r['rsrc3'],
                             r['kernarg_size'], r['shared_size'], r['private_size'], r['max_workgroup'])
            b += struct.pack('<HHHH', r['nparams'], r['nhidden'], 0, 0)
            for p in range(MAX_PARAMS):
                if p < len(r['params']):
                    b += struct.pack('<HHHH', *r['params'][p])
                else:
                    b += struct.pack('<HHHH', 0,0,0,0)
            for p in range(MAX_HIDDEN):
                if p < len(r['hidden']):
                    b += struct.pack('<HHHH', *r['hidden'][p])
                else:
                    b += struct.pack('<HHHH', 0,0,0,0)
            if len(b) != rec_size: die('internal rec size %d != %d' % (len(b), rec_size))
            out_recs += b
        total = cur
        img = bytearray()
        img += struct.pack('<8I', MAGIC, VERSION, ARCH, len(recs), total, hdr_size, 0, 0)
        img += out_recs
        for r in recs:
            while len(img) < r['code_offset']: img += b'\0'
            img += r['code']
        assert len(img) == total
        open(out, 'wb').write(img)
        if verbose:
            sys.stderr.write('# kudacc-amdgpu: %d kernels, %d bytes -> %s\n' % (len(recs), total, out))
    finally:
        shutil.rmtree(work, ignore_errors=True)

if __name__ == '__main__':
    main()
