#!/usr/bin/env python3
"""Generate src/d3d12_abi.kc (COM vtable slots and GUIDs) from the Windows SDK / mingw-w64 headers.
usage: python3 tools/gen_d3d12_abi.py [include dir]      default: /usr/x86_64-w64-mingw32/include/"""
import re, struct, sys
inc = (sys.argv[1] if len(sys.argv) > 1 else '/usr/x86_64-w64-mingw32/include/').rstrip('/') + '/'

def vtbl(hdr, iface):
    t = open(inc + hdr).read()
    m = re.search(r'typedef struct ' + iface + r'Vtbl\s*\{(.*?)\}\s*' + iface + r'Vtbl;', t, re.S)
    return re.findall(r'\(STDMETHODCALLTYPE\s*\*\s*(\w+)\)', m.group(1)) if m else None

need = {
    ('d3d12.h', 'ID3D12Device'): ['CreateCommandQueue', 'CreateCommandAllocator', 'CreateComputePipelineState', 'CreateCommandList', 'CreateRootSignature', 'CreateCommittedResource', 'CreateFence', 'GetDeviceRemovedReason'],
    ('d3d12.h', 'ID3D12CommandQueue'): ['ExecuteCommandLists', 'Signal'],
    ('d3d12.h', 'ID3D12CommandAllocator'): ['Reset'],
    ('d3d12.h', 'ID3D12GraphicsCommandList'): ['Close', 'Reset', 'ResourceBarrier', 'SetPipelineState', 'SetComputeRootSignature', 'SetComputeRoot32BitConstants', 'SetComputeRootUnorderedAccessView', 'Dispatch', 'CopyBufferRegion', 'ClearState'],
    ('d3d12.h', 'ID3D12Resource'): ['Map', 'Unmap', 'GetGPUVirtualAddress'],
    ('d3d12.h', 'ID3D12Fence'): ['GetCompletedValue', 'SetEventOnCompletion'],
    ('dxgi.h', 'IDXGIFactory1'): ['EnumAdapters1'],
    ('dxgi.h', 'IDXGIAdapter1'): ['GetDesc1'],
    ('d3dcommon.h', 'ID3D10Blob'): ['GetBufferPointer', 'GetBufferSize'],
}
out = ['// d3d12_abi.kc -- GENERATED from the Windows SDK headers (mingw-w64 d3d12.h, dxgi.h, d3dcommon.h) by tools/gen_d3d12_abi.py: COM vtable slots and GUIDs.',
       '// Do not edit by hand; regenerate with: python3 tools/gen_d3d12_abi.py [include dir]', '']
for (h, i), ms in need.items():
    names = vtbl(h, i)
    assert names, (h, i)
    out.append(f'// {i}: {len(names)} methods')
    for m in ms:
        assert m in names, (i, m)
        out.append(f'const VT_{i}_{m} = {names.index(m)};')
    out.append('')
out += ['const VT_IUnknown_Release = 2;', '']

def guid_bytes(name):
    for h in ['d3d12.h', 'dxgi.h', 'd3dcommon.h']:
        t = open(inc + h).read()
        m = re.search(r'DEFINE_GUID\(\s*' + name + r'\s*,\s*(0x[0-9a-fA-F]+)\s*,\s*(0x[0-9a-fA-F]+)\s*,\s*(0x[0-9a-fA-F]+)\s*,((?:\s*0x[0-9a-fA-F]+\s*,?){8})\)', t)
        if m:
            rest = [int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]+', m.group(4))]
            return struct.pack('<IHH', int(m.group(1), 16), int(m.group(2), 16), int(m.group(3), 16)) + bytes(rest)
        iface = name[4:]
        mm = re.search(r'MIDL_INTERFACE\("([0-9a-fA-F-]+)"\)\s*' + iface + r'\b', t)
        if mm:
            b = bytes.fromhex(mm.group(1).replace('-', ''))
            return struct.pack('<IHH', struct.unpack('>I', b[0:4])[0], struct.unpack('>H', b[4:6])[0], struct.unpack('>H', b[6:8])[0]) + b[8:16]
    raise SystemExit('no GUID for ' + name)

for g in ['IID_ID3D12Device', 'IID_ID3D12CommandQueue', 'IID_ID3D12CommandAllocator', 'IID_ID3D12GraphicsCommandList', 'IID_ID3D12Fence',
          'IID_ID3D12Resource', 'IID_ID3D12RootSignature', 'IID_ID3D12PipelineState', 'IID_IDXGIFactory1']:
    raw = guid_bytes(g)
    out.append(f'fn {g.lower()}() -> *u8 {{ let g = alloc(16) as *u8; ' + ' '.join(f'g[{k}] = {raw[k]};' for k in range(16)) + ' return g; }')
open('src/d3d12_abi.kc', 'w').write('\n'.join(out) + '\n')
print('wrote src/d3d12_abi.kc')
