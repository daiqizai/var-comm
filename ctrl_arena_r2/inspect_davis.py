"""Verify raw contiguous runs and crop provenance using DAVIS ZIP directories only."""
import io
import json
import struct
import subprocess
import zipfile
import numpy as np
import dataset_r2 as ds


def inspect(src,subset):
    url = ds.META[src]['source']
    def tail(n):
        data = subprocess.check_output(['curl','-fsSL','--max-time','90','--proxy',
            'http://127.0.0.1:21946','--noproxy','','-r',f'-{n}',url])
        assert len(data)==n
        return data
    end = tail(65536)
    pos = end.rindex(b'PK\x05\x06')
    size = struct.unpack_from('<I',end,pos+12)[0]
    raw = tail(size+len(end)-pos)
    rows = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name,(_,meta) in subset.items():
            paths = sorted(f for f in z.namelist() if f.startswith('DAVIS/JPEGImages/480p/'+name+'/') and f.endswith('.jpg'))
            assert [int(f[-9:-4]) for f in paths]==list(range(len(paths)))
            start = meta['offset']
            assert paths[start:start+14]==meta['files']
            with np.load(ds.REF/src/(name+'.npz')) as f:
                assert [f'{z.getinfo(p).CRC:08x}' for p in meta['files']]==list(f['source_checksum'])
            rows[name] = dict(raw_count=len(paths),start=start,end=start+13,contiguous=True,crc_match=True)
    return dict(url=url,clips=rows)


if __name__=='__main__':
    result = {src:inspect(src,subset) for src,subset in [('davis',ds.test),('davisdev',ds.external)]}
    (ds.HERE/'davis_raw_audit.json').write_text(json.dumps(result,indent=2)+'\n')
