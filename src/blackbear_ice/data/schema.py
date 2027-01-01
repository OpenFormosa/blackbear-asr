from pathlib import Path
import json,hashlib

def validate_record(r):
    if r.get('schema_version')!='blackbear-ice/1':raise ValueError('wrong data schema')
    for k in ('id','group_id','split','audio','instruction','control','targets','annotation','provenance'):
        if k not in r:raise ValueError(f'missing {k}')
    if r['split'] not in ('train','dev','test'):raise ValueError('invalid split')
    a=r['audio']
    if not a['sha256'] or a['end_sample']<=a['start_sample'] or a['sample_rate']<=0:raise ValueError('invalid audio span')
    if r['targets'].get('translation') is not None and r['targets'].get('transcript') is None:
        # Translation-only rows are valid but CTC must be disabled downstream.
        pass
    if r['annotation'].get('event_quality')=='missing' and r['targets'].get('events') is not None:
        raise ValueError('missing event labels must be null, not a negative empty list')
    if not r['provenance'].get('revision') or not r['provenance'].get('license_ref'):raise ValueError('missing lineage or license')
    return r

def read_manifest(path,verify_audio=True):
    rows=[validate_record(json.loads(x)) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
    groups={};hashes={};ids=set()
    for r in rows:
        if r['id'] in ids:raise ValueError('duplicate example id')
        ids.add(r['id'])
        for k,m in ((r['group_id'],groups),(r['audio']['sha256'],hashes)):
            if k in m and m[k]!=r['split']:raise ValueError('cross-split group/waveform leakage')
            m[k]=r['split']
        if verify_audio:
            p=Path(r['audio']['uri'])
            if not p.is_file():raise FileNotFoundError(p)
            with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
            if sha!=r['audio']['sha256']:raise ValueError(f'audio checksum mismatch: {p}')
    return rows
