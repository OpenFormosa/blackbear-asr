import os,random,hashlib
from pathlib import Path
import numpy as np
import torch

def source_revision(root):
    h=hashlib.sha256()
    for p in sorted(Path(root).glob('src/**/*.py')):
        h.update(str(p.relative_to(root)).encode());h.update(p.read_bytes())
    return h.hexdigest()

def save_checkpoint(path,model,optimizer,scheduler,step,sampler,metadata):
    path=Path(path)
    if path.exists():raise FileExistsError('checkpoint overwrite refused')
    path.parent.mkdir(parents=True,exist_ok=True)
    obj={'schema_version':1,'model':model.acoustic_state_dict(),'barbet':metadata['barbet'],'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'step':step,'sampler':sampler,'rng':{'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state()},'stream_state_version':1,'metadata':metadata}
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:torch.save(obj,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
    return path

def restore_training(path,model,optimizer,scheduler,expected_data_revision):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    if ck['metadata']['data_revision']!=expected_data_revision:raise ValueError('data revision mismatch')
    model.load_acoustic_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler'])
    random.setstate(ck['rng']['python']);np.random.set_state(ck['rng']['numpy']);torch.set_rng_state(ck['rng']['torch'])
    return ck
