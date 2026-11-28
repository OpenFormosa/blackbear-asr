"""Strict, per-tensor dtype preserving loader for the pinned runtime."""
from pathlib import Path
from collections import Counter
import hashlib
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

def sha256(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def load_barbet(folder, freeze=True, device='cpu'):
    folder=Path(folder).resolve()
    cls=get_class_from_dynamic_module('modeling_barbet.BarbetForCausalLM',str(folder),local_files_only=True)
    cfg=cls.config_class.from_pretrained(folder,local_files_only=True)
    shards=sorted(folder.glob('model*.safetensors'))
    if not shards: raise FileNotFoundError('real Barbet weights are required')
    state={}
    for p in shards:
        shard=load_file(str(p))
        if state.keys() & shard.keys(): raise ValueError('duplicate shard tensors')
        state.update(shard)
    with torch.device('meta'): model=cls(cfg)
    expected=set(model.state_dict()); supplied=set(state)
    exceptions=[]
    if expected-supplied=={'lm_head.weight'} and cfg.tie_word_embeddings:
        # A proved omitted tied alias, then strict load including that exact tensor.
        state['lm_head.weight']=state['model.embed_tokens.weight']; exceptions=['lm_head.weight: tied alias']
    missing=expected-set(state); unexpected=set(state)-expected
    if missing or unexpected: raise ValueError(f'missing={missing}; unexpected={unexpected}')
    if cfg.tie_word_embeddings and not torch.equal(state['lm_head.weight'],state['model.embed_tokens.weight']):
        raise ValueError('tied head disagrees with embedding')
    model.load_state_dict(state,strict=True,assign=True)
    if cfg.tie_word_embeddings: model.lm_head.weight=model.model.embed_tokens.weight
    for name,p in model.named_parameters():
        if p.dtype!=state[name].dtype: raise ValueError(f'dtype changed for {name}')
    model.to(device=device); model.requires_grad_(not freeze); model.eval()
    tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=True)
    model._ice_load_exceptions=exceptions
    return model,tokenizer

def dtype_census(model):
    c=Counter()
    for p in model.parameters(): c[str(p.dtype)]+=p.numel()
    return dict(c)

def strict_export_barbet(model,source,dest):
    """Export preserves current tensors and original code/tokenizer; no dtype conversion."""
    import shutil
    from safetensors.torch import save_file
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=False)
    for p in Path(source).iterdir():
        if p.is_file() and p.suffix in ('.py','.json','.txt','.md','.jinja'):
            shutil.copy2(p,dest/p.name)
    for name in ('LICENSE','NOTICE'):
        p=Path(source)/name
        if p.exists(): shutil.copy2(p,dest/name)
    state={n:p.detach().cpu().contiguous() for n,p in model.state_dict().items() if n!='lm_head.weight'}
    save_file(state,str(dest/'model.safetensors'))
