"""LoRA adapters: a small trainable update next to frozen linear layers (Mamba parameters excluded).

install_lora       every attention / MLP linear of Barbet (twtrain.Core with lm='lora')
add_lora           chosen parts of the whole model (scripts/finetune.py --train-part lora)
save_lora          adapter folder: lora.safetensors + lora_config.json, a few MB instead of a full release folder
merge_lora         add a saved adapter to the weights of a loaded model (BlackBearASR.from_pretrained does this)
"""
import json,re
from pathlib import Path
import torch
from torch import nn

WEIGHTS='lora.safetensors';CONFIG='lora_config.json'
# names of the linear layers of each part, as seen from twtrain.Core
TARGETS={'encoder':r'encoder\..*\.(qkv|out|point_in|point_out|ff[12]\.\d+)','bridge':r'bridge\.layers\.\d+',
         'lm-attention':r'barbet\..*\.mixer\.[qkvo]_proj','lm-mlp':r'barbet\..*\.mlp\.\w+'}

class LoRALinear(nn.Module):
    def __init__(self,base,rank=16,alpha=32,dropout=.05):
        super().__init__();self.base=base;self.base.requires_grad_(False);self.scale=alpha/rank;self.dropout=nn.Dropout(dropout)
        self.a=nn.Parameter(torch.empty(rank,base.in_features,dtype=torch.float32,device=base.weight.device));self.b=nn.Parameter(torch.zeros(base.out_features,rank,dtype=torch.float32,device=base.weight.device));nn.init.kaiming_uniform_(self.a,a=5**.5)
    def forward(self,x):
        update=torch.nn.functional.linear(torch.nn.functional.linear(self.dropout(x.float()),self.a),self.b)*self.scale
        y=self.base(x);return y+update.to(y.dtype)      # the dtype of the plain layer: under autocast that is not the dtype of x
    def merged(self):
        # Explicit rounding only for the merged target tensor; test parity before export.
        out=nn.Linear(self.base.in_features,self.base.out_features,bias=self.base.bias is not None,device=self.base.weight.device,dtype=self.base.weight.dtype)
        with torch.no_grad():
            out.weight.copy_(self.base.weight.float()+self.b@self.a*self.scale)
            if out.bias is not None:out.bias.copy_(self.base.bias)
        return out

def install_lora(model,rank=16,alpha=32,dropout=.05):
    targets=[]
    for name,module in list(model.named_modules()):
        if not isinstance(module,nn.Linear):continue
        attention_projection=('.mixer.' in name and name.rsplit('.',1)[-1] in ('q_proj','k_proj','v_proj','o_proj'))
        if (attention_projection or '.self_attn.' in name or '.attention.' in name or '.mlp.' in name) and 'mamba' not in name:
            parent,key=name.rsplit('.',1);setattr(model.get_submodule(parent),key,LoRALinear(module,rank,alpha,dropout));targets.append(name)
    if not targets:raise ValueError('no real attention/MLP linear targets discovered')
    return targets

def add_lora(core,targets=tuple(TARGETS),rank=16,alpha=32,dropout=.05):
    """Freeze every weight of core and put adapters on the linear layers of the chosen parts.  Returns {layer name: LoRALinear};
    an adapter starts at zero, so the model computes the same as before until the first training step."""
    unknown=set(targets)-set(TARGETS)
    if unknown or not targets:raise ValueError(f'LoRA targets must be chosen from {list(TARGETS)}, got {list(targets)}')
    if rank<1:raise ValueError('LoRA rank must be at least 1')
    core.requires_grad_(False);found={}
    modules=[(n,m) for n,m in core.named_modules() if isinstance(m,nn.Linear)]
    for target in targets:
        names=[(n,m) for n,m in modules if re.fullmatch(TARGETS[target],n)]
        if not names:raise ValueError(f'this model has no linear layer for the LoRA target {target!r}')
        for name,module in names:
            if name in found:continue       # the same target listed twice
            parent,key=name.rsplit('.',1);found[name]=LoRALinear(module,rank,alpha,dropout);setattr(core.get_submodule(parent),key,found[name])
    return found

def save_lora(layers,out,**config):
    """layers: the result of add_lora.  config: base_model, base_revision, targets, rank, alpha, dropout"""
    from safetensors.torch import save_file
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    save_file({f'{n}.{k}':getattr(m,k).detach().cpu().contiguous().clone() for n,m in layers.items() for k in 'ab'},str(out/WEIGHTS))
    (out/CONFIG).write_text(json.dumps(config,ensure_ascii=False,indent=1),encoding='utf-8')

def read_config(folder):
    """lora_config.json of an adapter folder; None for any other folder"""
    p=Path(folder)/CONFIG
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None

def _read(folder):
    from safetensors.torch import load_file
    state=load_file(str(Path(folder)/WEIGHTS));names=sorted({k.rsplit('.',1)[0] for k in state})
    if set(state)!={f'{n}.{k}' for n in names for k in 'ab'}:raise ValueError(f'{folder}: incomplete LoRA weights')
    return {n:(state[f'{n}.a'],state[f'{n}.b']) for n in names}

@torch.no_grad()
def load_lora_weights(layers,folder):
    """Continue training: copy a saved adapter into the layers made by add_lora"""
    state=_read(folder)
    if set(state)!=set(layers):raise ValueError(f'{folder}: the adapter was trained on other layers')
    for n,m in layers.items():
        a,b=state[n]
        if a.shape!=m.a.shape or b.shape!=m.b.shape:raise ValueError(f'{folder}: the adapter has another rank or belongs to another model')
        m.a.copy_(a);m.b.copy_(b)

@torch.no_grad()
def merge_lora(core,folder):
    """Add the adapter to the weights of core, which then runs exactly as fast as the base model.  Returns the number of layers."""
    config=read_config(folder);scale=config['alpha']/config['rank'];state=_read(folder);modules=dict(core.named_modules())
    for n,(a,b) in state.items():      # all checks first: never leave a half merged model behind
        m=modules.get(n)
        if not isinstance(m,nn.Linear) or m.weight.shape!=(b.shape[0],a.shape[1]):raise ValueError(f'{folder}: the adapter does not fit this base model (layer {n})')
    for n,(a,b) in state.items():
        w=modules[n].weight;w.copy_(w.float()+(b.to(w.device)@a.to(w.device))*scale)
    return len(state)
