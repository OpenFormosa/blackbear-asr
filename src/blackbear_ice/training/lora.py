"""Exact discovered attention/MLP targets; original Mamba parameters excluded."""
import torch
from torch import nn

class LoRALinear(nn.Module):
    def __init__(self,base,rank=16,alpha=32,dropout=.05):
        super().__init__();self.base=base;self.base.requires_grad_(False);self.scale=alpha/rank;self.dropout=nn.Dropout(dropout)
        self.a=nn.Parameter(torch.empty(rank,base.in_features,dtype=torch.float32,device=base.weight.device));self.b=nn.Parameter(torch.zeros(base.out_features,rank,dtype=torch.float32,device=base.weight.device));nn.init.kaiming_uniform_(self.a,a=5**.5)
    def forward(self,x):
        update=torch.nn.functional.linear(torch.nn.functional.linear(self.dropout(x.float()),self.a),self.b)*self.scale
        return self.base(x)+update.to(x.dtype)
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
