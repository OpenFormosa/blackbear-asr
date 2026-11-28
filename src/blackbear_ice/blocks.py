from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .types import Features,TimeMap

@dataclass
class ConvState:
    tail: Features | None = None
    seen: int = 0

class CausalConv(nn.Module):
    def __init__(self,in_dim,out_dim,kernel,stride=1,groups=1):
        super().__init__(); self.conv=nn.Conv1d(in_dim,out_dim,kernel,groups=groups); self.kernel=kernel;self.stride=stride
    def step(self,f,s):
        if not len(f.time): return Features.empty(self.conv.out_channels,f.values.device)
        past=s.tail
        combined=Features.cat(([past] if past is not None else [])+[f],f.values.shape[-1])
        nt=0 if past is None else len(past.time)
        x=combined.values.transpose(1,2)
        y=F.conv1d(F.pad(x,(self.kernel-1-nt,0)),self.conv.weight,self.conv.bias,groups=self.conv.groups).transpose(1,2)
        idx=torch.arange(len(f.time),device=y.device); chosen=idx[(idx+s.seen)%self.stride==0]
        reps=[]; deps=[]; avail=[]
        for j in chosen.tolist():
            lo=max(0,nt+j-self.kernel+1); hi=nt+j+1
            reps.append(torch.stack([combined.time.represented[lo,0],combined.time.represented[hi-1,1]]))
            deps.append(torch.stack([combined.time.support[lo:hi,0].min(),combined.time.support[lo:hi,1].max()]))
            avail.append(combined.time.available[lo:hi].max())
        s.seen+=len(f.time)
        s.tail=combined.select(slice(-min(self.kernel-1,len(combined.time)),None)) if self.kernel>1 else None
        if not reps: return Features.empty(self.conv.out_channels,y.device)
        return Features(y[:,chosen],TimeMap(torch.stack(reps),torch.stack(deps),torch.stack(avail),f.time.resolution*self.stride))

@dataclass
class BlockState:
    k: torch.Tensor | None = None
    v: torch.Tensor | None = None
    time: TimeMap | None = None
    conv: ConvState | None = None

class ICEBlock(nn.Module):
    def __init__(self,cfg,stage):
        super().__init__(); d=cfg.model_dim; c=cfg.conditioner_dim
        self.heads=cfg.attention_heads; self.hd=d//self.heads; self.mode=cfg.conditioning
        self.window=cfg.left_windows_ms[stage]*cfg.sample_rate//1000
        self.norms=nn.ModuleList([nn.LayerNorm(d) for _ in range(5)])
        def ffn():return nn.Sequential(nn.Linear(d,cfg.ffn_hidden),nn.SiLU(),nn.Dropout(cfg.dropout),nn.Linear(cfg.ffn_hidden,d),nn.Dropout(cfg.dropout))
        self.ff1=ffn();self.ff2=ffn();self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d)
        self.read_query=nn.Linear(d,c);self.read_key=nn.Linear(c,c);self.read_value=nn.Linear(c,c)
        self.gamma=nn.Linear(c,d);self.beta=nn.Linear(c,d);self.gate=nn.Linear(c,1)
        for layer in (self.gamma,self.beta,self.gate):nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        self.text_residual=nn.Linear(c,d)
        self.relative_slope=nn.Parameter(torch.zeros(self.heads))
        self.point_in=nn.Linear(d,2*d);self.depthwise=CausalConv(d,d,31,groups=d);self.point_out=nn.Linear(d,d)
        self.drop=nn.Dropout(cfg.dropout)
    def step(self,f,instruction,s,cutoff):
        if not len(f.time): return f
        x=f.values+.5*self.ff1(self.norms[0](f.values)); n=self.norms[1](x)
        q,k,v=self.qkv(n).chunk(3,-1)
        condition=None
        if self.mode in ('query_gated','text_kv_cross_attention'):
            tq=self.read_query(n);tk=self.read_key(instruction.acoustic_tokens);tv=self.read_value(instruction.acoustic_tokens)
            condition=(tq@tk.transpose(-1,-2)/math.sqrt(tq.shape[-1])).softmax(-1)@tv
            if self.mode=='query_gated':q=q*(1+.1*self.gamma(condition).tanh())+.1*self.beta(condition).tanh()
        def heads(t):return t.view(t.shape[0],t.shape[1],self.heads,self.hd).transpose(1,2)
        q,k,v=map(heads,(q,k,v))
        time=f.time
        if s.k is not None:
            k=torch.cat([s.k,k],2);v=torch.cat([s.v,v],2);time=TimeMap.cat([s.time,time])
        # Only current chunk queries x a bounded window of keys, never full L x L.
        qt=f.time.represented[:,1];kt=time.represented[:,1]
        allowed=(kt[None]>=qt[:,None]-self.window)&(time.available[None]<=cutoff)
        delta=(qt[:,None]-kt[None]).abs().float()/24000
        bias=-F.softplus(self.relative_slope)[:,None,None]*delta[None]
        scores=(q@k.transpose(-1,-2))/math.sqrt(self.hd)+bias[None]
        scores=scores.masked_fill(~allowed[None,None],float('-inf'))
        weights=scores.softmax(-1)
        attended=(weights@v).transpose(1,2).reshape_as(x)
        branch=self.out(attended)
        if condition is not None and self.mode=='query_gated':branch=branch*(1+.1*self.gate(condition).tanh())
        if condition is not None and self.mode=='text_kv_cross_attention':branch=branch+self.text_residual(condition)
        x=x+self.drop(branch)
        deps=[]
        for row in allowed:
            deps.append(torch.stack([time.support[row,0].min(),time.support[row,1].max()]))
        dep=torch.stack(deps)
        current=TimeMap(f.time.represented,dep,torch.full_like(f.time.available,cutoff),f.time.resolution)
        conv_x=F.glu(self.point_in(self.norms[2](x)),dim=-1)
        if s.conv is None:s.conv=ConvState()
        conv=self.depthwise.step(Features(conv_x,current),s.conv)
        x=x+self.drop(self.point_out(F.silu(conv.values)))
        x=x+.5*self.ff2(self.norms[3](x)); x=self.norms[4](x)
        keep=kt>=qt[-1]-self.window
        s.k=k[:,:,keep];s.v=v[:,:,keep];s.time=time.select(keep)
        return Features(x,TimeMap(f.time.represented,conv.time.support,torch.maximum(current.available,conv.time.available),f.time.resolution))

class NeutralAcousticAnchor(nn.Module):
    def __init__(self,d):
        super().__init__();self.layers=nn.ModuleList([CausalConv(d,d,5,groups=d) for _ in range(2)]);self.norms=nn.ModuleList([nn.LayerNorm(d) for _ in range(2)])
    def step(self,f,states):
        for layer,norm,state in zip(self.layers,self.norms,states):
            out=layer.step(f,state);f=Features(norm(f.values+F.silu(out.values)),out.time)
        return f
