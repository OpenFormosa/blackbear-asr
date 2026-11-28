from dataclasses import dataclass,field
import torch
from torch import nn
from .types import Features,TimeMap,EncoderChunk,EncoderOutput
from .frontend import StatefulAcousticFrontend,FrontendState
from .blocks import CausalConv,ConvState,ICEBlock,BlockState,NeutralAcousticAnchor

@dataclass
class EncoderState:
    frontend: FrontendState=field(default_factory=FrontendState)
    pending: Features | None=None
    frontend_conv: ConvState=field(default_factory=ConvState)
    down: list=field(default_factory=lambda:[ConvState(),ConvState()])
    blocks: list=field(default_factory=list)
    anchor: list=field(default_factory=lambda:[ConvState(),ConvState()])
    next_cutoff: int=0
    instruction_version: str | None=None
    encoder_revision: str='untrained'
    source_rate: int=24000
    finished: bool=False

class ICEEncoder(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.config=cfg;d=cfg.model_dim
        self.frontend=StatefulAcousticFrontend(cfg)
        self.input_conv=CausalConv(cfg.n_mels,d,5,stride=2)
        self.stages=nn.ModuleList([nn.ModuleList([ICEBlock(cfg,i) for _ in range(n)]) for i,n in enumerate(cfg.blocks_per_stage)])
        self.down=nn.ModuleList([CausalConv(d,d,5,stride=2) for _ in range(2)])
        self.anchor=NeutralAcousticAnchor(d)
        self.pool_query=nn.Linear(cfg.conditioner_dim,d)
        self.adapter=nn.Linear(cfg.conditioner_dim,d)
        self.revision='untrained'
    def initial_state(self,source_rate=24000):
        return EncoderState(next_cutoff=self.config.chunk_ms*24,blocks=[[BlockState() for _ in stage] for stage in self.stages],encoder_revision=self.revision,source_rate=source_rate)
    def _process(self,f,s,instruction,cutoff):
        f=self.input_conv.step(f,s.frontend_conv)
        anchor=self.anchor.step(f,s.anchor)
        if self.config.conditioning=='adapter_only':f=Features(f.values+.1*self.adapter(instruction.acoustic_tokens.mean(1))[:,None].tanh(),f.time)
        outputs=[]
        for i,stage in enumerate(self.stages):
            if i:f=self.down[i-1].step(f,s.down[i-1])
            for block,bs in zip(stage,s.blocks[i]):f=block.step(f,instruction,bs,cutoff)
            outputs.append(f)
        coarse=outputs[2]
        if self.config.lm_audio_rate==6.25 and len(coarse.time):
            pooled=[];reps=[];deps=[];available=[]
            q=self.pool_query(instruction.acoustic_tokens.mean(1))
            for i in range(0,len(coarse.time),2):
                chunk=coarse.values[:,i:i+2];w=(chunk*q[:,None]).sum(-1).softmax(-1)
                pooled.append((chunk*w[:,:,None]).sum(1,keepdim=True)); t=coarse.time.select(slice(i,i+2))
                reps.append(torch.stack([t.represented[:,0].min(),t.represented[:,1].max()]));deps.append(torch.stack([t.support[:,0].min(),t.support[:,1].max()]));available.append(t.available.max())
            coarse=Features(torch.cat(pooled,1),TimeMap(torch.stack(reps),torch.stack(deps),torch.stack(available),16))
        return EncoderChunk(coarse,outputs[0],outputs[1],anchor,instruction.version,cutoff)
    def encode_chunk(self,waveform,state,instruction,is_final=False):
        if state.finished:raise ValueError('encoder session already ended')
        if state.encoder_revision!=self.revision:raise ValueError('encoder weight version mismatch')
        if state.instruction_version not in (None,instruction.version):
            # Neutral frontend and anchor survive; conditioned caches do not.
            state.blocks=[[BlockState() for _ in stage] for stage in self.stages]
            state.down=[ConvState(seen=old.seen) for old in state.down]
        state.instruction_version=instruction.version
        f=self.frontend.push(waveform,state.frontend,state.source_rate,is_final)
        state.pending=Features.cat(([state.pending] if state.pending is not None else [])+[f],self.config.n_mels)
        chunks=[];seen=state.frontend.seen_samples;step=self.config.chunk_ms*24
        while state.next_cutoff<=seen:
            # EOF-only padded frames form a distinct final chunk, including
            # when an empty EOF packet follows an exact grid boundary.
            complete=(state.pending.time.represented[:,1]-state.pending.time.represented[:,0])==self.config.win_length
            if state.pending.time.requires_eof is not None:complete=complete&~state.pending.time.requires_eof
            mask=(state.pending.time.available<=state.next_cutoff)&complete
            if mask.any():chunks.append(self._process(state.pending.select(mask),state,instruction,state.next_cutoff))
            state.pending=state.pending.select(~mask);state.next_cutoff+=step
        if is_final:
            if len(state.pending.time):
                chunks.append(self._process(state.pending,state,instruction,seen))
                state.pending=Features.empty(self.config.n_mels,waveform.device)
            state.finished=True
        return chunks
    def encode_offline(self,waveform,instruction,policy='offline_streaming_policy',source_rate=24000):
        if policy!='offline_streaming_policy':raise ValueError('offline_full_context not yet validated')
        state=self.initial_state(source_rate)
        # Feed bounded packets even for offline input, avoiding repeated copies
        # of a full remaining utterance feature matrix as chunks are consumed.
        packet=max(1,source_rate*self.config.chunk_ms//1000);chunks=[]
        if not waveform.numel():return EncoderOutput(self.encode_chunk(waveform,state,instruction,True))
        for start in range(0,len(waveform),packet):
            chunks.extend(self.encode_chunk(waveform[start:start+packet],state,instruction,start+packet>=len(waveform)))
        return EncoderOutput(chunks)
    def forward(self,waveform,instruction,source_rate=24000):return self.encode_offline(waveform,instruction,source_rate=source_rate)
