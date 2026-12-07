"""Packet-invariant, bounded-memory CPU reference signal path; no pretrained encoder."""
from dataclasses import dataclass, field
import math
import torch
from torch import nn
from .types import Features, TimeMap

@dataclass
class ResamplerState:
    buffer: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    offset: int = 0
    seen: int = 0
    next_output: int = 0
    finished: bool = False

class StatefulResampler:
    """Windowed-sinc interpolation with explicit 16-source-sample delay.

    Fixed filter, no peak normalization. EOF is the only right zero extension.
    All returned support/availability coordinates use the output sample grid.
    """
    def __init__(self, source_rate, target_rate=24000, radius=16):
        if source_rate <= 0: raise ValueError('invalid sample rate')
        self.src,self.dst,self.radius=source_rate,target_rate,radius
    def push(self,x,s,final=False):
        if s.finished: raise ValueError('resampler already finalized')
        if x.ndim != 1 or not torch.isfinite(x).all(): raise ValueError('expected finite mono audio')
        s.buffer=torch.cat([s.buffer.to(x.device),x.float()]); s.seen+=x.numel()
        if self.src==self.dst:
            start=s.next_output; s.next_output=s.seen
            indices=torch.arange(start,s.seen,device=x.device)
            s.buffer=x.new_empty(0); s.offset=s.seen; s.finished=final
            return x.float(),torch.stack([indices,indices+1],-1)
        total=math.ceil(s.seen*self.dst/self.src)
        # Largest output whose complete filter support is visible.
        count=total if final else max(0, math.ceil((s.seen-self.radius)*self.dst/self.src))
        ids=torch.arange(s.next_output,count,device=x.device)
        if not ids.numel():
            s.finished=final
            return x.new_empty(0),torch.empty(0,2,dtype=torch.long,device=x.device)
        # Filter positions and weights in float64 on the CPU (Apple MPS has no float64), then moved to the audio's device.
        pos=ids.cpu().double()*self.src/self.dst
        center=torch.floor(pos).long()
        offsets=torch.arange(-self.radius+1,self.radius+1)
        idx=center[:,None]+offsets
        distance=pos[:,None]-idx
        cutoff=0.95*min(1.,self.dst/self.src)
        weights=cutoff*torch.sinc(distance*cutoff)*(.5+.5*torch.cos(math.pi*distance/self.radius))
        weights=weights*(distance.abs()<self.radius)
        weights=(weights/weights.sum(-1,keepdim=True)).float().to(x.device); idx=idx.to(x.device)
        valid=(idx>=0)&(idx<s.seen)
        local=(idx-s.offset).clamp(0,max(0,s.buffer.numel()-1))
        values=(s.buffer[local]*valid*weights.float()).sum(-1)
        left=((idx[:,0].clamp_min(0)*self.dst)//self.src).long()
        right=torch.ceil((idx[:,-1]+1).clamp_max(s.seen).cpu().double()*self.dst/self.src).long().to(x.device)
        support=torch.stack([left,right],-1)
        s.next_output=count
        retain=max(0,math.floor(count*self.src/self.dst)-self.radius)
        drop=max(0,retain-s.offset)
        s.buffer=s.buffer[drop:]; s.offset+=drop; s.finished=final
        return values,support

@dataclass
class FrontendState:
    resampler: ResamplerState = field(default_factory=ResamplerState)
    samples: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    sample_support: torch.Tensor = field(default_factory=lambda: torch.empty(0,2,dtype=torch.long))
    offset: int = 0
    next_frame: int = 0
    seen_samples: int = 0
    valid_samples: int = 0
    finished: bool = False

class StatefulAcousticFrontend(nn.Module):
    def __init__(self,config):
        super().__init__(); self.config=config
        self.register_buffer('window',torch.hann_window(config.win_length,dtype=torch.float32))
        # HTK triangular filters. Fixed frequency axis, no data-dependent statistics.
        hz=torch.arange(config.win_length//2+1).float()*config.sample_rate/config.win_length
        mel_max=2595*math.log10(1+(config.sample_rate/2)/700)
        m=torch.linspace(0,mel_max,config.n_mels+2); points=700*(10**(m/2595)-1)
        filters=torch.minimum((hz[:,None]-points[:-2])/(points[1:-1]-points[:-2]),(points[2:]-hz[:,None])/(points[2:]-points[1:-1])).clamp_min(0)
        self.register_buffer('mel_filters',filters)
    def push(self,packet,state,source_rate=24000,is_final=False,channel=None):
        if state.finished: raise ValueError('frontend already finalized')
        if packet.ndim==2:
            if channel is None: raise ValueError('multichannel requires explicit channel; silent averaging forbidden')
            packet=packet[:,channel]
        if packet.ndim!=1: raise ValueError('audio must be [samples] or [samples,channels]')
        vals,support=StatefulResampler(source_rate,self.config.sample_rate).push(packet,state.resampler,is_final)
        state.samples=torch.cat([state.samples.to(vals.device),vals]); state.sample_support=torch.cat([state.sample_support.to(vals.device),support])
        state.seen_samples=math.ceil(state.resampler.seen*self.config.sample_rate/source_rate)
        state.valid_samples=state.resampler.next_output
        win,hop=self.config.win_length,self.config.hop_length
        frames=[]; reps=[]; deps=[]; eof_flags=[]
        while state.next_frame+win<=state.valid_samples or (is_final and state.next_frame<state.valid_samples):
            start=state.next_frame; end=min(start+win,state.valid_samples)
            local=start-state.offset; n=end-start
            f=state.samples[local:local+n]
            frames.append(torch.nn.functional.pad(f,(0,win-n)))
            reps.append((start,end)); deps.append(torch.stack([state.sample_support[local:local+n,0].min(),state.sample_support[local:local+n,1].max()]))
            filter_eof=(source_rate!=self.config.sample_rate and math.floor((end-1)*source_rate/self.config.sample_rate)+16+1>state.resampler.seen)
            eof_flags.append(n<win or (is_final and filter_eof))
            state.next_frame+=hop
            if n<win: break
        drop=max(0,state.next_frame-state.offset)
        state.samples=state.samples[drop:]; state.sample_support=state.sample_support[drop:]; state.offset+=drop
        state.finished=is_final
        if not frames: return Features.empty(self.config.n_mels,packet.device)
        with torch.autocast(device_type=packet.device.type,enabled=False):
            spectrum=torch.fft.rfft(torch.stack(frames).float()*self.window.float(),n=win)
            power=spectrum.abs().square(); mel=(power@self.mel_filters.float()).clamp_min(1e-10).log()
            # Per-frame norm across mel bins only; never across time.
            mel=(mel-mel.mean(-1,keepdim=True))/mel.std(-1,keepdim=True,unbiased=False).clamp_min(1e-5)
        dep=torch.stack(deps).long()
        return Features(mel[None],TimeMap(torch.tensor(reps,device=packet.device),dep,dep[:,1].clone(),requires_eof=torch.tensor(eof_flags,dtype=torch.bool,device=packet.device)))

def channel_diagnostics(waveform):
    if waveform.ndim!=2: return {'channels':1,'policy':'mono'}
    power=waveform.float().square().mean(0)
    mean_power=waveform.mean(1).square().mean()
    ratio=float(mean_power/power.mean().clamp_min(1e-12))
    return {'channels':waveform.shape[1],'mean_to_channel_power_ratio':ratio,'possible_phase_cancellation':ratio<0.05,'policy':'explicit channel required'}
