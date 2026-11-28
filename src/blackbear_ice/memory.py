from dataclasses import dataclass
from pathlib import Path
import time
import numpy as np
import torch
from .types import EvidenceRead

@dataclass
class MemoryItem:
    recording_id: str
    sample_range: tuple[int,int]
    available_after_sample: int
    resolution: int
    instruction_version: str
    encoder_revision: str
    feature_reference: str
    source_hash: str
    speaker: str | None=None
    confirmed: bool=False
    quality: str='unknown'

class AcousticMemoryStore:
    def __init__(self,root,encoder_revision):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.encoder_revision=encoder_revision;self.items=[];self.next_id=0
    def put(self,item,features):
        if item.encoder_revision!=self.encoder_revision:raise ValueError('memory encoder version mismatch')
        if item.available_after_sample<item.sample_range[1]:raise ValueError('memory unavailable before evidence')
        # BF16 bits in mmap; no unintended numeric cast through float16.
        p=self.root/f'{self.next_id:08d}.bf16.npy'
        while p.exists():
            self.next_id+=1;p=self.root/f'{self.next_id:08d}.bf16.npy'
        self.next_id+=1
        bits=features.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        mmap=np.lib.format.open_memmap(p,mode='w+',dtype=np.uint16,shape=bits.shape);mmap[:]=bits;mmap.flush()
        item.feature_reference=str(p);self.items.append(item);return item
    def get(self,item,visible_until,encoder_revision):
        if encoder_revision!=self.encoder_revision or item.encoder_revision!=encoder_revision:raise ValueError('memory version mismatch')
        if item.available_after_sample>visible_until:raise ValueError('future evidence retrieval forbidden')
        data=np.load(item.feature_reference,mmap_mode='r')
        return torch.from_numpy(np.array(data,copy=True)).view(torch.bfloat16)
    def retrieve(self,visible_until,confirmed_only=True):
        return [x for x in self.items if x.available_after_sample<=visible_until and (x.confirmed or not confirmed_only)]
    def evict_before(self,sample,delete_files=False):
        removed=[x for x in self.items if x.sample_range[1]<sample];self.items=[x for x in self.items if x not in removed]
        if delete_files:
            for x in removed:Path(x.feature_reference).unlink()
        return len(removed)

@dataclass
class RereadBudget:
    max_requests: int=2
    max_seconds_per_audio_minute: float=10.
    requests: int=0
    audio_seconds_used: float=0.
    def consume(self,span_seconds,observed_audio_seconds):
        allowance=self.max_seconds_per_audio_minute*max(observed_audio_seconds/60,1/60)
        if self.requests>=self.max_requests or self.audio_seconds_used+span_seconds>allowance:return False
        self.requests+=1;self.audio_seconds_used+=span_seconds;return True

def reread_span(model,raw_audio,span,neutral_instruction,budget,source_rate=24000,left_context_seconds=2.56):
    lo,hi=span
    if lo<0 or hi<=lo or hi>len(raw_audio):raise ValueError('invalid or future reread span')
    if neutral_instruction.lexical_payload or neutral_instruction.controls.get('hotwords') or neutral_instruction.controls.get('draft'):raise ValueError('neutral reread forbids lexical/draft inputs')
    start=max(0,lo-int(left_context_seconds*source_rate));seconds=(hi-start)/source_rate
    if not budget.consume(seconds,len(raw_audio)/source_rate):return EvidenceRead(None,span,'uncertain_budget_exhausted',0.)
    t=time.monotonic()
    # Recompute from raw audio with a fresh encoder state. Never reuse conditioned states.
    with torch.no_grad():features=model.encode_offline(raw_audio[start:hi],neutral_instruction,source_rate=source_rate)
    return EvidenceRead(features,span,'neutral_evidence_not_calibrated',time.monotonic()-t)
