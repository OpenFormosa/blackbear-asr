from dataclasses import dataclass, field
from typing import Any
import torch

@dataclass
class TimeMap:
    """Half-open intervals on the 24 kHz canonical sample grid, not LM positions."""
    represented: torch.Tensor
    support: torch.Tensor
    available: torch.Tensor
    resolution: int = 1
    requires_eof: torch.Tensor | None = None
    def select(self, idx): return TimeMap(self.represented[idx],self.support[idx],self.available[idx],self.resolution,None if self.requires_eof is None else self.requires_eof[idx])
    def __len__(self): return self.available.numel()
    @classmethod
    def empty(cls, device='cpu', resolution=1):
        return cls(torch.empty(0,2,dtype=torch.long,device=device),torch.empty(0,2,dtype=torch.long,device=device),torch.empty(0,dtype=torch.long,device=device),resolution)
    @classmethod
    def cat(cls, items):
        items=[x for x in items if len(x)]
        if not items: return cls.empty()
        eof=torch.cat([x.requires_eof if x.requires_eof is not None else torch.zeros_like(x.available,dtype=torch.bool) for x in items])
        return cls(torch.cat([x.represented for x in items]),torch.cat([x.support for x in items]),torch.cat([x.available for x in items]),items[0].resolution,eof)

@dataclass
class Features:
    values: torch.Tensor
    time: TimeMap
    @classmethod
    def empty(cls, width, device='cpu'): return cls(torch.empty(1,0,width,device=device),TimeMap.empty(device))
    def select(self, idx): return Features(self.values[:,idx], self.time.select(idx))
    @classmethod
    def cat(cls, fs, width):
        fs=[f for f in fs if f.values.shape[1]]
        return cls(torch.cat([f.values for f in fs],1),TimeMap.cat([f.time for f in fs])) if fs else cls.empty(width)

@dataclass
class InstructionState:
    acoustic_tokens: torch.Tensor
    policy_logits: torch.Tensor
    controls: dict
    version: str
    decoder_text: str
    warnings: list[str] = field(default_factory=list)
    policy_source: str = 'oracle_structured'
    lexical_payload: list = field(default_factory=list)

@dataclass
class EncoderChunk:
    h12: Features
    h50: Features
    h25: Features
    anchor: Features
    instruction_version: str
    available_until: int
    cache: Any = None
    @property
    def valid_length(self): return self.h12.values.shape[1]

@dataclass
class EncoderOutput:
    chunks: list[EncoderChunk]
    @property
    def h12(self): return Features.cat([c.h12 for c in self.chunks], self.chunks[0].h12.values.shape[-1])
    @property
    def h50(self): return Features.cat([c.h50 for c in self.chunks], self.chunks[0].h50.values.shape[-1])

@dataclass
class AudioEmbeddings:
    values: torch.Tensor
    time: TimeMap

@dataclass
class LossBundle:
    total: torch.Tensor
    components: dict[str,torch.Tensor]
    label_counts: dict[str,int]

@dataclass
class TranscriptResult:
    text: str
    segments: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    confidence: float | None = None
    backend: str = 'barbet_continuous'

@dataclass
class StreamResult:
    actions: list[dict]
    state: Any
    chunks: list[EncoderChunk] = field(default_factory=list)

@dataclass
class EvidenceRead:
    features: Any
    span: tuple[int,int]
    status: str
    cost_seconds: float

@dataclass
class CorrectionResult:
    text: str
    edits: list[dict]
    warnings: list[str]

@dataclass
class StateSnapshot:
    version: int
    encoder_revision: str
    payload: Any
