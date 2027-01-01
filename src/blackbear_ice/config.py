from dataclasses import dataclass, asdict, field
from pathlib import Path
import yaml

@dataclass
class ICEConfig:
    model_dim: int = 640
    attention_heads: int = 10
    ffn_hidden: int = 2560
    blocks_per_stage: list[int] = field(default_factory=lambda: [4, 6, 8])
    conditioner_dim: int = 384
    conditioner_heads: int = 6
    conditioner_layers: int = 4
    conditioner_ffn: int = 1536
    dropout: float = 0.1
    sample_rate: int = 24000
    n_mels: int = 128
    win_length: int = 600
    hop_length: int = 240
    chunk_ms: int = 640
    left_windows_ms: list[int] = field(default_factory=lambda: [2560, 10240, 40960])
    conditioning: str = 'query_gated'
    max_instruction_tokens: int = 512
    acoustic_vocab_size: int = 8192
    event_classes: int = 32
    speaker_slots: int = 4
    lm_audio_rate: float = 12.5
    extra_lookahead_ms: int = 0

    def __post_init__(self):
        if self.model_dim % self.attention_heads or self.conditioner_dim % self.conditioner_heads:
            raise ValueError('attention dimensions must divide')
        if self.chunk_ms not in (320, 640, 1280) or self.extra_lookahead_ms != 0:
            raise ValueError('only registered zero-lookahead policies are implemented')
        if self.conditioning not in ('query_gated','text_kv_cross_attention','decoder_only','adapter_only'):
            raise ValueError('unknown conditioning mode')
        if self.lm_audio_rate not in (12.5, 6.25): raise ValueError('unregistered audio rate')

    @classmethod
    def load(cls, path): return cls(**yaml.safe_load(Path(path).read_text(encoding='utf-8')))
    def save(self, path): Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False))
    @classmethod
    def tiny(cls, **kwargs):
        return cls(model_dim=64,attention_heads=4,ffn_hidden=256,blocks_per_stage=[1,1,1],
                   conditioner_dim=64,conditioner_heads=4,conditioner_layers=1,conditioner_ffn=256,
                   dropout=0.0, **kwargs)
