import torch
from torch import nn
from .types import AudioEmbeddings
class AudioBridge(nn.Module):
    def __init__(self,width,lm_dim):
        super().__init__();self.layers=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,lm_dim),nn.GELU(),nn.Linear(lm_dim,lm_dim))
        self.register_buffer('scale',torch.tensor(1.))
    def forward(self,encoder_output):
        f=encoder_output.h12
        return AudioEmbeddings(self.layers(f.values)*self.scale,f.time)
    @torch.no_grad()
    def calibrate(self,features,text_embeddings):
        y=self.layers(features);a=y.float().square().mean().sqrt();t=text_embeddings.float().square().mean().sqrt()
        self.scale.copy_((t/a.clamp_min(1e-8)).clamp(.01,100))
        return {'audio_rms_before':float(a),'text_rms':float(t),'scale':float(self.scale)}
