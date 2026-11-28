import torch
from torch import nn
from torch.nn import functional as F

class AcousticHeads(nn.Module):
    def __init__(self,cfg):
        super().__init__();d=cfg.model_dim
        self.ctc=nn.Linear(d,cfg.acoustic_vocab_size);self.anchor_ctc=nn.Linear(d,cfg.acoustic_vocab_size)
        self.boundary=nn.Linear(d,2);self.voice_activity=nn.Linear(d,1);self.overlap=nn.Linear(d,1)
        self.speaker_embedding=nn.Linear(d,128);self.speaker_activity=nn.Linear(d,cfg.speaker_slots)
        self.event=nn.Linear(d,cfg.event_classes*3);self.commit=nn.Linear(d,1);self.wait_emit=nn.Linear(d,2)
    @staticmethod
    def ctc_loss(logits,target,blank=0):
        if target.ndim!=1: raise ValueError('one independent recording per Mamba sequence')
        if (target==blank).any():raise ValueError('CTC target contains blank')
        required=target.numel()+int((target[1:]==target[:-1]).sum())
        if logits.shape[1]<required:raise ValueError(f'CTC input length {logits.shape[1]} < minimum alignment length {required}')
        return F.ctc_loss(logits.float().log_softmax(-1).transpose(0,1),target,torch.tensor([logits.shape[1]],device=logits.device),torch.tensor([target.numel()],device=logits.device),blank=blank,reduction='sum',zero_infinity=False)/max(1,target.numel())

def masked_bce(logits,targets,known):
    if known.dtype!=torch.bool or known.shape!=targets.shape:raise ValueError('explicit supervision mask required')
    count=int(known.sum())
    return (F.binary_cross_entropy_with_logits(logits[known],targets[known],reduction='mean') if count else logits.sum()*0),count

def permutation_speaker_loss(logits,targets,known):
    from itertools import permutations
    if logits.shape[-1]>6:raise ValueError('reference PIT capped at 6 speakers')
    losses=[masked_bce(logits[...,list(p)],targets,known)[0] for p in permutations(range(logits.shape[-1]))]
    return torch.stack(losses).min(),int(known.sum())
