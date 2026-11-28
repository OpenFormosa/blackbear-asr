from dataclasses import dataclass
import torch
from torch.nn import functional as F

@dataclass
class MultimodalBatch:
    input_ids: torch.Tensor
    inputs_embeds: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    audio_span: tuple[int,int]

class Processor:
    def __init__(self,tokenizer,embedding,max_positions):self.tokenizer=tokenizer;self.embedding=embedding;self.max_positions=max_positions
    def build(self,instruction,audio_embeddings,target=None,history='',generation_reserve=128):
        # Resolve existing role strings, with plain text fallback. No token insertion.
        prefix=self.tokenizer.encode('<|user_channel|>'+instruction+'\n'+history+'\n[audio]\n',add_special_tokens=False)
        suffix=self.tokenizer.encode('\n[/audio]\n<|assistant_channel|>',add_special_tokens=False)
        target_ids=[] if target is None else self.tokenizer.encode(target,add_special_tokens=False)+[self.tokenizer.eos_token_id]
        n=audio_embeddings.shape[1];start=len(prefix);end=start+n
        placeholder=self.tokenizer.pad_token_id
        ids=prefix+[placeholder]*n+suffix+target_ids
        if len(ids)+generation_reserve>self.max_positions:raise ValueError('context overflow; no silent truncation')
        tensor=torch.tensor([ids],device=self.embedding.weight.device)
        emb=self.embedding(tensor)
        # Explicit sidecar indexes, not matching every pad token in the text.
        emb=torch.cat([emb[:,:start],audio_embeddings.to(emb.dtype),emb[:,end:]],1)
        labels=torch.full_like(tensor,-100)
        if target_ids:labels[:,-len(target_ids):]=torch.tensor(target_ids,device=tensor.device)
        return MultimodalBatch(tensor,emb,labels,torch.ones_like(tensor),torch.arange(len(ids),device=tensor.device)[None],(start,end))

def sparse_assistant_ce(lm,inputs_embeds,labels,block_size=128):
    """Labels remain unshifted; select predictor positions for target[t+1]."""
    hidden=lm.model(inputs_embeds=inputs_embeds,use_cache=False,return_dict=True).last_hidden_state
    valid=labels[:,1:]!=-100
    states=hidden[:,:-1][valid]; targets=labels[:,1:][valid]
    if not len(targets):return hidden.sum()*0,0
    total=hidden.new_zeros((),dtype=torch.float32)
    for start in range(0,len(targets),block_size):
        def block_loss(h,t):
            return F.cross_entropy(lm.lm_head(h).float(),t,reduction='sum')
        h,t=states[start:start+block_size],targets[start:start+block_size]
        if torch.is_grad_enabled() and len(targets)>block_size:
            # Recompute head/CE in backward instead of retaining every chunk's
            # L x vocabulary softmax for the complete long supervised sequence.
            from torch.utils.checkpoint import checkpoint
            total=total+checkpoint(block_loss,h,t,use_reentrant=False)
        else:total=total+block_loss(h,t)
    return total/len(targets),len(targets)
