"""Structured routing separates perception/lexical tokens from rendering.

No external parser. Natural-language policy predictions are explicitly untrained
until a policy checkpoint has been evaluated. Hard controls override predictions.
"""
import json,hashlib,weakref
import torch
from torch import nn
from .types import InstructionState

RENDER_FIELDS={'format','target_language','normalization','schema','streaming','chunk_ms','committed_output_policy'}
PERCEPTION_FIELDS={'tasks','source_languages','target_speaker','disfluencies','self_repair','include_events','detail','perception_text'}
DEFAULT_POLICY={'tasks':['asr'],'disfluencies':'preserve','self_repair':'preserve','grammar_rewrite':False,'format':'plain','streaming':False,'chunk_ms':640}
POLICY_TASKS=['asr','translation','caption','event_caption','correction','speaker_control']

class InstructionConditioner(nn.Module):
    def __init__(self,cfg,embedding,tokenizer):
        super().__init__(); self.cfg=cfg
        # Weak reference avoids registering/copying a second vocabulary table.
        object.__setattr__(self,'_embedding_ref',weakref.ref(embedding)); self.tokenizer=tokenizer
        self.project=nn.Linear(embedding.embedding_dim,cfg.conditioner_dim)
        layer=nn.TransformerEncoderLayer(cfg.conditioner_dim,cfg.conditioner_heads,cfg.conditioner_ffn,dropout=cfg.dropout,batch_first=True,norm_first=True,activation='gelu')
        self.transformer=nn.TransformerEncoder(layer,cfg.conditioner_layers,enable_nested_tensor=False)
        self.policy_head=nn.Linear(cfg.conditioner_dim,len(POLICY_TASKS))
        self.policy_calibrated=False
    def encode(self,text,controls=None,hotwords=None,speaker_reference=None):
        supplied=controls or {}; controls={**DEFAULT_POLICY,**supplied}
        ids=self.tokenizer.encode(text,add_special_tokens=False)
        if len(ids)>self.cfg.max_instruction_tokens: raise ValueError('instruction exceeds 512 tokens; use separate lexical/history index')
        warnings=[]
        unknown=set(supplied)-PERCEPTION_FIELDS-RENDER_FIELDS-{'grammar_rewrite','lookahead_ms','correction','hotwords','glossary','speaker_reference','draft'}
        if unknown:raise ValueError(f'unsupported hard controls: {sorted(unknown)}')
        if 'tasks' not in supplied:
            warnings.append('WARNING: natural-language policy is uncalibrated; conservative ASR fallback')
        if any(t not in POLICY_TASKS for t in controls['tasks']): raise ValueError('unsupported hard task')
        if controls.get('grammar_rewrite'): warnings.append('WARNING: grammar rewrite is untrained')
        if supplied.get('lookahead_ms',0)!=0: raise ValueError('nonzero lookahead is unverified')
        # Gold structured routing for current engineering stage. Free-form text is
        # retained for policy prediction/decoder, never heuristically parsed as gold.
        perception={k:v for k,v in controls.items() if k in PERCEPTION_FIELDS}
        if speaker_reference is not None: perception['speaker_reference']=speaker_reference
        lexical=hotwords or []
        if len(lexical)>32: raise ValueError('retrieve top_k<=32 before encoder conditioning')
        acoustic_text=json.dumps({'perception':perception,'lexical':lexical},sort_keys=True,ensure_ascii=False)
        aid=self.tokenizer.encode(acoustic_text,add_special_tokens=False)
        if len(aid)>self.cfg.max_instruction_tokens: raise ValueError('routed acoustic instruction exceeds token budget')
        emb=self._embedding_ref()
        if emb is None: raise RuntimeError('shared Barbet embedding owner was released')
        device=self.project.weight.device
        def encode_ids(tokens):
            t=torch.tensor([tokens or [self.tokenizer.bos_token_id or 0]],device=emb.weight.device)
            return self.transformer(self.project(emb(t).to(device=device,dtype=self.project.weight.dtype)))
        tokens=encode_ids(aid)
        natural=encode_ids(ids)
        logits=self.policy_head(natural.mean(1))
        version=hashlib.sha256(acoustic_text.encode()).hexdigest()[:16]
        return InstructionState(tokens,logits,controls,version,text,warnings,'oracle_structured' if 'tasks' in supplied else 'uncalibrated_fallback',lexical)
    def forward(self,*args,**kwargs):return self.encode(*args,**kwargs)
