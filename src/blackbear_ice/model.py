import torch
from torch import nn
from .encoder import ICEEncoder
from .instruction import InstructionConditioner
from .bridge import AudioBridge
from .heads import AcousticHeads
from .processor import Processor,sparse_assistant_ce
from .types import LossBundle,TranscriptResult,EncoderOutput

class BlackBearICE(nn.Module):
    def __init__(self,cfg,barbet,tokenizer):
        super().__init__();self.config=cfg;self.barbet=barbet;self.tokenizer=tokenizer
        self.encoder=ICEEncoder(cfg)
        self.conditioner=InstructionConditioner(cfg,barbet.model.embed_tokens,tokenizer)
        self.bridge=AudioBridge(cfg.model_dim,barbet.config.hidden_size)
        self.heads=AcousticHeads(cfg)
        self.processor=Processor(tokenizer,barbet.model.embed_tokens,barbet.config.max_position_embeddings)
        self.capabilities={'asr':False,'translation':False,'caption':False,'correction':False}
    def train(self,mode=True):
        super().train(mode);self.barbet.eval();return self
    def encode_instruction(self,text,controls=None,hotwords=None,speaker_reference=None):return self.conditioner(text,controls,hotwords,speaker_reference)
    def encode_chunk(self,waveform,state,instruction,is_final=False):return self.encoder.encode_chunk(waveform,state,instruction,is_final)
    def encode_offline(self,waveform,instruction,policy='offline_streaming_policy',source_rate=24000):return self.encoder.encode_offline(waveform,instruction,policy,source_rate)
    def bridge_audio(self,encoder_output):return self.bridge(encoder_output)
    def forward_multimodal(self,batch):
        loss,count=sparse_assistant_ce(self.barbet,batch.inputs_embeds,batch.labels)
        return LossBundle(loss,{'ar':loss},{'ar':count})
    def acoustic_state_dict(self):return {k:v for k,v in self.state_dict().items() if not k.startswith('barbet.')}
    def load_acoustic_state_dict(self,state):
        # Each new module loads strictly; reject extra or missing top-level keys.
        expected=set(self.acoustic_state_dict())
        if set(state)!=expected:raise ValueError(f'acoustic keys mismatch: {set(state)^expected}')
        for n in ('encoder','conditioner','bridge','heads'):
            getattr(self,n).load_state_dict({k[len(n)+1:]:v for k,v in state.items() if k.startswith(n+'.')},strict=True)
    @torch.no_grad()
    def generate_offline(self,audio,instruction,controls=None,source_rate=24000,max_new_tokens=128,allow_untrained=False):
        controls=controls or {'tasks':['asr']}
        unsupported=[t for t in controls.get('tasks',['asr']) if not self.capabilities.get(t,False)]
        if unsupported and not allow_untrained:raise RuntimeError(f'capabilities have not passed quality validation: {unsupported}; raw diagnostic output requires allow_untrained=True')
        self.eval();ins=self.encode_instruction(instruction,controls)
        out=self.encode_offline(audio,ins,source_rate=source_rate)
        if not out.chunks:return TranscriptResult('',warnings=['empty input'],backend='barbet_continuous')
        emb=self.bridge_audio(out).values
        batch=self.processor.build(instruction,emb,generation_reserve=max_new_tokens)
        cache=None;values=batch.inputs_embeds;ids=[]
        for _ in range(max_new_tokens):
            result=self.barbet.model(inputs_embeds=values,past_key_values=cache,use_cache=True,return_dict=True)
            logits=self.barbet.lm_head(result.last_hidden_state[:,-1]).float();logits[:,len(self.tokenizer):]=-torch.inf
            token=int(logits.argmax(-1));cache=result.past_key_values
            if token==self.tokenizer.eos_token_id:break
            ids.append(token);values=self.barbet.model.embed_tokens(torch.tensor([[token]],device=values.device))
        return TranscriptResult(self.tokenizer.decode(ids,skip_special_tokens=True),warnings=ins.warnings+(['WARNING: diagnostic output; requested capability has not passed quality validation'] if unsupported else []))

    def encode_preprocessed(self,mel,instruction,total_samples):
        """Fixed log-Mel cache only: no learned or conditioned features cross steps."""
        s=self.encoder.initial_state();step=self.config.chunk_ms*24;remaining=mel;chunks=[]
        for cutoff in range(step,total_samples+1,step):
            mask=(remaining.time.available<=cutoff)&((remaining.time.represented[:,1]-remaining.time.represented[:,0])==self.config.win_length)
            if remaining.time.requires_eof is not None:mask=mask&~remaining.time.requires_eof
            if mask.any():chunks.append(self.encoder._process(remaining.select(mask),s,instruction,cutoff))
            remaining=remaining.select(~mask)
        if len(remaining.time):chunks.append(self.encoder._process(remaining,s,instruction,total_samples))
        return EncoderOutput(chunks)
