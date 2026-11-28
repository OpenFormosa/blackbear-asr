from dataclasses import dataclass,field,fields,is_dataclass
import uuid,torch
from .types import StreamResult,StateSnapshot,EncoderOutput
from .barbet_cache_adapter import BarbetCacheAdapter

def clone_state(value):
    if isinstance(value,torch.Tensor):return value.detach().clone()
    if value is None or isinstance(value,(str,int,float,bool)):return value
    if hasattr(value,'key_cache') and hasattr(value,'ssm_cache'):return BarbetCacheAdapter.clone(value)
    if is_dataclass(value):return type(value)(**{f.name:clone_state(getattr(value,f.name)) for f in fields(value)})
    if isinstance(value,list):return [clone_state(v) for v in value]
    if isinstance(value,tuple):return tuple(clone_state(v) for v in value)
    if isinstance(value,dict):return {k:clone_state(v) for k,v in value.items()}
    raise TypeError(f'unsupported mutable stream-state type: {type(value)}')

@dataclass
class StreamState:
    session_id: str
    encoder: object
    instruction: object
    barbet_cache: object=None
    committed_text: str=''
    pending: str=''
    previous_pending: str=''
    revision_id: int=0
    event_tracks: dict=field(default_factory=dict)
    speaker_memory: dict=field(default_factory=dict)
    seen_samples: int=0
    finished: bool=False
    ctc_ids: list=field(default_factory=list)
    ctc_previous: int | None=None
    canonical_segments: list=field(default_factory=list)
    version: int=1
    backend: str='barbet_continuous'

class StreamController:
    """True append-only audio/text interleaving, with disposable partial branches.

    No learned commit claim: the uncalibrated boundary baseline commits at EOF.
    An explicit observed boundary can enable consecutive-prefix stability.
    """
    def __init__(self,model,acoustic_tokenizer=None,max_new_tokens=32):
        self.model=model;self.acoustic_tokenizer=acoustic_tokenizer;self.max_new_tokens=max_new_tokens
    def initial_state(self,instruction,source_rate=24000,backend='barbet_continuous',session_id=None):
        if backend not in ('barbet_continuous','ctc_engineering_probe'):raise ValueError('unsupported backend')
        return StreamState(session_id or uuid.uuid4().hex,self.model.encoder.initial_state(source_rate),instruction,backend=backend)
    def _append_embeddings(self,s,emb,label):
        if not emb.shape[1]:return None
        seen=0 if s.barbet_cache is None else s.barbet_cache.seen_tokens
        limit=getattr(self.model,'runtime_max_positions',self.model.barbet.config.max_position_embeddings)
        if seen+emb.shape[1]+self.max_new_tokens>limit:raise ValueError('full-history context overflow or verified CPU capacity exceeded; no truncation')
        out=self.model.barbet.model(inputs_embeds=emb,past_key_values=s.barbet_cache,use_cache=True,return_dict=True)
        s.barbet_cache=out.past_key_values;s.canonical_segments.append({'kind':label,'positions':emb.shape[1]})
        return out.last_hidden_state[:,-1]
    def _text_embeddings(self,text):
        ids=self.model.tokenizer.encode(text,add_special_tokens=False)
        t=torch.tensor([ids],device=self.model.barbet.model.embed_tokens.weight.device)
        return self.model.barbet.model.embed_tokens(t)
    def _partial(self,s,last):
        if last is None:return ''
        branch=BarbetCacheAdapter.clone(s.barbet_cache);tokens=[]
        for _ in range(self.max_new_tokens):
            logits=self.model.barbet.lm_head(last).float();logits[:,len(self.model.tokenizer):]=-torch.inf
            token=int(logits.argmax(-1))
            # Chunk termination only. Does not close the audio session.
            if token==self.model.tokenizer.eos_token_id:break
            tokens.append(token);emb=self.model.barbet.model.embed_tokens(torch.tensor([[token]],device=last.device))
            out=self.model.barbet.model(inputs_embeds=emb,past_key_values=branch,use_cache=True,return_dict=True)
            last=out.last_hidden_state[:,-1]
        return self.model.tokenizer.decode(tokens,skip_special_tokens=True)
    def _action(self,s,kind,text,available,span=None,status='partial'):
        s.revision_id+=1
        return {'action':kind,'session_id':s.session_id,'item_id':f'{s.session_id}:text','revision_id':s.revision_id,'instruction_version':s.instruction.version,'available_audio_until_ms':available/24,'source_span':span,'text':text,'event':None,'status':status}
    @torch.no_grad()
    def stream_step(self,audio_packet,stream_state,instruction_update=None,is_final=False,boundary_confirmed=False):
        s=stream_state
        if s.finished:raise ValueError('session closed; create a new session')
        actions=[];self.model.eval()
        if instruction_update is not None:
            changed=instruction_update.version!=s.instruction.version;s.instruction=instruction_update
            if changed and s.backend=='barbet_continuous' and s.barbet_cache is not None:
                self._append_embeddings(s,self._text_embeddings('\n[control update]\n'+s.instruction.decoder_text+'\n'),'instruction_update')
            if changed:actions.append(self._action(s,'WARNING','Conditioned encoder cache resets at next chunk; prior committed text is immutable.',s.seen_samples,status='warning'))
        chunks=self.model.encode_chunk(audio_packet,s.encoder,s.instruction,is_final)
        s.seen_samples=s.encoder.frontend.seen_samples
        for chunk in chunks:
            if s.backend=='ctc_engineering_probe':
                if self.acoustic_tokenizer is None:raise ValueError('CTC tokenizer required')
                raw=self.model.heads.ctc(chunk.h50.values).argmax(-1).flatten().tolist()
                for token in raw:
                    if token!=s.ctc_previous and token!=0:s.ctc_ids.append(token)
                    s.ctc_previous=token
                hypothesis=self.acoustic_tokenizer.decode(s.ctc_ids)
            else:
                if s.barbet_cache is None:self._append_embeddings(s,self._text_embeddings('<|user_channel|>'+s.instruction.decoder_text+'\n[audio stream]\n'),'instruction')
                audio=self.model.bridge_audio(EncoderOutput([chunk])).values.to(self.model.barbet.model.embed_tokens.weight.dtype)
                last=self._append_embeddings(s,audio,'finalized_audio')
                hypothesis=s.committed_text+self._partial(s,last)
            s.previous_pending=s.pending;s.pending=hypothesis
            actions.append(self._action(s,'ADD' if not s.previous_pending else 'UPDATE',hypothesis,chunk.available_until,status='partial'))
            # Conservative stability baseline; no learned WAIT/EMIT inference.
            common=''
            for a,b in zip(s.previous_pending,hypothesis):
                if a!=b:break
                common+=a
            if boundary_confirmed and common.startswith(s.committed_text):
                # Only whole whitespace-delimited words for this English probe.
                boundary=common.rfind(' ')
                if boundary>=len(s.committed_text):self._commit(s,common[:boundary+1],chunk.available_until,actions)
        if is_final:
            self._commit(s,s.pending,s.seen_samples,actions);s.finished=True
        if not chunks and not is_final:pass
        return StreamResult(actions,s,chunks)
    def _commit(self,s,text,available,actions):
        if not text.startswith(s.committed_text):raise ValueError('cannot revise committed prefix')
        addition=text[len(s.committed_text):]
        if not addition:return
        if s.backend=='barbet_continuous':self._append_embeddings(s,self._text_embeddings(addition),'committed_text')
        s.committed_text=text;actions.append(self._action(s,'COMMIT',addition,available,status='committed'))
    def snapshot_state(self,s):
        # Inference tensors only; deep copy tensor graph-free encoder state.
        return StateSnapshot(1,self.model.encoder.revision,clone_state(s))
    def restore_state(self,snapshot):
        if snapshot.version!=1 or snapshot.encoder_revision!=self.model.encoder.revision:raise ValueError('snapshot version mismatch')
        return clone_state(snapshot.payload)
    def event_update(self,s,event_id,label,start_ms,end_ms=None,finished=False):
        if start_ms>s.seen_samples/24 or (end_ms is not None and end_ms>s.seen_samples/24):raise ValueError('future event')
        if not finished and end_ms is not None:raise ValueError('ongoing event has null end')
        if finished and (end_ms is None or end_ms<start_ms):raise ValueError('invalid event end')
        old=s.event_tracks.get(event_id);kind='EVENT_END' if finished else 'EVENT_UPDATE' if old else 'EVENT_START'
        event={'label':label,'start_ms':start_ms,'end_ms':end_ms,'speaker':None,'status':'ended' if finished else 'ongoing','confidence':None}
        s.event_tracks[event_id]=event
        action=self._action(s,kind,'',s.seen_samples,status=event['status']);action['item_id']=event_id;action['event']=event;return action
