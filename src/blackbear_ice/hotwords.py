from dataclasses import dataclass,field
from difflib import SequenceMatcher

@dataclass
class HotwordItem:
    text: str
    aliases: list[str]=field(default_factory=list)
    language: str | None=None
    weight: float=1.
    scope: str='session'
    pronunciation: str | None=None
    audio_reference: dict | None=None
    available_after_sample: int=0
    expires_after_sample: int | None=None
    speaker: str | None=None
    def __post_init__(self):
        if not self.text or len(self.text)>1024:raise ValueError('invalid hotword')
        if not 0<=self.weight<=2:raise ValueError('lexical prior weight must be bounded [0,2]')

class HotwordRetriever:
    """Bounded lexical candidate screen, not a calibrated acoustic verifier."""
    def __init__(self,items,top_k=32,margin=None):
        if not 0<top_k<=32:raise ValueError('top_k budget')
        self.items=items;self.top_k=top_k;self.margin=margin
    def retrieve(self,neutral_prefix,visible_until,scope='session',speaker=None):
        ranked=[]
        for x in self.items:
            if x.available_after_sample>visible_until or (x.expires_after_sample is not None and x.expires_after_sample<visible_until):continue
            if x.scope not in ('session',scope) or (x.speaker is not None and x.speaker!=speaker):continue
            aliases=[x.text]+x.aliases
            # Query is caller-supplied neutral recognized prefix, not a reference target.
            score=max(SequenceMatcher(None,neutral_prefix.casefold(),a.casefold()).ratio() for a in aliases)*min(1.,x.weight)
            ranked.append((score,x))
        ranked.sort(key=lambda t:(-t[0],t[1].text))
        candidates=[{'item':x,'uncalibrated_score':s} for s,x in ranked[:self.top_k]]
        return {'candidates':candidates,'no_match':True if self.margin is None else not ranked or ranked[0][0]<self.margin,'confidence':None,'calibrated':self.margin is not None,'warning':'uncalibrated retrieval: candidates never force output' if self.margin is None else None}
