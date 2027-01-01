from pathlib import Path
import json,torch,soundfile as sf
from safetensors.torch import load_file
from .config import ICEConfig
from .checkpoint_loader import load_barbet,sha256
from .model import BlackBearICE
from .data.tokenizer import AcousticTokenizer
from .types import TranscriptResult

class LocalInference:
    def __init__(self,export_dir,verify=True):
        self.root=Path(export_dir).resolve();self.manifest=json.loads((self.root/'manifest.json').read_text())
        if verify:
            for name,digest in self.manifest['files'].items():
                if sha256(self.root/name)!=digest:raise ValueError(f'export integrity mismatch: {name}')
        cfg=ICEConfig(**json.loads((self.root/'config.json').read_text()))
        barbet,tok=load_barbet(self.root/'barbet');self.model=BlackBearICE(cfg,barbet,tok)
        self.model.load_acoustic_state_dict(load_file(str(self.root/'ice.safetensors')));self.model.eval()
        self.model.encoder.revision=self.manifest['encoder_revision']
        self.model.runtime_max_positions=self.manifest.get('cpu_verified_position_limit',512)
        self.model.processor.max_positions=min(self.model.processor.max_positions,self.model.runtime_max_positions)
        self.acoustic_tokenizer=AcousticTokenizer.load(self.root/'acoustic_tokenizer.json')
        caps=json.loads((self.root/'capability_matrix.json').read_text())
        self.model.capabilities={k:v.get('passed',False) for k,v in caps.items() if isinstance(v,dict)}
    def load_audio(self,path,channel=None):
        waveform,sr=sf.read(path,dtype='float32',always_2d=True)
        if len(waveform)==0:raise ValueError('empty/corrupt audio file')
        if waveform.shape[1]>1 and channel is None:raise ValueError('multichannel requires --channel; original file preserved')
        selected=waveform[:,0 if channel is None else channel]
        if not torch.isfinite(torch.from_numpy(selected)).all():raise ValueError('nonfinite audio')
        return torch.from_numpy(selected),sr
    @torch.no_grad()
    def transcribe(self,path,instruction='Transcribe the spoken English words faithfully.',backend='ctc',channel=None,max_new_tokens=64):
        audio,sr=self.load_audio(path,channel)
        if backend=='barbet':return self.model.generate_offline(audio,instruction,{'tasks':['asr'],'source_languages':['en']},source_rate=sr,max_new_tokens=max_new_tokens,allow_untrained=True)
        if backend!='ctc':raise ValueError('backend must be ctc or barbet')
        ins=self.model.encode_instruction(instruction,{'tasks':['asr'],'source_languages':['en']})
        out=self.model.encode_offline(audio,ins,source_rate=sr)
        text=self.acoustic_tokenizer.greedy(self.model.heads.ctc(out.h50.values))
        return TranscriptResult(text,warnings=['Tiny CTC engineering checkpoint; no general ASR quality claim.'],backend='ctc_engineering_probe')

def cli():
    import argparse,sys
    from .serialization import Serializer
    p=argparse.ArgumentParser();p.add_argument('--export',required=True);p.add_argument('--audio',required=True);p.add_argument('--backend',choices=['ctc','barbet'],default='ctc');p.add_argument('--format',choices=['plain','json','srt','vtt'],default='json');p.add_argument('--channel',type=int);p.add_argument('--max-new-tokens',type=int,default=32);p.add_argument('--output');a=p.parse_args()
    torch.set_num_threads(2);api=LocalInference(a.export);r=api.transcribe(a.audio,backend=a.backend,channel=a.channel,max_new_tokens=a.max_new_tokens);s=Serializer.serialize(r,a.format)
    if a.output:Path(a.output).write_text(s,encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')  # redirected output otherwise uses the locale encoding (cp950 on Windows in Taiwan)
    print(s)
