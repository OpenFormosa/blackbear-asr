from tokenizers import Tokenizer,models,trainers,pre_tokenizers,decoders

class AcousticTokenizer:
    blank_id=0
    def __init__(self,tokenizer): self.tokenizer=tokenizer
    @classmethod
    def train(cls,rows,vocab_size=8192):
        if any(r['split']!='train' for r in rows):raise ValueError('acoustic tokenizer must train only on train split')
        tok=Tokenizer(models.BPE(unk_token='<unk>',byte_fallback=True))
        tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=True)
        tok.decoder=decoders.ByteLevel()
        # 256-byte alphabet guarantees arbitrary UTF-8 input coverage.
        trainer=trainers.BpeTrainer(vocab_size=vocab_size,special_tokens=['<ctc_blank>','<unk>'],initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),min_frequency=2)
        tok.train_from_iterator((r['targets']['transcript'] for r in rows if r['targets'].get('transcript') is not None),trainer=trainer)
        return cls(tok)
    def encode(self,s):return self.tokenizer.encode(s).ids
    def decode(self,ids):return self.tokenizer.decode(ids,skip_special_tokens=True)
    def greedy(self,logits):
        ids=logits.argmax(-1).flatten().tolist(); collapsed=[];last=None
        for t in ids:
            if t!=last and t!=self.blank_id:collapsed.append(t)
            last=t
        return self.decode(collapsed)
    def save(self,path):self.tokenizer.save(str(path))
    @classmethod
    def load(cls,path):return cls(Tokenizer.from_file(str(path)))
    def __len__(self):return self.tokenizer.get_vocab_size()
