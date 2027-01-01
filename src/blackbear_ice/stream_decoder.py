"""Decoder state of live captions (#35), used by api.BlackBearASR.stream() with the PyTorch decoder."""
import torch

from .barbet_cache_adapter import BarbetCacheAdapter


class StreamDecoder:
    """Barbet's state after the instruction and all audio so far.  Each step feeds only the new audio embeddings; the partial
    transcript is written on a branch of that state (closing tokens, forced start, generated text) that is thrown away afterwards."""

    def __init__(self, asr, instruction: str):
        self.asr = asr; self.instruction = instruction; self.cache = None

    @torch.no_grad()
    def feed(self, audio: torch.Tensor) -> None:
        """audio: the embeddings that follow the previous call, [1, n, lm_dim]"""
        core, device = self.asr.core, self.asr.device; model = core.ice.barbet.model; emb = model.embed_tokens
        values = audio.to(emb.weight.device, emb.weight.dtype)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            if self.cache is None:
                values = torch.cat([emb(torch.tensor([core.prefix(self.instruction)], device=emb.weight.device)), values], 1)
            if values.shape[1]: self.cache = model(inputs_embeds=values, past_key_values=self.cache, use_cache=True, return_dict=True).past_key_values

    def partial(self, max_new_tokens: int, answer: str = '') -> str:
        """The same text as asr._decode() on all audio so far"""
        core = self.asr.core
        closing = len(core.suffix) + len(core.ice.tokenizer.encode(answer, add_special_tokens=False))
        BarbetCacheAdapter.reserve(self.cache, closing + max_new_tokens)
        return self.asr._decode(None, self.instruction, max_new_tokens, answer=answer, cache=BarbetCacheAdapter.branch(self.cache))
