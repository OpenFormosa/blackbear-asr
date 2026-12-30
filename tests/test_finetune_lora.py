"""LoRA fine-tuning end to end on the CPU: train, save, load again, transcribe.  A tiny random model with the release layout stands in
for the real one (nothing is downloaded) and the audio is synthetic."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from blackbear_ice.api import BlackBearASR, load_audio
from blackbear_ice.checkpoint_loader import load_barbet
from blackbear_ice.config import ICEConfig
from blackbear_ice.model import BlackBearICE
from blackbear_ice.training.lora import TARGETS, add_lora, merge_lora, save_lora
from blackbear_ice.training.twtrain import Core

SCRIPTS = Path(__file__).resolve().parent.parent / 'scripts'
LOSS = {'ar': 1., 'ctc': .3, 'anchor': .1}

# The layer names of Barbet (model.layers.N.mixer.q_proj, model.layers.N.mlp.up_proj) in a two-layer causal decoder without a cache
BARBET = '''
import torch
from torch import nn
from torch.nn import functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPast


class BarbetConfig(PretrainedConfig):
    model_type = 'barbet'
    def __init__(self, vocab_size=300, hidden_size=32, max_position_embeddings=4096, **kw):
        super().__init__(**kw); self.vocab_size, self.hidden_size, self.max_position_embeddings = vocab_size, hidden_size, max_position_embeddings


class Mixer(nn.Module):
    def __init__(self, d):
        super().__init__(); self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(d, d, bias=False) for _ in range(4))
    def forward(self, x): return self.o_proj(F.scaled_dot_product_attention(self.q_proj(x), self.k_proj(x), self.v_proj(x), is_causal=True))


class Mamba(nn.Module):
    def __init__(self, d): super().__init__(); self.in_proj_x = nn.Linear(d, d, bias=False)
    def forward(self, x): return self.in_proj_x(x)


class MLP(nn.Module):
    def __init__(self, d): super().__init__(); self.up_proj = nn.Linear(d, 2 * d, bias=False); self.down_proj = nn.Linear(2 * d, d, bias=False)
    def forward(self, x): return self.down_proj(F.silu(self.up_proj(x)))


class Layer(nn.Module):
    def __init__(self, d, mixer): super().__init__(); self.mixer, self.mlp = mixer(d), MLP(d)
    def forward(self, x): x = x + self.mixer(x); return x + self.mlp(x)


class BarbetModel(nn.Module):
    def __init__(self, cfg):
        super().__init__(); self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size); self.gradient_checkpointing = False
        self.layers = nn.ModuleList([Layer(cfg.hidden_size, Mixer), Layer(cfg.hidden_size, Mamba)])
    def forward(self, inputs_embeds, attention_mask=None, past_key_values=None, use_cache=False, return_dict=True):
        x = inputs_embeds if past_key_values is None else torch.cat([past_key_values, inputs_embeds], 1); seen = x
        for layer in self.layers: x = layer(x)
        return BaseModelOutputWithPast(last_hidden_state=x, past_key_values=seen if use_cache else None)


class BarbetForCausalLM(PreTrainedModel):
    config_class = BarbetConfig; supports_gradient_checkpointing = True
    def __init__(self, cfg):
        super().__init__(cfg); self.model = BarbetModel(cfg); self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
'''


def _script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f'{name}.py'); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod); return mod


def _run(monkeypatch, name, *argv):
    monkeypatch.setattr(sys, 'argv', [name, *map(str, argv)]); _script(name).main()


def _bytes_tokenizer(specials):
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet()); vocab = {t: i for i, t in enumerate(specials + alphabet)}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token='<unk>')); tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel(); return tok


@pytest.fixture(scope='module')
def release(tmp_path_factory):
    """a folder that BlackBearASR.from_pretrained accepts, 32 wide, random weights"""
    torch.manual_seed(0); path = tmp_path_factory.mktemp('model') / 'tiny'; lm_dir = path / 'barbet'; lm_dir.mkdir(parents=True)
    (path / 'config.json').write_text(json.dumps({'sample_rate': 16000, 'loss': LOSS}))
    actok = _bytes_tokenizer(['<ctc_blank>', '<unk>']); actok.save(str(path / 'acoustic_tokenizer.json'))
    cfg = ICEConfig.tiny(acoustic_vocab_size=actok.get_vocab_size()); cfg.save(path / 'encoder_config.yaml')
    (lm_dir / 'modeling_barbet.py').write_text(BARBET)
    (lm_dir / 'config.json').write_text(json.dumps({'model_type': 'barbet', 'vocab_size': 300, 'hidden_size': 32, 'tie_word_embeddings': True}))
    PreTrainedTokenizerFast(tokenizer_object=_bytes_tokenizer(['<pad>', '<unk>', '<s>', '</s>']), pad_token='<pad>', unk_token='<unk>', bos_token='<s>', eos_token='</s>').save_pretrained(lm_dir)
    d = 32; shapes = {'model.embed_tokens.weight': (300, d), 'model.layers.1.mixer.in_proj_x.weight': (d, d)}
    shapes |= {f'model.layers.0.mixer.{k}_proj.weight': (d, d) for k in 'qkvo'}
    for i in range(2): shapes |= {f'model.layers.{i}.mlp.up_proj.weight': (2 * d, d), f'model.layers.{i}.mlp.down_proj.weight': (d, 2 * d)}
    save_file({k: torch.randn(s) * .2 for k, s in shapes.items()}, str(lm_dir / 'model.safetensors'), metadata={'format': 'pt'})
    lm, tok = load_barbet(lm_dir); ice = BlackBearICE(cfg, lm, tok); core = Core(ice, 's3', LOSS, lm='full', lm_checkpoint=False)
    own = lambda state: {k: v.detach().contiguous().clone() for k, v in state.items()}
    save_file(own(ice.acoustic_state_dict()), str(path / 'acoustic.safetensors')); save_file(own(core.aux.state_dict()), str(path / 'aux.safetensors'))
    return path


@pytest.fixture(scope='module')
def clips(tmp_path_factory):
    path = tmp_path_factory.mktemp('clips'); rng = np.random.default_rng(0); rows = []
    for i, text in enumerate(['今天天氣很好。', '測試 LoRA', '三段合成音']):
        t = np.arange(int(16000 * (1.5 + .2 * i))) / 16000
        sf.write(path / f'{i}.wav', .3 * np.sin(2 * np.pi * (200 + 90 * i) * t) + .02 * rng.standard_normal(len(t)), 16000)
        rows.append(json.dumps({'audio': f'{i}.wav', 'text': text, 'language': 'zh'}, ensure_ascii=False))
    (path / 'train.jsonl').write_text('\n'.join(rows), encoding='utf-8'); return path


@pytest.fixture(autouse=True)
def cpu(monkeypatch): monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


def _finetune(monkeypatch, release, clips, out, *extra):
    _run(monkeypatch, 'finetune', '--model', release, '--train', clips / 'train.jsonl', '--out', out, '--check-pairs', 0, '--epochs', 9, *extra)


def _hidden(asr, clip):
    """what the language model computes for a clip: every layer that can carry an adapter contributes"""
    with torch.no_grad(): return asr.core.ice.barbet.model(asr._audio_embeddings(load_audio(clip), 'asr_zh')).last_hidden_state


def test_train_save_load_transcribe(monkeypatch, capsys, release, clips, tmp_path):
    out, merged = tmp_path / 'lora', tmp_path / 'merged'; clip = clips / '0.wav'
    _finetune(monkeypatch, release, clips, out, '--train-part', 'lora', '--lora-rank', 4, '--lora-alpha', 8, '--lr-lora', .01, '--max-steps', 2)
    assert sorted(p.name for p in out.iterdir()) == ['lora.safetensors', 'lora_config.json']
    state = load_file(str(out / 'lora.safetensors')); config = json.loads((out / 'lora_config.json').read_text(encoding='utf-8'))
    assert (config['rank'], config['alpha'], config['targets']) == (4, 8, list(TARGETS)) and Path(config['base_model']) == release.resolve()
    assert not any('mamba' in k or 'in_proj' in k or 'heads.' in k for k in state)
    assert all(v.abs().sum() > 0 for k, v in state.items() if k.endswith('.b'))      # every adapter received a gradient

    before, after = BlackBearASR.from_pretrained(str(release)), BlackBearASR.from_pretrained(str(out))
    assert not torch.allclose(_hidden(before, clip), _hidden(after, clip), atol=1e-4)
    _run(monkeypatch, 'merge_lora', out, '--out', merged)
    full = BlackBearASR.from_pretrained(str(merged)); assert torch.allclose(_hidden(full, clip), _hidden(after, clip), atol=1e-5)
    capsys.readouterr(); texts = []
    for model in (out, merged):
        _run(monkeypatch, 'transcribe', '--model', model, '--json', clip); texts.append(json.loads(capsys.readouterr().out)['text'])
    assert texts[0] == texts[1] == after.transcribe(str(clip))


def test_saved_adapter_computes_what_was_trained(release, clips, tmp_path):
    asr = BlackBearASR.from_pretrained(str(release)); plain = _hidden(asr, clips / '1.wav')
    layers = add_lora(asr.core, rank=3, alpha=5)
    assert torch.equal(_hidden(asr.core.eval() and asr, clips / '1.wav'), plain)        # a new adapter changes nothing
    assert {n for n, p in asr.core.named_parameters() if p.requires_grad} == {f'{n}.{k}' for n in layers for k in 'ab'}
    torch.manual_seed(1)
    for m in layers.values(): torch.nn.init.normal_(m.b, std=.05)
    trained = _hidden(asr, clips / '1.wav'); save_lora(layers, tmp_path, base_model=str(release), base_revision=None, targets=list(TARGETS), rank=3, alpha=5)
    assert not torch.allclose(trained, plain, atol=1e-3)
    assert torch.allclose(_hidden(BlackBearASR.from_pretrained(str(tmp_path)), clips / '1.wav'), trained, atol=1e-5)


def test_output_keeps_the_dtype_of_the_plain_layer_under_autocast(release):
    asr = BlackBearASR.from_pretrained(str(release)); layer = next(iter(add_lora(asr.core, ['lm-mlp']).values())); x = torch.randn(2, layer.base.in_features)
    with torch.autocast('cpu', torch.bfloat16): assert layer(x).dtype == layer.base(x).dtype == torch.bfloat16


@pytest.mark.parametrize('target', list(TARGETS))
def test_targets_select_layers(release, target):
    core = BlackBearASR.from_pretrained(str(release)).core; layers = add_lora(core, [target])
    part = {'encoder': 'encoder.stages.', 'bridge': 'bridge.layers.', 'lm-attention': 'barbet.model.layers.0.mixer.', 'lm-mlp': 'barbet.model.layers.'}[target]
    assert all(n.startswith(part) for n in layers) and len(layers) == {'encoder': 3 * 8, 'bridge': 2, 'lm-attention': 4, 'lm-mlp': 4}[target]


def test_resume_continues_the_adapter(monkeypatch, capsys, release, clips, tmp_path):
    out = tmp_path / 'lora'; args = ['--train-part', 'lora', '--lora-targets', 'bridge,lm-mlp', '--lora-rank', 2, '--save-every', 1, '--max-batch-seconds', 2]
    _finetune(monkeypatch, release, clips, out, *args, '--max-steps', 2)
    assert json.loads((out / 'last' / 'step.json').read_text())['step'] == 1
    kept = load_file(str(out / 'last' / 'lora.safetensors'))
    _finetune(monkeypatch, release, clips, out, *args, '--max-steps', 2, '--resume', '--lr-lora', 0)
    assert 'at step 1' in capsys.readouterr().out
    done = load_file(str(out / 'lora.safetensors')); assert all(torch.equal(done[k], kept[k]) for k in kept)     # learning rate 0: the loaded weights
    with pytest.raises(SystemExit, match='other LoRA options'): _finetune(monkeypatch, release, clips, out, *args, '--resume', '--lora-alpha', 7)
    with pytest.raises(SystemExit, match='already holds a LoRA adapter'): _finetune(monkeypatch, release, clips, out, '--resume')


def test_base_model_from_the_hub_keeps_its_revision(monkeypatch, release, clips, tmp_path):
    import huggingface_hub
    asked = []; snapshot = tmp_path / 'snapshots' / 'c0ffee'; shutil.copytree(release, snapshot)
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', lambda repo, **kw: asked.append((repo, kw.get('revision'))) or str(snapshot))
    _finetune(monkeypatch, 'someone/tiny', clips, tmp_path / 'lora', '--train-part', 'lora', '--lora-targets', 'bridge', '--max-steps', 1)
    config = json.loads((tmp_path / 'lora' / 'lora_config.json').read_text(encoding='utf-8'))
    assert (config['base_model'], config['base_revision']) == ('someone/tiny', 'c0ffee')
    asked.clear(); BlackBearASR.from_pretrained(str(tmp_path / 'lora')); assert asked == [('someone/tiny', 'c0ffee')]


def test_wrong_input_is_refused(monkeypatch, release, clips, tmp_path):
    asr = BlackBearASR.from_pretrained(str(release)); layers = add_lora(asr.core, ['bridge'], rank=2)
    config = dict(base_revision=None, targets=['bridge'], rank=2, alpha=2); save_lora(layers, tmp_path / 'a', base_model=str(release), **config)
    with pytest.raises(ValueError, match='merge the LoRA adapter first'): BlackBearASR.from_pretrained(str(tmp_path / 'a'), decoder='mlx')
    with pytest.raises(SystemExit, match='merge it first'): _finetune(monkeypatch, tmp_path / 'a', clips, tmp_path / 'b')
    save_lora(layers, tmp_path / 'gone', base_model=str(tmp_path / 'nowhere'), **config)
    with pytest.raises(FileNotFoundError, match='base_model'): BlackBearASR.from_pretrained(str(tmp_path / 'gone'))
    other = torch.nn.Module(); other.bridge = torch.nn.Module(); other.bridge.layers = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Linear(4, 4))
    with pytest.raises(ValueError, match='does not fit'): merge_lora(other, tmp_path / 'a')
    with pytest.raises(ValueError, match='must be chosen from'): add_lora(asr.core, ['heads'])


@pytest.mark.parametrize('part', ['acoustic', 'all'])
def test_other_train_parts_still_write_a_full_model(monkeypatch, release, clips, tmp_path, part):
    _finetune(monkeypatch, release, clips, tmp_path / part, '--train-part', part, '--max-steps', 1)
    assert (tmp_path / part / 'acoustic.safetensors').exists() and not (tmp_path / part / 'lora_config.json').exists()
    old, new = (load_file(str(p / 'barbet' / 'model.safetensors')) for p in (release, tmp_path / part))
    assert all(torch.equal(old[k], new[k]) for k in old) == (part == 'acoustic')
    assert isinstance(BlackBearASR.from_pretrained(str(tmp_path / part)).transcribe(str(clips / '0.wav')), str)
