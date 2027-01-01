"""Files and redirected output are UTF-8 whatever the locale encoding is (cp950 on Windows in Taiwan).

The two reading tests can only fail where the locale encoding is not UTF-8; the command-line tests set it themselves.
"""
import json, os, subprocess, sys
from pathlib import Path

import pytest

from blackbear_ice.config import ICEConfig
from blackbear_ice.data.schema import read_manifest

SRC = str(Path(__file__).resolve().parents[1] / 'src')
TEXT = '安排胃镜检查'   # Simplified on purpose: cp950 cannot encode it

# Runs the real cli() with a stand-in model that returns TEXT.
CLI = f"""
import sys; sys.path.insert(0, {SRC!r})
import blackbear_ice.inference as m
from blackbear_ice.types import TranscriptResult
class Fake:
    def __init__(self, *a): pass
    def transcribe(self, *a, **k): return TranscriptResult({TEXT!a})
m.LocalInference = Fake; m.cli()
"""


def test_read_manifest(tmp_path):
    row = dict(schema_version='blackbear-ice/1', id='a', group_id='g', split='train', instruction='', control={}, annotation={},
               audio=dict(uri='a.wav', sha256='x', start_sample=0, end_sample=1, sample_rate=16000),
               targets=dict(transcript=TEXT), provenance=dict(revision='1', license_ref='CC0'))
    path = tmp_path / 'train.jsonl'; path.write_text(json.dumps(row, ensure_ascii=False) + '\n', encoding='utf-8')
    assert read_manifest(path, verify_audio=False)[0]['targets']['transcript'] == TEXT


def test_config_with_a_chinese_comment(tmp_path):
    path = tmp_path / 'config.yaml'; path.write_text('# 模型設定\nmodel_dim: 640\n', encoding='utf-8')
    assert ICEConfig.load(path).model_dim == 640


@pytest.mark.parametrize('to_file', [False, True])
def test_inference_cli(tmp_path, to_file):
    pytest.importorskip('soundfile')
    out = tmp_path / 'out.txt'
    run = subprocess.run([sys.executable, '-c', CLI, '--export', 'x', '--audio', 'x', '--format', 'plain',
                          *(['--output', str(out)] if to_file else [])],
                         capture_output=True, text=True, encoding='utf-8', env={**os.environ, 'PYTHONIOENCODING': 'cp950'})
    assert run.returncode == 0 and run.stdout.strip() == TEXT, run.stderr
    if to_file: assert out.read_text(encoding='utf-8') == TEXT
