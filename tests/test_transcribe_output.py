"""scripts/transcribe.py writes UTF-8 when its output is redirected, whatever the locale encoding is (cp950 on Windows in Taiwan)."""
import json, os, subprocess, sys
from pathlib import Path

import pytest
pytest.importorskip('soundfile')

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'transcribe.py'
TEXT = '安排胃镜检查，堃'   # cp950 has neither the Simplified characters nor 堃

# Runs the real script with a stand-in model that answers TEXT.
RUN = f"""
import runpy, sys
sys.path.insert(0, {str(SCRIPT.parents[1] / 'src')!r})
import blackbear_ice.api as api
TEXT = {TEXT!a}
class Fake:
    @classmethod
    def from_pretrained(cls, *a, **k): return cls()
    def transcribe(self, *a, **k): return TEXT
    def ask(self, *a, **k): return TEXT
    def segments(self, *a, **k): yield dict(start=0.0, end=1.0, text=TEXT)
    def stream(self, *a, **k):
        yield dict(committed=TEXT, partial='', final=None)
        yield dict(committed=TEXT, partial='', final=TEXT)
api.BlackBearASR = Fake
sys.argv[0] = {str(SCRIPT)!r}
runpy.run_path(sys.argv[0], run_name='__main__')
"""


def run(*args, encoding='cp950'):
    return subprocess.run([sys.executable, '-c', RUN, *args], capture_output=True, text=True, encoding='utf-8', errors='replace',
                          env={**os.environ, 'PYTHONIOENCODING': encoding})


@pytest.mark.parametrize('args, lines', [
    ([], [TEXT]),
    (['--ask', '?'], [TEXT]),
    (['--segments'], [f'[   0.00 -    1.00] {TEXT}']),
    (['--stream'], [f'[committed] {TEXT} | [partial] ', f'[final] {TEXT}']),
])
def test_text(args, lines):
    r = run('a.wav', *args)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == lines


@pytest.mark.parametrize('args', [['--json'], ['--json', '--segments']])
def test_json(args):
    r = run('a.wav', *args)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)['text'] == TEXT


def test_help_where_the_locale_has_no_chinese():
    r = run('--help', encoding='cp1252')   # the help text holds Chinese examples
    assert r.returncode == 0 and '台積電' in r.stdout, r.stderr
