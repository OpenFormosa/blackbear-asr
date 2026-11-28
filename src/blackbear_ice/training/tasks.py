"""Instruction tasks of S2 / S3, built on the fly from what a row already carries (no new annotation, no generated text).

family          instruction (one of several phrasings)              target                                        needs
transcribe      transcribe / write the lyrics                        transcript with punctuation                   transcript
  .nopunct      ... without punctuation                              ctc_text(transcript)
  .json         ... as JSON with a transcript field                  {"transcript": ...}
hotword         transcribe + a list of words that may occur          transcript (list = words of the row + distractors; 20 % only distractors)
correct         correct this draft against the audio: <draft>        transcript                                    hypothesis of another recogniser
keyword         is "<word>" said?                                    有 / 沒有                                      transcript
language        which language?                                      臺灣華語 / 臺語 / ... (label or source)
caption, emotion, delivery, voice, speakers                          an annotation field                           labels of the row (model generated)
qa              the question of the row                              evidence + answer                             question-answer rows, whole recordings only
timed_lyrics    lyrics with the time of every line                   [mm:ss.x] line                                song line alignment
no_speech       transcribe                                           （沒有語音） / （沒有歌詞）                      rows annotated as having no speech / no vocals
Every text goes through trad.to_traditional in the loader.  `encoder` is the key of twdata.TASKS that conditions the encoder.
"""
import json, re

T = {
    'transcribe': {'asr_zh': ['請將這段語音逐字轉寫成文字。', '把這段話寫成逐字稿。', '請轉寫這段錄音。', '這段語音說了什麼？請逐字寫出來。'],
                   'asr_nan': ['請將這段臺語語音寫成文字。', '這段臺語在說什麼？請寫成中文字幕。', '請把這段臺語錄音轉成文字。'],
                   'lyrics_nan': ['請寫出這段臺語歌曲的歌詞。', '這首臺語歌唱了什麼？請寫出歌詞。'],
                   'lyrics_zh': ['請寫出這段歌曲的歌詞。', '這首歌唱了什麼？請寫出歌詞。', '請聽寫這段歌詞。'],
                   'asr_auto': ['請將這段音訊中的語音或歌詞寫成文字。', '請轉寫這段音訊。', '這段音訊的內容是什麼？請寫成文字。'],
                   # 2026-11-25 (user: Taiwan's common languages and code-switching): the transcript stays in the language that is spoken
                   'asr_en': ['請將這段英語語音逐字轉寫成文字。', '請把這段英文錄音轉成文字。', '這段英語在說什麼？請逐字寫出來。'],
                   'asr_ja': ['請將這段日語語音逐字轉寫成文字。', '請把這段日文錄音轉成文字。', '這段日語在說什麼？請逐字寫出來。'],
                   'asr_hak': ['請將這段客語語音寫成文字。', '請把這段客家話錄音轉成文字。', '這段客語在說什麼？請寫成文字。']},
    'nopunct': ['不要加標點符號。', '輸出不含標點。'],
    'json': ['請以 JSON 格式輸出，欄位名稱為 transcript。', '輸出 JSON：{"transcript": ...}。'],
    'hotword': ['可能出現的詞：{}。', '參考詞彙：{}。', '以下詞彙可能出現在內容中：{}。'],
    'correct': ['請依據音訊校正這份草稿：{}', '以下是初步的辨識結果，請聽音訊修正錯誤：{}'],
    'keyword': ['這段音訊有沒有提到「{}」？', '內容中是否出現「{}」？請回答有或沒有。'],
    'language': ['這段音訊是什麼語言？', '請判斷這段音訊使用的語言。'],
    'languages': ['這段音訊用了哪些語言？請依出現順序回答。', '說話的人用了哪幾種語言？'],   # code-switching rows (twdata.switch_rows)
    'switch': ['這段音訊可能有不只一種語言，請照說話的語言逐字轉寫。', '請逐字轉寫這段音訊，各種語言都照原文寫。'],
    'caption': ['請描述這段音訊。', '這段音訊的內容與情境是什麼？請簡要描述。'],
    'emotion': ['說話者的情緒如何？', '請描述這段語音的情緒。'],
    'delivery': ['說話者的說話方式如何？', '請描述這段語音的表達方式。'],
    'voice': ['請描述說話者的聲音特徵。', '說話者的聲音聽起來如何？'],
    'speakers': ['這段音訊有幾位說話者？', '請判斷是單一說話者還是多位說話者。'],
    'timed_lyrics': ['請寫出歌詞，並在每一行前標上時間。', '請輸出帶時間標記的歌詞。'],
    # 2026-11-22 (user: the encoder must keep paralinguistic information, not only the words): answers measured from the audio itself
    'pitch': ['說話者的音高大約多少？', '請估計說話者的基頻，並說明音高偏高還是偏低。', '說話者的聲音音高如何？'],
    'environment': ['請描述這段錄音的收音環境與音質。', '這段錄音的音質如何？有沒有噪音或回音？', '錄音環境聽起來怎麼樣？'],
}
NO_SPEECH = {'speech': '（沒有語音）', 'song': '（沒有歌詞）'}
LANGUAGE_OF = {'asr_nan': '臺語', 'lyrics_nan': '臺語（歌曲）', 'lyrics_zh': '華語（歌曲）', 'asr_en': '英語', 'asr_ja': '日語', 'asr_hak': '客語'}
DEFAULT_WEIGHTS = {'transcribe': 40, 'nopunct': 6, 'json': 3, 'hotword': 10, 'correct': 6, 'keyword': 4, 'language': 3, 'caption': 8, 'emotion': 4, 'delivery': 3,
                   'voice': 4, 'speakers': 3, 'qa': 25, 'timed_lyrics': 30}
FALLBACK_WORDS = ['臺北', '高雄', '人工智慧', '颱風', '捷運', '選舉', '健保', '半導體', '便當', '夜市', '股票', '疫苗', '手機', '老師', '醫院', '音樂']
_seg = {}


def words(text):
    """content words of a transcript for hot-word lists / keyword questions: Latin words and Han words of 2-5 characters"""
    if 'jieba' not in _seg:
        import jieba, logging
        from pathlib import Path
        from opencc import OpenCC
        jieba.setLogLevel(logging.WARNING); cache = Path(__file__).resolve().parents[3] / 'artifacts/tw/jieba_cache'
        if cache.is_dir(): jieba.dt.tmp_dir = str(cache)   # /tmp/jieba.cache is not writable on the cluster
        _seg['jieba'] = jieba; _seg['t2s'] = OpenCC('t2s')   # the segmenter's dictionary is simplified
    out = []
    for w in _seg['jieba'].cut(text):
        w = w.strip()
        if (re.fullmatch(r'[A-Za-z][A-Za-z\-]{2,}', w) or re.fullmatch(r'[一-鿿]{2,5}', w)) and w not in out: out.append(w)
    return out


def rare(ws):
    """names and terms rather than function words: unknown to the segmenter's dictionary or infrequent in it, or Latin"""
    freq = _seg['jieba'].dt.FREQ
    return [w for w in ws if w[0].isascii() or freq.get(_seg['t2s'].convert(w), 0) < 300]


def stamp(t): return f'[{int(t // 60):02d}:{t % 60:04.1f}]'


def pitch_text(wave):
    """median F0 of the voiced, loud frames (int16 16 kHz) -> answer of the `pitch` task, or None (too little voicing).
    numpy only: librosa.yin (numba) segfaulted the data-loader workers of round 3 (2026-11-22).  YIN difference function per frame
    (1024 samples, hop 256, 60 - 500 Hz), cumulative-mean normalisation, first dip under 0.15, parabolic refinement."""
    import numpy as np
    x = wave.astype(np.float64) / 32768; n, hop, lo, hi = 1024, 256, 16000 // 500, 16000 // 60
    if len(x) < n + hi: return None
    fr = np.lib.stride_tricks.sliding_window_view(x, n + hi)[::hop]; fr = fr[:2000]
    e = np.sqrt((fr[:, :n] ** 2).mean(1)); ok = e > 0.3 * np.median(e[e > 0]) if (e > 0).any() else np.zeros(len(fr), bool)
    fr = fr[ok]
    if len(fr) < 20: return None
    m = 1 << int(np.ceil(np.log2(2 * (n + hi)))); F = np.fft.rfft(fr, m); a = fr[:, :n]
    ac = np.fft.irfft(F * np.conj(np.fft.rfft(a, m)), m)[:, :hi + 1]              # sum_j x[j + tau] x[j], j < n
    c = np.cumsum(fr ** 2, 1); e0 = c[:, n - 1:n]; et = c[:, n - 1:n - 1 + hi + 1] - np.concatenate([np.zeros((len(fr), 1)), c[:, :hi]], 1)
    d = e0 + et - 2 * ac; d[:, 0] = 0
    cm = d[:, 1:] * np.arange(1, hi + 1) / np.maximum(np.cumsum(d[:, 1:], 1), 1e-12); cm = np.concatenate([np.ones((len(fr), 1)), cm], 1)
    f0 = []
    for row in cm:
        idx = np.nonzero(row[lo:hi] < 0.15)[0]
        if not len(idx): continue
        t = lo + idx[0]
        while t + 1 < hi and row[t + 1] < row[t]: t += 1
        if 0 < t < hi:
            y0, y1, y2 = row[t - 1], row[t], row[t + 1]; den = y0 - 2 * y1 + y2; t = t + (0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0)
        f0.append(16000 / t)
    if len(f0) < 20: return None
    hz = float(np.median(f0)); level = '低' if hz < 115 else '偏低' if hz < 150 else '中等' if hz < 190 else '偏高' if hz < 240 else '高'
    return f'音高{level}，基頻約 {int(round(hz / 5) * 5)} Hz。'


def choose(row, rng, weights, pool):
    """row: dict(base=<twdata.TASKS key>, text, kind='speech'|'song', labels={...}|None, drafts=[...], qa=[[q, a], ...], lines=[[seconds, text], ...])
    -> (encoder task key, instruction, AR target, family).  `pool`: words of other rows of the block (distractors), extended here."""
    base = row['base']; text = row.get('text') or ''; lab = row.get('labels') or {}
    enc = 'asr_auto' if row.get('auto') else base   # unspecific instruction and controls for the transcription families
    if not text:
        return enc, rng.choice(T['transcribe'][enc]), NO_SPEECH[row.get('kind', 'speech')], 'no_speech'
    ws = words(text) if (weights.get('hotword') or weights.get('keyword')) else []; mine = rare(ws); cand = {'transcribe': 1, 'nopunct': 1, 'json': 1}
    if mine or pool: cand['hotword'] = 1
    if ws: cand['keyword'] = 1
    if any(d and d != text and len(d) <= 300 for d in row.get('drafts') or []): cand['correct'] = 1
    if lab.get('languages') or base in LANGUAGE_OF: cand['language'] = 1
    for k, f in (('caption', 'caption'), ('emotion', 'emotion'), ('delivery', 'delivery'), ('voice', 'voice_description'), ('speakers', 'speaker_count')):
        if lab.get(f): cand[k] = 1
    if row.get('qa'): cand['qa'] = 1
    if row.get('lines'): cand['timed_lyrics'] = 1
    if row.get('wave') is not None and weights.get('pitch'): cand['pitch'] = 1
    if lab.get('environment'): cand['environment'] = 1
    fam = [k for k in cand if weights.get(k, 0) > 0] or ['transcribe']
    k = rng.choices(fam, [weights.get(x, 1) for x in fam])[0]; ins = rng.choice(T['transcribe'][enc]); out = (enc, ins, text)
    if k == 'nopunct':
        from .text import ctc_text
        out = (enc, ins + rng.choice(T['nopunct']), ctc_text(text))
    elif k == 'json': out = (enc, ins + rng.choice(T['json']), json.dumps({'transcript': text}, ensure_ascii=False))
    elif k == 'hotword':
        true = rng.sample(mine, min(len(mine), rng.randint(1, 3))) if mine and rng.random() > .2 else []
        other = [w for w in pool + FALLBACK_WORDS if w not in text]; lst = true + rng.sample(other, min(len(other), rng.randint(1, 4))); rng.shuffle(lst)
        out = (enc, ins + rng.choice(T['hotword']).format('、'.join(lst)), text) if lst else out
    elif k == 'correct':
        d = rng.choice([d for d in row['drafts'] if d and d != text and len(d) <= 300]); out = ('correct', rng.choice(T['correct']).format(d), text)
    elif k == 'keyword':
        other = [w for w in pool + FALLBACK_WORDS if w not in text]
        if rng.random() < .5 or not other: out = ('qa_speech', rng.choice(T['keyword']).format(rng.choice(ws)), '有')
        else: out = ('qa_speech', rng.choice(T['keyword']).format(rng.choice(other)), '沒有')
    elif k == 'language': out = ('describe', rng.choice(T['language']), LANGUAGE_OF.get(base) or '、'.join(lab['languages']))
    elif k in ('caption', 'emotion', 'delivery', 'voice', 'speakers'):
        out = ('describe', rng.choice(T[k]), lab[{'voice': 'voice_description', 'speakers': 'speaker_count'}.get(k, k)])
    elif k == 'qa':
        q, a = rng.choice(row['qa']); out = ('qa_speech', q, a)
    elif k == 'pitch':
        p = pitch_text(row['wave']); out = ('describe', rng.choice(T['pitch']), p) if p else out
    elif k == 'environment': out = ('describe', rng.choice(T['environment']), lab['environment'])
    elif k == 'timed_lyrics': out = (enc, rng.choice(T['timed_lyrics']), '\n'.join(f'{stamp(t)} {x}' for t, x in row['lines']))
    for w in mine[:4]:
        if w not in pool: pool.append(w)
    del pool[:-200]
    return (*out, k)
