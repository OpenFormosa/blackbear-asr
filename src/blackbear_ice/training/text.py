"""Text helpers and the encoder task table (the part of the internal data loader that inference and fine-tuning need)."""
import re, unicodedata

_SPACE_CJK = re.compile(r'(?<=[\u2e80-\u9fff\uf900-\ufaff])\s+|\s+(?=[\u2e80-\u9fff\uf900-\ufaff])')

TASKS = {
    'asr_zh': ('請將這段語音逐字轉寫成文字。', {'tasks': ['asr'], 'source_languages': ['zh-TW']}),
    'asr_nan': ('請將這段臺語語音寫成文字。', {'tasks': ['asr'], 'source_languages': ['nan-TW']}),
    'lyrics_nan': ('請寫出這段臺語歌曲的歌詞。', {'tasks': ['asr'], 'source_languages': ['nan-TW'], 'perception_text': 'singing with music'}),
    'lyrics_zh': ('請寫出這段歌曲的歌詞。', {'tasks': ['asr'], 'source_languages': ['zh-TW'], 'perception_text': 'singing with music'}),
    # nothing said about language or kind of audio: the model has to hear whether it is Mandarin or Taiwanese, speech or singing
    'asr_auto': ('請將這段音訊中的語音或歌詞寫成文字。', {'tasks': ['asr']}),
    'asr_en': ('請將這段英語語音逐字轉寫成文字。', {'tasks': ['asr'], 'source_languages': ['en']}),
    'asr_ja': ('請將這段日語語音逐字轉寫成文字。', {'tasks': ['asr'], 'source_languages': ['ja']}),
    'asr_hak': ('請將這段客語語音寫成文字。', {'tasks': ['asr'], 'source_languages': ['hak-TW']}),
    'music_qa': (None, {'tasks': ['caption'], 'perception_text': 'music'}),
    # instruction tasks of S2 / S3 (tasks.py); the instruction text is chosen per row
    'describe': (None, {'tasks': ['caption']}),
    'qa_speech': (None, {'tasks': ['caption'], 'perception_text': 'spoken content'}),
    'correct': (None, {'tasks': ['correction']}),
}


def ctc_text(text):
    """Target of the acoustic CTC: what was said, without layout.  NFKC; punctuation and symbols removed except '%' and a
    decimal point between digits; spaces only between non-CJK words.  Case and digits are kept as transcribed."""
    t = unicodedata.normalize('NFKC', text or ''); out = []
    for i, ch in enumerate(t):
        c = unicodedata.category(ch)
        if c[0] in 'LNM' or ch == '%': out.append(ch)
        elif ch == '.' and 0 < i < len(t) - 1 and t[i - 1].isdigit() and t[i + 1].isdigit(): out.append(ch)
        else: out.append(' ')
    return _SPACE_CJK.sub('', ' '.join(''.join(out).split()))


