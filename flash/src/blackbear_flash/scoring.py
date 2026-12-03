"""Text normalization and error rate behind every number in README.md and docs/USAGE_REPORT.md.

Both the reference and the hypothesis go through `units()`:
  1. Unicode NFKC (full-width -> half-width).
  2. 'GPT-4' keeps its number: a hyphen between a Latin letter and a digit becomes a space.
  3. Arabic numbers are read out in Chinese (cn2an 'an2cn'): '23' -> '二十三'.
  4. OpenCC s2tw: Simplified -> Traditional (Taiwan).
  5. Lower case.
  6. Split into units: every Han character is one unit, every run of other letters / digits is one word.
     Punctuation, symbols and spaces are dropped.
On pure Chinese text the result is the CER.  `collapse()` is the loop guard applied to every system's hypothesis
before scoring (README numbers are reported with it).

    pip install -e ".[eval]"
    from blackbear_ice.evaluation.scoring import error_rate
    error_rate([("我有23元。", "我有二十三元")])   # -> 0.0
"""
import re, unicodedata

_HAN = re.compile(r'[㐀-䶿一-鿿豈-﫿\U00020000-\U0003ffff]')
_NUM = re.compile(r'\d')
_tools = {}


def _defaults():
    if not _tools:
        import cn2an
        from opencc import OpenCC
        _tools['cc'] = OpenCC('s2tw'); _tools['an2cn'] = lambda t: cn2an.transform(t, 'an2cn')
    return _tools['cc'], _tools['an2cn']


def units(text, cc=None, an2cn=None):
    """What is compared: Han characters one by one, Latin / other-script words whole."""
    if cc is None or an2cn is None:
        dcc, dan = _defaults(); cc = cc or dcc; an2cn = an2cn or dan
    t = re.sub(r'(?<=[A-Za-z])-(?=\d)', ' ', unicodedata.normalize('NFKC', text or ''))   # 'GPT-4' is not minus four
    if _NUM.search(t):
        try: t = an2cn(t)
        except Exception: pass
    t = cc.convert(t).lower(); out = []; word = ''
    for ch in t:
        if _HAN.match(ch):
            if word: out.append(word); word = ''
            out.append(ch)
        elif unicodedata.category(ch)[0] in 'LNM': word += ch
        else:
            if word: out.append(word); word = ''
    if word: out.append(word)
    return out


def collapse(u, longest=24):
    """Loop guard as a post-process, the same for every system: a stretch of units that repeats without a break (period up to 24
    units; 8 times for one unit, 5 times for 2 - 3 units, 4 times for longer ones) is kept once."""
    out = []; i = 0
    while i < len(u):
        for p in range(1, min(longest, (len(u) - i) // 2) + 1):
            k = 1
            while u[i + k * p:i + (k + 1) * p] == u[i:i + p]: k += 1
            if k >= (8 if p == 1 else 5 if p <= 3 else 4):
                out += u[i:i + p]; i += k * p; break
        else:
            out.append(u[i]); i += 1
    return out


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def error_rate(pairs, guard=True):
    """pairs: iterable of (reference, hypothesis).  Total edit distance / total reference units (micro average).
    Pairs whose reference is empty after normalization are skipped, as in the reported numbers."""
    err = n = 0
    for ref, hyp in pairs:
        r = units(ref)
        if not r: continue
        h = units(hyp); h = collapse(h) if guard else h
        err += edit_distance(r, h); n += len(r)
    return err / max(1, n)


def select_clips(clip_names, limit=1000, seed=11):
    """The 1,000-clip subsets of public test sets in README.md: sort the clip file names (Common Voice: the `path` column of
    test.tsv, e.g. 'common_voice_zh-TW_12345678.mp3') by sha256(f'{seed}{name}') and keep the first `limit`.  Clips shorter
    than 0.3 s or longer than 32.5 s, or with an empty sentence, are then dropped."""
    import hashlib
    ids = sorted(clip_names, key=lambda i: hashlib.sha256(f'{seed}{i}'.encode()).hexdigest())
    return set(ids[:limit] if limit else ids)
