"""Traditional Chinese in Taiwan standard forms for every training / evaluation text.

Two layers, both conservative, because a blanket simplified->traditional conversion damages text that is already
traditional (周杰倫 -> 周傑倫, 范 -> 範, 岳 -> 嶽):

1. simplified -> traditional
   simplified character = a Han character outside Big5 that OpenCC s2tw changes, or one of SIMPLIFIED_IN_BIG5 (characters that
   Big5 happens to contain but that 16 M characters of training transcripts use < 2 % as often as their traditional form:
   离 / 離, 么 / 麼 ...; characters with a real traditional use such as 后 于 几 云 准 台 里 are NOT in the list)
     no such character        -> unchanged
     >= 2 and >= 5 % of the Han characters (lyrics, recogniser output, half-converted text)
                              -> whole text through OpenCC s2tw, phrase aware (后来 -> 後來, 这里 -> 這裡, 头发 -> 頭髮)
     otherwise                -> only those characters are replaced, at their positions, by the s2tw result of the whole text
   s2tw is character level and length preserving: no vocabulary substitution (lyrics keep their words).
2. variant forms -> Taiwan standard (OpenCC t2tw, a character table): 喫 -> 吃, 纔 -> 才, 爲 -> 為, 裏 -> 裡, 羣 -> 群, 牀 -> 床 ...
   10.8 % of the training transcripts carry such forms (left by the upstream annotation pipeline).
`keep` characters are never changed.
"""
import functools

SIMPLIFIED_IN_BIG5 = frozenset('万与价优体儿党厂听咨圣坏夸宁并怀怜惊愿扰挂晒机杠极构柜气洁确离筑网羡胜苹荐虫触赶适郁')
_ME_BEFORE = frozenset('什怎這这那多甚么')   # 么 is simplified in 什么 / 怎么 / 这么 ..., traditional in 老么 / 么兒
KEEP = frozenset('祢')            # used in traditional-script texts (address to God); OpenCC would rewrite it
KEEP_TAIWANESE = frozenset('祢个')  # 个 (ê) is the Ministry of Education character of written Taiwanese, not a simplified 個
_cc = {}


def _convert(config, text):
    if config not in _cc:
        from opencc import OpenCC
        _cc[config] = OpenCC(config)
    return _cc[config].convert(text)


@functools.lru_cache(maxsize=65536)
def is_simplified(c):
    if not ('一' <= c <= '鿿'): return False
    if c in SIMPLIFIED_IN_BIG5: return True
    try: c.encode('big5'); return False
    except UnicodeEncodeError: return _convert('s2tw', c) != c


@functools.lru_cache(maxsize=1)
def _variants():
    table = {}
    for cp in list(range(0x3400, 0x4dc0)) + list(range(0x4e00, 0xa000)):
        c = chr(cp); t = _convert('t2tw', c)
        if t != c and len(t) == 1: table[cp] = t
    return table


def _flagged(text, keep):
    return [i for i, c in enumerate(text) if c not in keep and (is_simplified(c) or (c == '么' and i and text[i - 1] in _ME_BEFORE))]


def simplified_characters(text, keep=KEEP): return [text[i] for i in _flagged(text or '', keep)]


def nonstandard_characters(text, keep=KEEP):
    """simplified characters and non-Taiwan variant forms still present"""
    v = _variants(); text = text or ''; f = set(_flagged(text, keep)); return [c for i, c in enumerate(text) if c not in keep and (i in f or ord(c) in v)]


def to_traditional(text, keep=KEEP):
    if not text: return text
    v = _variants(); fix = (lambda t: t.translate(v)) if not keep else (lambda t: ''.join(c if c in keep else v.get(ord(c), c) for c in t))
    text = fix(text)   # variants first: 麪, 擡 ... are outside Big5 too and must not make a traditional text look simplified
    flagged = _flagged(text, keep)
    if flagged:
        conv = _convert('s2tw', text); han = sum('一' <= c <= '鿿' for c in text)
        if len(conv) != len(text): text = conv
        elif len(flagged) >= 2 and len(flagged) >= .05 * han: text = ''.join(o if o in keep else c for o, c in zip(text, conv))
        else:
            out = list(text)
            for i in flagged: out[i] = conv[i]
            text = ''.join(out)
        # the phrase table sometimes leaves a character that has no traditional use at all (這出戏): convert it on its own
        if any(c not in keep and c not in SIMPLIFIED_IN_BIG5 and is_simplified(c) for c in text):
            text = ''.join(_convert('s2tw', c) if c not in keep and c not in SIMPLIFIED_IN_BIG5 and is_simplified(c) else c for c in text)
    return fix(text)
