"""Hotword counts behind a hotword report: how often listed words were written, and how often they were written without
being said.  Text only: no model, no audio, so the same report works for any ASR system and can be checked by hand.

Matching (both texts and every listed word go through `normalize()`):
  1. Unicode NFKC (full-width -> half-width).
  2. OpenCC s2tw: Simplified -> Traditional (Taiwan), so '胃镜' counts as '胃鏡'.
  3. '臺' is written '台' (both are standard in Taiwan; s2tw keeps them apart).
  4. Lower case, and runs of white space become one space.
A listed word is counted every time it occurs, without overlap.  A Latin letter or digit at either end of the word must not
touch another Latin letter or digit in the text: 'ROE' is not counted inside 'PROBE', '15' is not counted inside '150'.
Han characters have no word boundary, so '胃鏡' is counted inside '胃鏡檢查' (`check_hotwords` warns about such pairs).

Counting is per segment and per listed word:
  said     = occurrences in the reference (or, without a reference, the most occurrences in any comparison output)
  written  = occurrences in the hypothesis
  matched  = min(written, said)          recall   = sum(matched) / sum(said)
  inserted = max(0, written - said)      inserted words per segment, and the segments that have any
Counting occurrences rather than presence catches the case from issue #11: a word that was said once but written twice.

Without a human reference, `comparisons` (outputs of other systems, or of the same system without hotwords) stand in for
it.  A flag then means "no comparison wrote this word here", not "it was not said": a hotword that fixed a word every
comparison got wrong is flagged too.  Read every flagged segment before counting it as an insertion.

    from blackbear_ice.evaluation.hotwords import scan
    scan([{'id': 'a', 'reference': '安排胃鏡檢查', 'hypothesis': '安排胃鏡和大腸鏡檢查'}], ['胃鏡', '大腸鏡'])
"""
from __future__ import annotations

import re
import unicodedata

HOTWORD_LIST_MAX = 7   # same as blackbear_ice.api.HOTWORD_LIST_MAX (copied so that scoring needs no torch)
_SPACE = re.compile(r'\s+')
_VARIANTS = str.maketrans('臺', '台')
_NUMBER_HINT = re.compile(r'\d|[〇零一二三四五六七八九十百千萬][度歲年月日號點秒]')
_tools = {}


def _cc():
    if 'cc' not in _tools:
        from opencc import OpenCC
        _tools['cc'] = OpenCC('s2tw')
    return _tools['cc']


def normalize(text: str) -> str:
    """NFKC, Simplified -> Traditional (Taiwan), '臺' as '台', lower case, one space between words."""
    t = unicodedata.normalize('NFKC', text or '')
    return _SPACE.sub(' ', _cc().convert(t).translate(_VARIANTS).casefold()).strip()


def _is_word_char(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def count(text: str, word: str) -> int:
    """Occurrences of `word` in `text` after `normalize()`, without overlap, respecting Latin / digit word boundaries."""
    t, w = normalize(text), normalize(word)
    if not w: return 0
    n = i = 0
    while (i := t.find(w, i)) >= 0:
        end = i + len(w)
        clash = (_is_word_char(w[0]) and i > 0 and _is_word_char(t[i - 1])) or \
                (_is_word_char(w[-1]) and end < len(t) and _is_word_char(t[end]))
        if clash: i += 1; continue
        n += 1; i = end
    return n


def check_hotwords(words: list[str]) -> list[str]:
    """Problems in one hotword list, as readable messages (an empty list means none were found)."""
    problems = []
    if not isinstance(words, list) or not all(isinstance(w, str) for w in words):
        return ['a hotword list must be a JSON list of strings']
    seen = {}
    for w in words:
        k = normalize(w)
        if not k: problems.append('empty hotword'); continue
        if k in seen: problems.append(f'{w!r} repeats {seen[k]!r}')
        else: seen[k] = w
        if _NUMBER_HINT.search(unicodedata.normalize('NFKC', w)):
            problems.append(f'{w!r} holds a number: the model tends to write the listed number instead of the spoken one')
    keys = list(seen)
    for a in keys:
        for b in keys:
            if a != b and a in b and count(b, a):
                problems.append(f'{seen[a]!r} is part of {seen[b]!r}: every {seen[b]!r} also counts as {seen[a]!r}')
    if len(seen) > HOTWORD_LIST_MAX:
        problems.append(f'{len(seen)} hotwords: training used lists of at most {HOTWORD_LIST_MAX}; longer lists insert more')
    return problems


def hotwords_for(rows: list[dict], hotwords=None) -> dict[str, list[str]]:
    """The list each segment was given: a row's own 'hotwords', else `hotwords` (one list shared by every segment, or a dict
    {segment id: list}, the same shape `BlackBearASR.segments(hotwords=...)` takes)."""
    out = {}
    for r in rows:
        sid = str(r['id'])
        if r.get('hotwords') is not None: words = r['hotwords']
        elif isinstance(hotwords, dict): words = hotwords.get(sid, hotwords.get(r['id'], []))
        else: words = hotwords or []
        out[sid] = list(words)
    return out


def scan(rows: list[dict], hotwords=None) -> dict:
    """rows: {'id', 'hypothesis', and 'reference' or 'comparisons' ({name: text})}.  Returns totals, per-word counts and the
    segments with an insertion.  Segment text is never copied into the result, so it can be shared as it is."""
    lists = hotwords_for(rows, hotwords)
    basis = {('reference' if r.get('reference') is not None else 'comparison' if r.get('comparisons') else None) for r in rows}
    if None in basis:
        bad = [str(r['id']) for r in rows if r.get('reference') is None and not r.get('comparisons')][:5]
        raise ValueError(f'rows without reference or comparisons: {", ".join(bad)}')
    if len(basis) > 1:
        raise ValueError('mix of rows with a reference and rows with comparisons only: score them separately')
    ids = [str(r['id']) for r in rows]
    if len(set(ids)) != len(ids): raise ValueError('segment ids repeat')

    words, flagged = {}, []
    tot = dict(said=0, written=0, matched=0, inserted=0)
    for r in rows:
        sid = str(r['id']); hyp = r.get('hypothesis') or ''
        refs = [r['reference']] if r.get('reference') is not None else list(r['comparisons'].values())
        hit = {}
        for w in dict.fromkeys(lists[sid]):
            if not normalize(w): continue
            said = max(count(t, w) for t in refs); written = count(hyp, w)
            c = words.setdefault(w, dict(segments=0, said=0, written=0, matched=0, inserted=0))
            c['segments'] += 1; c['said'] += said; c['written'] += written
            c['matched'] += min(said, written); c['inserted'] += max(0, written - said)
            tot['said'] += said; tot['written'] += written; tot['matched'] += min(said, written)
            if written > said: hit[w] = written - said; tot['inserted'] += written - said
        if hit: flagged.append({'id': sid, 'inserted': hit})

    return {'basis': basis.pop() if basis else 'reference', 'segments': len(rows),
            'segments_with_insertion': len(flagged),
            'segment_insertion_rate': len(flagged) / len(rows) if rows else None,
            'recall': tot['matched'] / tot['said'] if tot['said'] else None,
            **tot, 'words': words, 'flagged': flagged}
