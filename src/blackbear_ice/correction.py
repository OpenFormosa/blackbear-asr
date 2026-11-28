from .types import CorrectionResult

def correct(audio,draft,instruction,controls,evidence_verifier=None):
    """Conservative correction boundary. Uncalibrated evidence never forces edits."""
    if audio is None:raise ValueError('correction requires source audio')
    if not isinstance(draft,str):raise ValueError('draft must be text, not an executable control')
    if controls.get('grammar_rewrite',False):return CorrectionResult(draft,[],['WARNING: grammar rewrite has not been trained'])
    if evidence_verifier is None:return CorrectionResult(draft,[],['WARNING: acoustic correction untrained; preserving draft without claiming verification'])
    proposed=evidence_verifier(audio,draft)
    edits=[];text=draft
    for e in sorted(proposed,key=lambda x:x.get('text_start',0),reverse=True):
        if e.get('decision_source')!='calibrated_neutral_reread' or e.get('source_span') is None:continue
        a,b=e['text_start'],e['text_end']
        if text[a:b]!=e['before']:raise ValueError('correction span mismatch')
        text=text[:a]+e['after']+text[b:];edits.append(e)
    return CorrectionResult(text,list(reversed(edits)),[])
