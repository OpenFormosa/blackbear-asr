from dataclasses import asdict
import json

def validate_segments(segments,available_until_ms):
    speaker_ends={}
    for s in segments:
        a,b=s.get('start_ms'),s.get('end_ms')
        if a is not None and a<0:raise ValueError('negative timestamp')
        if a is not None and b is not None and b<a:raise ValueError('end before start')
        if b is not None and b>available_until_ms:raise ValueError('future timestamp')
        if s.get('status')=='ongoing' and b is not None:raise ValueError('ongoing event end must be null')
        sp=s.get('speaker')
        if sp is not None and a is not None and s.get('kind','speech')=='speech':
            if sp in speaker_ends and a<speaker_ends[sp]:raise ValueError('speaker-local time reversal')
            speaker_ends[sp]=a
    return segments

class Serializer:
    @staticmethod
    def serialize(result,format='plain'):
        if format in ('plain','text'):return result.text
        if format=='json':return json.dumps(asdict(result),ensure_ascii=False)
        if format not in ('srt','vtt'):raise ValueError('unsupported output format')
        if result.text and not result.segments:raise ValueError('subtitle output requires timed segments; text alone has no timestamp evidence')
        def stamp(ms):
            ms=int(round(ms));seconds,ms=divmod(ms,1000);minutes,seconds=divmod(seconds,60);hours,minutes=divmod(minutes,60)
            return f'{hours:02d}:{minutes:02d}:{seconds:02d}'+(',' if format=='srt' else '.')+f'{ms:03d}'
        out=['WEBVTT\n'] if format=='vtt' else []
        for i,s in enumerate(result.segments,1):
            if s.get('start_ms') is None or s.get('end_ms') is None:raise ValueError('subtitle serialization requires real estimated/labelled times; null is not fabricated')
            if s['end_ms']<s['start_ms']:raise ValueError('invalid subtitle interval')
            out.append(f'{i}\n{stamp(s["start_ms"])} --> {stamp(s["end_ms"])}\n{s["text"]}\n')
        return '\n'.join(out)
