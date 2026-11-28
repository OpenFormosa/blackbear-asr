import re,unicodedata

def distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]

def normalize(text):return ' '.join(re.sub(r'[^\w\s]',' ',unicodedata.normalize('NFKC',text).casefold()).split())

def scores(pairs):
    results={}
    for style,fn in [('raw',lambda s:s),('normalized',normalize)]:
        cd=cn=wd=wn=0
        for ref,hyp in pairs:
            ref,hyp=fn(ref),fn(hyp);cd+=distance(ref,hyp);cn+=len(ref);wd+=distance(ref.split(),hyp.split());wn+=len(ref.split())
        results[style]={'cer':cd/max(1,cn),'wer':wd/max(1,wn),'character_errors':cd,'characters':cn,'word_errors':wd,'words':wn,'utterances':len(pairs)}
    return results

def cluster_bootstrap(rows,metric,seed=7,repeats=1000):
    import numpy as np
    groups={}
    for r in rows:groups.setdefault(r['group_id'],[]).append(r)
    if len(groups)<2:return {'interval':None,'reason':'fewer than two independent recording groups'}
    rng=np.random.default_rng(seed);keys=list(groups);samples=[]
    for _ in range(repeats):
        picked=rng.choice(keys,len(keys),replace=True);pairs=[(r['reference'],r['hypothesis']) for k in picked for r in groups[k]]
        samples.append(scores(pairs)['normalized'][metric])
    return {'interval':np.quantile(samples,[.025,.975]).tolist(),'unit':'original recording/chapter','repeats':repeats,'seed':seed}
