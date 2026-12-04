from pathlib import Path
import json, re, hashlib, unicodedata, time, math, sqlite3, gc, os, subprocess, shutil, uuid, html
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
import numpy as np
ROOT=Path.home()/'DataScience/Dual-ASR'
INBOX=ROOT/'data/phase13/inbox'
OUT=ROOT/'results/phase13'
THRESHOLD=.80
MODELS=('whisper','wav2vec')
MAX_SECONDS=120
CPU_THREADS=4
WHISPER_ID='small.en'
CTC_ID='facebook/wav2vec2-large-960h-lv60-self'
def require(ok,msg):
    if not ok: raise ValueError(msg)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


ONES = dict(zip('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(), range(20)))
TENS = dict(zip('twenty thirty forty fifty sixty seventy eighty ninety'.split(), range(20,100,10)))
small = '(?:' + '|'.join(ONES) + ')'
digit = '(?:' + '|'.join(list(ONES)[:10]) + ')'
tens = '(?:' + '|'.join(TENS) + ')'
under100 = rf'(?:{tens}(?: {digit})?|{small})'
integer = rf'(?:{digit} hundred(?: (?:and )?{under100})?|{under100})'
number = re.compile(rf'\b{integer}(?: point {digit}(?: {digit})*)?\b')
units = {'milligram':'mg','milligrams':'mg','microgram':'mcg','micrograms':'mcg','µg':'mcg','μg':'mcg','gram':'g','grams':'g','milliliter':'ml','milliliters':'ml','millilitre':'ml','millilitres':'ml','kilogram':'kg','kilograms':'kg'}
unit_pattern = re.compile(r'\b(?:'+'|'.join(units)+r')\b')
def integer_value(words):
    total=0
    for w in words.split():
        if w=='and': continue
        if w=='hundred': total*=100
        else: total += ONES[w] if w in ONES else TENS[w]
    return total

def convert_number(m):
    # Avoid partial conversion of unsupported larger number expressions.
    left=m.string[:m.start()].rstrip().split()
    right=m.string[m.end():].lstrip().split()
    if (left and left[-1] in {'thousand','million','billion','point','hundred'}) or (right and right[0] in {'thousand','million','billion','hundred','point'}): return m.group()
    parts=m.group().split(' point ')
    result=str(integer_value(parts[0]))
    if len(parts)==2: result+='.'+''.join(str(ONES[w]) for w in parts[1].split())
    return result

def baseline(text):
    return ' '.join(unicodedata.normalize('NFC',text).lower().split())

def normalize(text):
    text=baseline(text).replace('’',"'")
    contractions = {"don't":"do not", "doesn't":"does not", "didn't":"did not", "isn't":"is not", "wasn't":"was not", "aren't":"are not", "weren't":"were not", "can't":"can not", "cannot":"can not"}
    text=re.sub(r"\b(?:"+"|".join(contractions)+r")\b",lambda m:contractions[m.group()],text)
    text=re.sub(rf'\b({tens})-({digit})\b',r'\1 \2',text)
    text=number.sub(convert_number,text)
    text=unit_pattern.sub(lambda m:units[m.group()],text)
    text=re.sub(r'(?<=\d)(?=(?:mg|mcg|ml|kg|g)\b)', ' ', text)
    text=re.sub(r'\b(once|twice|three times|3 times|2 times|1 time) (?:a day|daily|per day)\b',lambda m: {'once':'once','1 time':'once','twice':'twice','2 times':'twice','three times':'3 times','3 times':'3 times'}[m.group(1)]+' daily',text)
    text=re.sub(r'[!?;]$', '', text)
    text=re.sub(r'(?<=[a-z0-9])\.$','',text)
    return ' '.join(text.split())
LABELS = ['DRUG','DOSAGE','FREQUENCY','DURATION','SYMPTOM','NEGATION','CONDITION','ALLERGY','MEASUREMENT','ANATOMY']
VOCAB = {
 'DRUG': ['amoxicillin','ampicillin','metformin','cetirizine','atorvastatin','penicillin','levothyroxine','salbutamol','insulin','ibuprofen'],
 'SYMPTOM': ['cough','fever','chest pain','shortness of breath','dizziness','nausea','vomiting','headache','abdominal pain','fatigue','rash','pain'],
 'NEGATION': ['do not','does not','did not','is not','was not','can not','denies','denied','without','no','not','never'],
 'CONDITION': ['asthma','diabetes','hypertension','seizures'],
 'ALLERGY': ['penicillin allergy','drug allergies','drug allergy','allergies','allergy'],
 'ANATOMY': ['left knee','right knee','knee']
}
def lex_pattern(words):
    return r'(?<!\w)(?:'+'|'.join(re.escape(w) for w in sorted(words,key=len,reverse=True))+r')(?!\w)'
Q = r'(?<![\w.\-+])[-+]?\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?'
PATTERNS = {k:lex_pattern(v) for k,v in VOCAB.items()}
PATTERNS.update({
 'DOSAGE': Q+r'\s*(?:mcg|mg|kg|g|ml|µg|μg|units?|puffs?|tablets?|capsules?)\b',
 'FREQUENCY': r'\b(?:once daily|twice daily|\d+ times daily|every \d+ hours?)\b',
 'DURATION': Q+r'\s*(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b|\bsince yesterday\b',
 'MEASUREMENT': Q+r'\s*(?:degrees celsius|percent|%)(?!\w)|'+Q+r'\s*(?:over|/)\s*\d+\b'
})
def canonical(label,text):
    text=normalize(text)
    if label=='DOSAGE':
        text=re.sub(r'(?<=\d)\s*(?:µg|μg)\b',' mcg',text)
        text=re.sub(r'(?<=\d)\s*(?=mg\b|mcg\b|ml\b|g\b|kg\b|units?\b|puffs?\b|tablets?\b|capsules?\b)',' ',text)
    return text

def extract(text):
    candidates=[]
    for label, pattern in PATTERNS.items():
        for m in re.finditer(pattern,text):
            candidates.append(dict(label=label,text=m.group(),start=m.start(),end=m.end(),value=canonical(label,m.group())))
    # Suppress a duration contained inside an explicit frequency (every 8 hours).
    # Other cross-label overlaps are retained, e.g. penicillin allergy and penicillin.
    return sorted([e for e in candidates if not (e['label']=='DURATION' and any(f['label']=='FREQUENCY' and f['start']<=e['start'] and e['end']<=f['end'] for f in candidates))],key=lambda e:(e['start'],e['end'],e['label']))

def bag(entities):
    return Counter((e['label'],e['value']) for e in entities)
def gold_bag(row):
    return Counter((e['label'],canonical(e['label'],e['text'])) for e in row['entities'])
def score(gold,pred):
    tp=sum((gold & pred).values()); fp=sum((pred-gold).values()); fn=sum((gold-pred).values())
    return tp,fp,fn

def metrics(tp,fp,fn):
    p=tp/(tp+fp) if tp+fp else None
    r=tp/(tp+fn) if tp+fn else None
    f=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
    return dict(TP=tp,FP=fp,FN=fn,precision=p,recall=r,F1=f,support=tp+fn)

def compare(a,b):
    a,b=bag(a),bag(b)
    def items(c): return [dict(label=k[0],value=k[1],count=v) for k,v in sorted(c.items())]
    return dict(shared=items(a&b),only_whisper=items(a-b),only_wav2vec=items(b-a))


UNIT_NAMES={**units,'mg':'mg','mcg':'mcg','ml':'ml','kg':'kg','g':'g'}
unit_alt='|'.join(map(re.escape,sorted(UNIT_NAMES,key=len,reverse=True)))
def normalize_v2(text):
    text=baseline(text)
    text=re.sub(r'(?<=\d)\s*(?P<u>'+unit_alt+r')(?!\w)',lambda m:' '+UNIT_NAMES[m['u']],text)
    text=re.sub(r'\b(one|two|three|four|five|six|seven|eight|nine) and a half(?=\s+(?:'+unit_alt+r')\b)',lambda m:str(ONES[m[1]])+'.5',text)
    text=re.sub(r'\bhalf a (?=(?:'+unit_alt+r')\b)','0.5 ',text)
    return normalize(text)
# Optional diagnostic segmentation; never applied to original transcript or policy.
def segmentation_demo(text):
    return re.sub(r'\bafever\b','a fever',text)


def key(s): return ' '.join(unicodedata.normalize('NFC',s).lower().split())
def compact(s): return re.sub('[^a-z0-9]','',key(s))
def phonetic(s):
    s=compact(s).replace('ph','f').replace('ck','k').replace('x','ks').replace('c','k').replace('q','k')
    s=re.sub('[aeiouy]','',s)
    return re.sub(r'(.)\1+',r'\1',s)
def ratio(a,b): return SequenceMatcher(None,a,b,autojunk=False).ratio() if a and b else 0.0
def prepare(records): return [(i,s,t,k,compact(s),phonetic(s)) for i,s,t,k in records]
INDEX=[]
def rank(query, index=None, k=5):
    if index is None: index=INDEX
    q=compact(query); p=phonetic(query)
    if len(q)<3: return []
    scores=[]
    for i,s,t,n,c,h in index:
        char=ratio(q,c); ph=ratio(p,h); exact=key(query)==n
        score=1.0 if exact else .7*char+.3*ph
        if score>=.35: scores.append(dict(rxcui=i or None,name=s,tty=t,score=score,character=char,phonetic=ph,exact=exact))
    scores.sort(key=lambda x:(-x['score'],x['name'],x['rxcui'] or ''))
    seen=set(); result=[]
    for x in scores:
        identity=x['rxcui'] or key(x['name'])
        if identity not in seen: result.append(x); seen.add(identity)
        if len(result)>=k: break
    return result
# Narrow context rule: medication cue followed by a short name span before a quantity or boundary.
CUE=re.compile(r'\b(?:medications? (?:is|are)|medicine (?:is|are)|drug (?:is|are)|prescribed|taking|takes|take|medication list includes)\s+([a-z][a-z -]{0,79}?)(?=\s*[,.;!?]|\s+\d|\s+(?:once|twice|daily|for|and)\b|$)',re.I)
def detect(text, entities, index=None):
    index=INDEX if index is None else index
    spans=[]
    for e in entities:
        if e['label']=='DRUG': spans.append((e['start'],e['end'],'phase5_known'))
    for m in CUE.finditer(text):
        a,b=m.span(1)
        while b>a and text[b-1].isspace(): b-=1
        if not any(a<y and b>x for x,y,_ in spans): spans.append((a,b,'context_candidate'))
    result=[]
    for a,b,origin in sorted(set(spans)):
        term=text[a:b]; candidates=rank(term,index)
        result.append(dict(query=term,start=a,end=b,origin=origin,status='exact_lexical_match_review' if any(x['exact'] for x in candidates) else 'unknown_medication_review',candidates=candidates,review_required=True,automatic_correction=False))
    return result

def grams(s): return set(s[i:i+2] for i in range(len(s)-1))
def build_postings(records):
    postings=defaultdict(set); phon=defaultdict(set)
    for j,(_,_,_,_,c,h) in enumerate(records):
        for g in grams(c): postings[g].add(j)
        if h: phon[h].add(j)
    return postings,phon
def shortlist(query,records,postings,phon,limit=500):
    hits=Counter()
    for g in grams(compact(query)): hits.update(postings.get(g,()))
    chosen=set(j for j,_ in sorted(hits.items(),key=lambda x:(-x[1],x[0]))[:limit]) | phon.get(phonetic(query),set())
    return [records[j] for j in sorted(chosen)]
def char_rank(query,records,k=5):
    out=[]; seen=set()
    for i,s,t,n,c,h in sorted(records,key=lambda r:(-ratio(compact(query),r[4]),r[1],r[0])):
        score=ratio(compact(query),c); ident=i or n
        if score<.35 or ident in seen: continue
        seen.add(ident); out.append(dict(name=s,rxcui=i or None,score=score))
        if len(out)==k: break
    return out if len(compact(query))>=3 else []


def whisper_features(result):
    seg=[s for s in result['segments'] if s['text'].strip() and s['end']>s['start']]
    if not result['text'].strip() or not seg:
        return dict(confidence=None,no_speech=None,segments=len(seg))
    x=np.array([s['avg_logprob'] for s in seg],float)
    w=np.array([s['end']-s['start'] for s in seg],float)
    ns=np.array([s['no_speech_prob'] for s in seg],float)
    require(np.isfinite(x).all() and np.isfinite(ns).all(),'Invalid Whisper diagnostics')
    return dict(confidence=float(np.exp(min(0,np.average(x,weights=w)))),no_speech=float(ns.max()),segments=len(seg))
def ctc_features(prob,blank):
    p=np.asarray(prob,dtype=float)
    require(p.ndim==2 and p.shape[0]>0 and p.shape[1]>1 and 0<=blank<p.shape[1],'Invalid CTC shape')
    require(np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5),'Invalid posteriors')
    ids=p.argmax(1); peaks=p.max(1); runs=[]; i=0
    while i<len(ids):
        j=i+1
        while j<len(ids) and ids[j]==ids[i]: j+=1
        if ids[i]!=blank: runs.append(float(peaks[i:j].max()))
        i=j
    entropy=float((-p*np.log(np.maximum(p,1e-30))).sum(1).mean()/np.log(p.shape[1]))
    return dict(confidence=float(np.mean(runs)) if runs else None,blank_fraction=float(np.mean(ids==blank)),entropy=entropy,nonblank_runs=len(runs))
def joint_proxy(a,b):
    if a is None or b is None: return None
    return min(a,b)
def decision(score, risk, agreement, threshold, valid=True):
    reasons=[]
    if not valid: reasons.append('transcript_changed_or_missing')
    if score is None: reasons.append('missing_confidence')
    elif score<threshold: reasons.append('below_proxy_threshold')
    if risk>=60: reasons.append('priority_risk')
    if not agreement: reasons.append('transcript_disagreement')
    return dict(abstain=bool(reasons),reasons=reasons,review_required=True,automatic_correction=False,clinical_acceptance=False)
def reliability(p,y,bins=5):
    p=np.asarray(p,float); y=np.asarray(y,int)
    require(p.ndim==y.ndim==1 and len(p)==len(y) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all() and np.isin(y,[0,1]).all(),'Invalid metric input')
    records=[]
    for i in range(bins):
        mask=(p>=i/bins)&((p<(i+1)/bins) if i<bins-1 else (p<=1))
        records.append(dict(bin=i,lower=i/bins,upper=(i+1)/bins,count=int(mask.sum()),mean_proxy=float(p[mask].mean()) if mask.any() else None,observed_correct=float(y[mask].mean()) if mask.any() else None))
    ece=sum(r['count']*abs(r['mean_proxy']-r['observed_correct']) for r in records if r['count'])/len(p) if len(p) else None
    return dict(n=len(p),brier=float(np.mean((p-y)**2)) if len(p) else None,ece=ece),records
def selective(rows,threshold):
    kept=[r for r in rows if not decision(r['joint_proxy'],r['risk_score'],r['agreement'],threshold,r['valid'])['abstain']]
    errors=sum(not r['joint_correct'] for r in kept)
    return dict(threshold=threshold,n=len(rows),retained=len(kept),abstained=len(rows)-len(kept),coverage=len(kept)/len(rows) if rows else None,retained_errors=errors,selective_error=errors/len(kept) if kept else None)
def calibration_gate(rows):
    # Conservative project-specific minimum, not a statistical guarantee.
    good=[r for r in rows if r['valid'] and r['joint_proxy'] is not None]
    pos=sum(r['joint_correct'] for r in good); neg=len(good)-pos
    speakers=len({r['speaker_id'] for r in good})
    eligible=len(good)>=100 and min(pos,neg)>=20 and speakers>=5
    return dict(n=len(good),correct=pos,incorrect=neg,speakers=speakers,eligible_for_future_study=eligible,fit_performed=False,status='future_grouped_calibration_design_required' if eligible else 'insufficient_data_no_fit')
def alternatives(w,v,entropy):
    if w is None or v is None or not all(math.isfinite(x) and 0<=x<=1 for x in (w,v)): return {'minimum':None,'geometric':None,'entropy_min':None}
    return {'minimum':min(w,v),'geometric':math.sqrt(w*v),'entropy_min':min(w,v)*(1-entropy) if entropy is not None and math.isfinite(entropy) and 0<=entropy<=1 else None}
def retained(proxy,threshold,blockers): return not blockers and proxy is not None and math.isfinite(proxy) and 0<=proxy<=1 and proxy>=threshold


WEIGHTS = {'DRUG':95,'DOSAGE':95,'NEGATION':95,'ALLERGY':95,'FREQUENCY':85,'DURATION':75,'CONDITION':75,'MEASUREMENT':80,'ANATOMY':75,'SYMPTOM':65}
THRESHOLDS = {'CRITICAL':90,'HIGH':60,'MODERATE':30,'LOW':0}
def severity(score): return next(k for k,v in THRESHOLDS.items() if score>=v)
def bag(entities): return Counter((e['label'],e['value']) for e in entities)
def items(b): return [dict(label=k[0],value=k[1],count=v) for k,v in sorted(b.items())]
def assess(sample_id, texts, entities, flags):
    # No gold/reference argument, no reference-dependent rules.
    alerts=[]
    def add(kind, weight, **evidence): alerts.append(dict(kind=kind,weight=weight,**evidence))
    a,b=(bag(entities[m]) for m in MODELS)
    for label,w in WEIGHTS.items():
        x=Counter({k:v for k,v in a.items() if k[0]==label}); y=Counter({k:v for k,v in b.items() if k[0]==label})
        if x!=y:
            add('entity_disagreement',w,label=label,only_whisper=items(x-y),only_wav2vec=items(y-x))
    # Same multiset can conceal swapped drug/dose associations or negation scope.
    def ordered(m): return [(e['label'],e['value']) for e in sorted(entities[m],key=lambda e:(e['start'],e['end'],e['label']))]
    if a==b and ordered('whisper')!=ordered('wav2vec'):
        add('entity_order_changed',85)
    if texts['whisper']!=texts['wav2vec']:
        add('normalized_text_disagreement',35)
        if any(k[0]=='NEGATION' for k in a|b): add('negation_context_uncertain',90)
        if any(k[0] in ('DRUG','DOSAGE','ALLERGY') for k in a|b): add('medication_context_uncertain',75)
    for m in MODELS:
        if not texts[m].strip(): add('empty_transcript',95,model=m)
        for f in flags[m]:
            candidates=f['candidates']
            if f['status']!='exact_lexical_match_review' or not candidates or not candidates[0]['exact']:
                add('unknown_medication',95,model=m,query=f['query'],candidates=candidates)
            elif len(candidates)>1 and candidates[0]['score']-candidates[1]['score']<.10:
                add('close_medication_candidates',70,model=m,query=f['query'],candidates=candidates)
        # A dose or medication cue without a recognized name requires review.
        cue=re.search(r'\b(?:medications?|medicine|prescribed|taking|takes|drug)\b',texts[m],re.I)
        if (cue or any(e['label']=='DOSAGE' for e in entities[m])) and not any(e['label']=='DRUG' for e in entities[m]):
            add('medication_name_unresolved',90,model=m)
    if texts['whisper']==texts['wav2vec']:
        add('agreement_not_verification',0)
    score=max((e['weight'] for e in alerts),default=0)
    return dict(sample_id=sample_id,score=score,severity=severity(score),priority_alert=score>=60,alerts=alerts,review_required=True,automatic_correction=False,transcripts=dict(texts))


def ordered(entities):
    return [(e['label'],e['value']) for e in sorted(entities,key=lambda e:(e['start'],e['end'],e['label']))]
def align(a,b):
    a,b=ordered(a),ordered(b)
    return [dict(operation=op,whisper=a[i:j],wav2vec=b[k:l]) for op,i,j,k,l in SequenceMatcher(None,a,b,autojunk=False).get_opcodes()]
def bag(entities): return Counter((e['label'],e['value']) for e in entities)
def valid_prob(x): return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) and 0<=x<=1
def decide(sid,raw,text,entities,med,risk,conf,threshold=THRESHOLD):
    start=time.perf_counter()
    reasons=[]
    alignment=align(entities['whisper'],entities['wav2vec'])
    scores={m:conf.get(m,{}).get('confidence') for m in MODELS}
    joint=min(scores.values()) if all(valid_prob(x) for x in scores.values()) else None
    if conf.get('valid') is not True or conf.get('new_transcripts')!=raw: reasons.append('changed_or_invalid_inference')
    if joint is None or joint<threshold: reasons.append('insufficient_confidence')
    if joint is not None and (not valid_prob(conf.get('joint_proxy')) or abs(joint-conf['joint_proxy'])>1e-8): reasons.append('confidence_inconsistent')
    if not all(raw[m].strip() and text[m].strip() for m in MODELS): reasons.append('empty_transcript')
    if text['whisper']!=text['wav2vec']: reasons.append('text_disagreement')
    if any(x['operation']!='equal' for x in alignment): reasons.append('entity_alignment_disagreement')
    if risk['score']>=60: reasons.append('clinical_risk_override')
    # Agreement is not verification: retain this informational warning via
    # shared_failure_possible, but do not treat it as a blocking alert.
    # Unknown or malformed alerts remain blocking (fail closed).
    alerts = risk.get('alerts', [])
    if not isinstance(alerts, list) or any(
        not (isinstance(alert, dict)
             and alert.get('kind') == 'agreement_not_verification'
             and type(alert.get('weight')) in (int, float)
             and alert['weight'] == 0)
        for alert in alerts
    ):
        reasons.append('upstream_alert')
    if conf.get('abstain') is not False: reasons.append('upstream_abstention')
    candidates=[]
    for m in MODELS:
        for f in med[m]:
            candidates.append(dict(model=m,query=f['query'],candidates=f.get('candidates',[]),status=f.get('status'),review_required=True))
            # Conservative: any terminology flag triggers abstention, including exact hits.
            reasons.append('medication_review_flag')
    # Never synthesize or replace a clinical term. Tie-break on fixed source order.
    selected=max(MODELS,key=lambda m:scores[m]) if not reasons else None
    return dict(sample_id=sid,raw_transcripts=raw,normalized_transcripts=text,entity_alignment=alignment,medication_candidates=candidates,risk_score=risk['score'],confidence=scores,joint_proxy=joint,decision='ABSTAIN' if reasons else 'DRAFT_FOR_REVIEW',selected_model=selected,draft=raw[selected] if selected else None,reasons=sorted(set(reasons)),shared_failure_possible=True,review_required=True,clinical_acceptance=False,automatic_correction=False,processing_ms=(time.perf_counter()-start)*1000)


def detect_indexed(text,entities):
    # Same span detection as Phase 10; rank a shortlist per query.
    spans=detect(text,entities,[])  # empty vocabulary only to locate spans
    for f in spans:
        candidates=rank(f['query'],shortlist(f['query'],INDEX,POSTINGS,PHON))
        f['candidates']=candidates; f['status']='exact_lexical_match_review' if any(x['exact'] for x in candidates) else 'unknown_medication_review'
    return spans
def runtime(sid,a,b,normalizer,lookup,threshold=THRESHOLD):
    raw={m:r['text'] for m,r in zip(MODELS,(a,b))}
    text={m:normalizer(raw[m]) for m in MODELS}; ents={m:extract(text[m]) for m in MODELS}
    flags={m:lookup(text[m],ents[m]) for m in MODELS}; risk=assess(sid,text,ents,flags)
    features={m:r.get('confidence') or {} for m,r in zip(MODELS,(a,b))}
    values=[features[m].get('confidence') for m in MODELS]; joint=min(values) if all(valid_prob(x) for x in values) else None
    valid=all(raw[m].strip() for m in MODELS) and joint is not None
    conf={**features,'valid':bool(valid),'new_transcripts':raw,'joint_proxy':joint,'abstain':bool(not valid or joint<threshold or risk['score']>=60 or text['whisper']!=text['wav2vec'])}
    review=decide(sid,raw,text,ents,flags,risk,conf,threshold)
    return review,ents,risk


def safe_input(filename):
    require(isinstance(filename,str) and filename==Path(filename).name and filename not in ('','.','..'),'Use a filename only')
    require(INBOX.resolve()==INBOX.absolute(),'Inbox must not traverse symlinks')
    p=INBOX/filename
    require(p.suffix.lower() in {'.wav','.mp3','.m4a'},'Unsupported audio format')
    require(not p.is_symlink() and p.is_file() and p.resolve().parent==INBOX.resolve(),'Missing or unsafe input')
    require(0<p.stat().st_size<=100*1024**2,'Invalid file size')
    return p

def decode_audio(p):
    require(shutil.which('ffmpeg') is not None,'Install ffmpeg with brew install ffmpeg')
    args=['ffmpeg','-nostdin','-v','error','-protocol_whitelist','file,pipe','-i',str(p),'-map','0:a:0','-t',str(MAX_SECONDS+1),'-ac','1','-ar','16000','-f','f32le','pipe:1']
    run=subprocess.run(args,capture_output=True,timeout=90,check=True)
    audio=np.frombuffer(run.stdout,dtype='<f4').copy()
    require(0<len(audio)<=MAX_SECONDS*16000 and np.isfinite(audio).all(),'Empty, invalid or overlong audio')
    require(float(np.max(np.abs(audio)))>1e-5,'Silent audio')
    return audio

class LocalASR:
    def __init__(self):
        import torch, whisper
        from transformers import AutoProcessor, AutoModelForCTC
        torch.set_num_threads(CPU_THREADS)
        self.torch=torch
        # Whisper checks cached checkpoint integrity before loading. Explicitly check
        # the official hash first so load_model cannot attempt a download.
        url=whisper._MODELS[WHISPER_ID]
        cache=Path(os.getenv('XDG_CACHE_HOME',str(Path.home()/'.cache')))/'whisper'
        checkpoint=cache/url.rsplit('/',1)[-1]
        require(checkpoint.is_file() and digest(checkpoint)==url.split('/')[-2],'Whisper checkpoint missing or invalid; restore official cached model first')
        self.w=whisper.load_model(str(checkpoint),device='cpu').eval()
        self.processor=AutoProcessor.from_pretrained(CTC_ID,local_files_only=True)
        self.v=AutoModelForCTC.from_pretrained(CTC_ID,local_files_only=True).to('cpu').eval()
    def predict(self,audio):
        with self.torch.inference_mode():
            start=time.perf_counter()
            r=self.w.transcribe(audio,language='en',fp16=False,temperature=0)
            a=dict(text=r['text'],confidence=whisper_features(r),seconds=time.perf_counter()-start)
            start=time.perf_counter()
            x=self.processor(audio,sampling_rate=16000,return_tensors='pt'); logits=self.v(**x).logits
            b=dict(text=self.processor.batch_decode(logits.argmax(-1))[0],confidence=ctc_features(logits[0].softmax(-1).cpu().numpy(),self.v.config.pad_token_id),seconds=time.perf_counter()-start)
        return a,b


@lru_cache(maxsize=128)
def cached_rank(query):
    return json.dumps(rank(query,shortlist(query,INDEX,POSTINGS,PHON)),ensure_ascii=False,allow_nan=False)
def cached_detect(text,entities):
    flags=detect(text,entities,[])
    for f in flags:
        candidates=json.loads(cached_rank(key(f['query'])))
        f['candidates']=candidates
        f['status']='exact_lexical_match_review' if any(x['exact'] for x in candidates) else 'unknown_medication_review'
    return flags

def load_vocabulary():
    global INDEX,POSTINGS,PHON,VOCAB_HASH
    db=ROOT/'data/terminology/rxnorm.sqlite'
    require(db.is_file(),'Phase 6 RxNorm database missing')
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as conn:
        records=conn.execute('SELECT rxcui,name,tty,norm FROM terms ORDER BY norm,rxcui,tty').fetchall()
    require(bool(records),'Empty vocabulary')
    INDEX=prepare(records); POSTINGS,PHON=build_postings(INDEX); cached_rank.cache_clear()
    VOCAB_HASH=digest(db)
    print('Vocabulary entries:',len(INDEX))

def analyze(a,b,sid='demo'):
    review,entities,risk=runtime(sid,a,b,normalize_v2,cached_detect)
    return dict(schema_version='0.13.0',review=review,entities=entities,risk=risk,
                confidence_features={m:r.get('confidence') or {} for m,r in zip(MODELS,(a,b))},
                asr_seconds={m:r.get('seconds') for m,r in zip(MODELS,(a,b))},
                limitations=['Uncalibrated confidence proxies','Limited rule-based clinical vocabulary and negation scope','Agreement does not verify accuracy; shared ASR errors possible','Not independently clinically validated','Mandatory human verification; no clinical acceptance'])

def predict_file(filename,approved_demo=False):
    require(approved_demo is True,'Explicit approval for synthetic/consented non-patient demo required')
    p=safe_input(filename); before=digest(p); audio=decode_audio(p)
    require(digest(p)==before,'Input changed during decoding')
    load_vocabulary()
    global ENGINE
    if ENGINE is None: ENGINE=LocalASR()
    a,b=ENGINE.predict(audio)
    report=analyze(a,b,uuid.uuid4().hex)
    report['input']={'sha256':before,'duration_seconds':len(audio)/16000,'sample_rate':16000,'format':p.suffix.lower()}
    report['configuration']={'whisper':WHISPER_ID,'wav2vec':CTC_ID,'precision':'FP32 CPU','threshold':THRESHOLD,'vocabulary_sha256':VOCAB_HASH}
    return report
ENGINE=None


def render_html(report):
    r=report['review']; esc=lambda x:html.escape(str(x),quote=True)
    body=['<h1>Dual-ASR research review</h1>','<p>UNVERIFIED — mandatory human clinical review. Not for clinical use.</p>',f"<h2>{esc(r['decision'])} | Rule risk {esc(r['risk_score'])}/100</h2>",f"<p>Confidence proxy: {esc(r['joint_proxy'])} (not probability of correctness)</p>"]
    for m in MODELS:
        body += [f'<h2>{esc(m)}</h2>',f"<h3>Original transcript</h3><p>{esc(r['raw_transcripts'][m])}</p>",f"<h3>Normalized transcript</h3><p>{esc(r['normalized_transcripts'][m])}</p>"]
    for label,obj in [('Clinical entities (normalized offsets)',report['entities']),('Entity alignment',r['entity_alignment']),('Medication candidates — review only',r['medication_candidates']),('Risk alerts',report['risk']['alerts']),('Confidence diagnostics',report['confidence_features']),('Decision blockers',r['reasons']),('Unverified draft',r['draft']),('Limitations',report['limitations'])]:
        body.append(f'<h2>{esc(label)}</h2><pre>{esc(json.dumps(obj,ensure_ascii=False,indent=2))}</pre>')
    return '<!doctype html><html lang="en"><meta charset="utf-8"><title>Private ASR review</title><style>body{font:16px system-ui;max-width:900px;margin:40px auto;padding:20px}pre,p{white-space:pre-wrap;overflow-wrap:anywhere}h2{border-top:1px solid #ccc;padding-top:12px}</style>'+''.join(body)+'</html>'
def export_report(report):
    require(OUT.resolve()==OUT.absolute(),'Unsafe output directory')
    OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
    folder=OUT/uuid.uuid4().hex; folder.mkdir(mode=0o700)
    for name,content in [('review.json',json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)),('review.html',render_html(report))]:
        fd=os.open(folder/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'w',encoding='utf-8') as f:f.write(content)
    return folder
