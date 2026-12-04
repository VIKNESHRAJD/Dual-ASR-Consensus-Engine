from engine import *
import engine
engine.INDEX=prepare([('1','amoxicillin','IN','amoxicillin'),('2','ampicillin','IN','ampicillin')]); engine.POSTINGS,engine.PHON=build_postings(engine.INDEX); cached_rank.cache_clear()
def pred(t,p=.95): return dict(text=t,confidence={'confidence':p})
def trial(a,b,p=.95): return analyze(pred(a,p),pred(b,p))
a=trial('cough','cough'); d=trial('amoxicillin 500 mg','amoxicillin 50 mg'); n=trial('no fever','fever'); m=trial('medication is amoxilin','medication is amoxilin'); l=trial('cough','cough',.4); e=trial('',''); x=trial('<script>alert(1)</script>','<script>alert(1)</script>'); u=analyze({'text':'cough'},pred('cough'))
def rejected(filename):
    try: safe_input(filename); return False
    except ValueError:return True
checks={
 'agreement draft':a['review']['decision']=='DRAFT_FOR_REVIEW',
 'dosage conflict':d['review']['decision']=='ABSTAIN' and any(z.get('label')=='DOSAGE' for z in d['risk']['alerts']),
 'negation conflict':n['review']['decision']=='ABSTAIN',
 'unknown drug':m['review']['decision']=='ABSTAIN' and bool(m['review']['medication_candidates']),
 'low confidence':l['review']['decision']=='ABSTAIN',
 'empty text':e['review']['decision']=='ABSTAIN',
 'missing confidence':u['review']['decision']=='ABSTAIN',
 'original text':d['review']['raw_transcripts']['whisper']=='amoxicillin 500 mg',
 'mandatory review':all(z['review']['review_required'] and not z['review']['clinical_acceptance'] for z in [a,d,n,m,l,e,x,u]),
 'no correction':all(not z['review']['automatic_correction'] for z in [a,d,n,m,l,e,x,u]),
 'shared failure warning':a['review']['shared_failure_possible'],
 'exact medication candidate':json.loads(cached_rank('amoxicillin'))[0]['exact'],
 'cache consistency':cached_rank('amoxicillin')==cached_rank('amoxicillin'),
 'unit safety':normalize_v2('5 mg')!=normalize_v2('5 mcg'),
 'HTML escaping':'<script>' not in render_html(x) and '&lt;script&gt;' in render_html(x),
 'path traversal':rejected('../test.wav'),
 'unsupported format':rejected('audio.txt'),
 'strict JSON':bool(json.dumps(d,allow_nan=False))}
for name,ok in checks.items():require(ok,'Regression failed: '+name)
print(f'{len(checks)}/{len(checks)} regression checks passed')
cached_rank.cache_clear()
