"""Original, synthetic, non-patient fixture generator. No model-generated labels."""
import re, json, random, hashlib
from pathlib import Path
from legacy_engine import normalize_v2
SEED=15042
# All lexical pools and template families are partition-specific.
POOLS={
 'train': (['amoxicillin','metformin','cetirizine','atorvastatin','ibuprofen','salbutamol','insulin','levothyroxine','ampicillin','penicillin','loratadine','omeprazole'],['cough','fever','chest pain','dizziness','nausea','headache','fatigue','rash']),
 'validation': (['doxycycline','azithromycin','naproxen','losartan','simvastatin','fexofenadine'],['vomiting','abdominal pain','wheezing','sore throat']),
 'test': (['clindamycin','fluconazole','amlodipine','gabapentin','pantoprazole','bisoprolol','carbamazepine','allopurinol'],['shortness of breath','back pain','palpitations','joint stiffness','blurred vision','itching'])}
TEMPLATES={
 'train': [
  ('take {d1} {q1} {f1} for {t1}; take {d2} {q2} {f2} for {t2}. patient {cue} {s}', 'reports','denies'),
  ('patient {cue} {s}. medication list: {d1}, {q1}, {f1}, for {t1}; also {d2}, {q2}, {f2}, for {t2}', 'reports','reports no'),
  ('prescribed {d1} at {q1} {f1} for {t1}; prescribed {d2} at {q2} {f2} for {t2}. there {cue} {s}', 'is','is no'),
  ('for {t2} take {d2} {q2} {f2}; for {t1} take {d1} {q1} {f1}. the patient {cue} {s}', 'has','has no'),
 ],
 'validation': [
  ('the chart lists {d1} {q1} {f1} for {t1}; the second item is {d2} {q2} {f2} for {t2}. patient {cue} {s}', 'has','does not have'),
  ('{cue} {s}. plan lists {d2} at {q2}, {f2}, for {t2}; plus {d1} at {q1}, {f1}, for {t1}', 'complaint of','no complaint of'),
 ],
 'test': [
  ('current entries are {d1} at {q1} {f1} for {t1}; separately {d2} at {q2} {f2} for {t2}. patient {cue} {s}', 'experiences','does not experience'),
  ('the patient {cue} {s}. listed for {t2}: {d2} {q2} {f2}; listed for {t1}: {d1} {q1} {f1}', 'mentions','denies'),
 ]}
# Only the explicitly tagged cue fragment is an entity (not the whole clause).
NEG_FRAG={'denies':'denies','reports no':'no','is no':'no','has no':'no','does not have':'does not','no complaint of':'no','does not experience':'does not'}
LABEL={'d1':'DRUG','d2':'DRUG','q1':'DOSAGE','q2':'DOSAGE','f1':'FREQUENCY','f2':'FREQUENCY','t1':'DURATION','t2':'DURATION','s':'SYMPTOM'}
ATTRS={'q':'HAS_DOSAGE','f':'HAS_FREQUENCY','t':'HAS_DURATION'}

def render(split,style,vals,neg,doc_id,group):
    template,pos,nc=TEMPLATES[split][style]
    cue=nc if neg else pos
    text=''; ents=[]; last=0
    for m in re.finditer(r'\{(\w+)\}',template):
        text+=template[last:m.start()]; field=m[1]; start=len(text)
        value=cue if field=='cue' else vals[field]; text+=value; last=m.end()
        if field in LABEL:
            e=dict(id=field,label=LABEL[field],start=start,end=len(text),text=value)
            if field=='s': e['assertion']='NEGATED' if neg else 'PRESENT'
            ents.append(e)
        elif neg:
            frag=NEG_FRAG[cue]; a=start+cue.index(frag)
            ents.append(dict(id='neg',label='NEGATION',start=a,end=a+len(frag),text=frag))
    text+=template[last:]
    assert normalize_v2(text)==text, (text,normalize_v2(text))
    relations=[dict(head=f'd{i}',tail=f'{a}{i}',label=l) for i in (1,2) for a,l in ATTRS.items()]
    return dict(id=doc_id,group=group,split=split,template_id=f'{split}_{style}',text=text,entities=ents,relations=relations)

def build():
    rng=random.Random(SEED); docs=[]; pairs=[]
    counts={'train':48,'validation':12,'test':16}
    freq=['once daily','twice daily','3 times daily','every 6 hours','every 8 hours','every 12 hours']
    for split,n in counts.items():
        drugs,symptoms=POOLS[split]; seen=set()
        for j in range(n):
            while True:
                d1,d2=rng.sample(drugs,2); f1,f2=rng.sample(freq,2); q1,q2=rng.sample([25,50,100,200,250,400,500,750],2)
                vals=dict(d1=d1,d2=d2,q1=f'{q1} mg',q2=f'{q2} mg',f1=f1,f2=f2,t1=f'{rng.randrange(2,15)} days',t2=f'{rng.randrange(2,15)} days',s=rng.choice(symptoms))
                sig=tuple(vals.values())
                if sig not in seen: seen.add(sig); break
            group=f'{split}-{j:03}'; neg=bool(j%2); a=j%len(TEMPLATES[split]); b=(a+1)%len(TEMPLATES[split])
            # The annotations are explicitly authored through slot substitutions.
            variants=[('base',a,vals,neg),('paraphrase',b,vals,neg),('dosage',a,{**vals,'q1':f'{q1+10} mg'},neg),('negation',a,vals,not neg),('frequency',a,{**vals,'f1':f2},neg),('duration',a,{**vals,'t1':f'{int(vals["t1"].split()[0])+2} days'},neg),('swap',a,{**vals,'q1':vals['q2'],'q2':vals['q1']},neg),('symptom',a,{**vals,'s':next(s for s in symptoms if s!=vals['s'])},neg),('drug',a,{**vals,'d1':next(d for d in drugs if d not in (d1,d2))},neg)]
            for name,style,v,ne in variants:
                docs.append(render(split,style,v,ne,f'{group}-{name}',group))
            for name,_,_,_ in variants:
                pairs.append(dict(id=f'{group}-pair-{name}',group=group,split=split,left=f'{group}-base',right=f'{group}-{name}',category='identical' if name=='base' else name,disagreement=int(name not in ('base','paraphrase'))))
    return docs,pairs

def validate(docs,pairs):
    by={d['id']:d for d in docs}; assert len(by)==len(docs)
    assert len({p['id'] for p in pairs})==len(pairs)
    seen={}; groups={}; templates={}; lexical={}
    for d in docs:
        # repeated exact text inside a split is permissible; never across splits.
        for index,k in [(seen,d['text']),(groups,d['group']),(templates,d['template_id'])]:
            assert k not in index or index[k]==d['split'], ('leakage',k)
            index[k]=d['split']
        prev=0; ids={e['id']:e for e in d['entities']}; assert len(ids)==len(d['entities'])
        for e in sorted(d['entities'],key=lambda e:e['start']):
            assert prev<=e['start']<e['end']<=len(d['text']) and d['text'][e['start']:e['end']]==e['text']
            prev=e['end']
            if e['label'] in ('DRUG','SYMPTOM'):
                k=(e['label'],e['text']); assert k not in lexical or lexical[k]==d['split']; lexical[k]=d['split']
        for r in d['relations']:
            assert ids[r['head']]['label']=='DRUG' and ids[r['tail']]['label']=={'HAS_DOSAGE':'DOSAGE','HAS_FREQUENCY':'FREQUENCY','HAS_DURATION':'DURATION'}[r['label']]
    for p in pairs:
        a,b=by[p['left']],by[p['right']]; assert a['split']==b['split']==p['split'] and a['group']==b['group']==p['group']
        assert int(facts(a)!=facts(b))==p['disagreement']
    return True

def facts(d):
    ids={e['id']:e for e in d['entities']}
    return sorted([(ids[r['head']]['text'],r['label'],ids[r['tail']]['text']) for r in d['relations']]+[(e['text'],'ASSERTION',e['assertion']) for e in d['entities'] if e['label']=='SYMPTOM'])

def save(root):
    root=Path(root); root.mkdir(parents=True,exist_ok=True); docs,pairs=build(); validate(docs,pairs)
    files={}
    for name,rows in [('clinical_documents.jsonl',docs),('transcript_pairs.jsonl',pairs)]:
        p=root/name; p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows)); files[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=dict(version='1.0',seed=SEED,source='Original authored template-generated synthetic non-patient text; not audio or prescribing instructions',counts={s:dict(documents=sum(d['split']==s for d in docs),pairs=sum(p['split']==s for p in pairs),groups=len({d['group'] for d in docs if d['split']==s})) for s in POOLS},sha256=files,limitations=['Artificial two-medication sentences; combinations and amounts are not treatment recommendations','Held-out template and medication/symptom vocabulary pools, not independent clinical speakers','No clinical validation','Some duplicate wording possible within a split; pair groups must remain intact'])
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)); return manifest
if __name__=='__main__': print(save(Path(__file__).parent/'datasets'))
