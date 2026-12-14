"""Phase 15 research pipeline. Frozen BioClinicalBERT + supervised linear task heads.
No automatic clinical acceptance, correction, or medical advice.
"""
from dataclasses import dataclass
from collections import Counter, defaultdict
from pathlib import Path
import json, re, time, math, hashlib, platform, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
import legacy_engine as legacy
from build_dataset import validate

SEED=15042
MODEL_ID='emilyalsentzer/Bio_ClinicalBERT'
MAX_TOKENS=256
BATCH_SIZE=16
PAIR_THRESHOLD=.5 # predeclared; not calibrated
NER_TYPES={'DRUG','DOSAGE','FREQUENCY','DURATION','SYMPTOM','NEGATION'}
REL_TYPES={'DOSAGE':'HAS_DOSAGE','FREQUENCY':'HAS_FREQUENCY','DURATION':'HAS_DURATION'}
WORD=re.compile(r'\w+(?:\.\d+)?|[^\w\s]',re.UNICODE)

@dataclass
class Encoded:
    text: str
    spans: list
    vectors: np.ndarray
    @property
    def pooled(self):
        return self.vectors.mean(axis=0) if len(self.vectors) else np.zeros(self.vectors.shape[1],dtype=np.float32)

def words(text): return [(m.start(),m.end()) for m in WORD.finditer(text)]

def load_data(folder):
    folder=Path(folder); manifest=json.loads((folder/'manifest.json').read_text())
    for name,h in manifest['sha256'].items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=h: raise ValueError(f'Dataset hash mismatch: {name}')
    read=lambda n:[json.loads(line) for line in (folder/n).read_text().splitlines() if line.strip()]
    docs,pairs=read('clinical_documents.jsonl'),read('transcript_pairs.jsonl')
    validate(docs,pairs); return docs,pairs,manifest

class ClinicalEncoder:
    def __init__(self,revision=None,device=None):
        import torch
        from transformers import AutoTokenizer, AutoModel
        from huggingface_hub import HfApi
        if tuple(map(int,torch.__version__.split('+')[0].split('.')[:2]))<(2,6):
            raise RuntimeError('Use PyTorch >= 2.6 for secure loading of the official PyTorch checkpoint.')
        self.torch=torch
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.revision=revision or HfApi().model_info(MODEL_ID).sha
        if not re.fullmatch(r'[0-9a-f]{40}',self.revision): raise ValueError('Supply a full Hugging Face commit SHA.')
        self.tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,revision=self.revision,use_fast=True,trust_remote_code=False)
        if not self.tokenizer.is_fast: raise RuntimeError('Fast tokenizer required for character offsets.')
        self.model=AutoModel.from_pretrained(MODEL_ID,revision=self.revision,trust_remote_code=False,weights_only=True).to(self.device).eval()
        for p in self.model.parameters(): p.requires_grad_(False)
        self.hidden_size=int(self.model.config.hidden_size)
    def encode(self,texts,batch_size=BATCH_SIZE):
        result={}; torch=self.torch
        texts=list(dict.fromkeys(texts))
        for start in range(0,len(texts),batch_size):
            batch=texts[start:start+batch_size]
            if any(not isinstance(t,str) or not t.strip() or len(t)>4000 for t in batch): raise ValueError('Use non-empty short synthetic text (<=4000 characters).')
            enc=self.tokenizer(batch,return_offsets_mapping=True,padding=True,truncation=False,return_tensors='pt')
            if enc['input_ids'].shape[1]>MAX_TOKENS: raise ValueError(f'Text exceeds {MAX_TOKENS} wordpieces; split manually. No silent truncation.')
            offsets=enc.pop('offset_mapping').numpy(); inputs={k:v.to(self.device) for k,v in enc.items()}
            with torch.inference_mode(): hidden=self.model(**inputs).last_hidden_state.float().cpu().numpy()
            for j,t in enumerate(batch):
                spans=words(t); matrix=[]
                for a,b in spans:
                    ids=[i for i,(u,v) in enumerate(offsets[j]) if v>u and u<b and v>a]
                    if not ids: raise ValueError(f'Unmapped word span {a}:{b}')
                    matrix.append(hidden[j,ids].mean(axis=0))
                result[t]=Encoded(t,spans,np.asarray(matrix,dtype=np.float32))
        return result

# BIO training targets use exact span annotations, not rule-based pseudo-labels.
def bio_targets(doc,enc):
    labels=[]; prev=None
    for a,b in enc.spans:
        matches=[e for e in doc['entities'] if e['start']<=a and b<=e['end']]
        if len(matches)>1: raise ValueError('Overlapping annotations not supported by this BIO head.')
        if matches:
            e=matches[0]; labels.append(('I-' if prev==e['id'] else 'B-')+e['label']); prev=e['id']
        else:
            if any(e['start']<b and a<e['end'] for e in doc['entities']): raise ValueError('Partial word annotation.')
            labels.append('O'); prev=None
    return labels

def decode_bio(enc,labels):
    if len(labels)!=len(enc.spans): raise ValueError('BIO length mismatch')
    result=[]; current=None
    for (a,b),tag in zip(enc.spans,labels):
        if tag=='O': current=None; continue
        prefix,label=tag.split('-',1)
        if label not in NER_TYPES or prefix not in ('B','I'): raise ValueError(f'Invalid BIO tag {tag}')
        if prefix=='I' and current is not None and current['label']==label:
            current['end']=b; current['text']=enc.text[current['start']:b]
        else:
            current=dict(id=f'e{len(result)}',label=label,start=a,end=b,text=enc.text[a:b]); result.append(current)
    return result

def span_vector(enc,e):
    ix=[i for i,(a,b) in enumerate(enc.spans) if a<e['end'] and b>e['start']]
    if not ix: raise ValueError('Entity has no token overlap')
    return enc.vectors[ix].mean(axis=0)

def context_vector(enc,a,b):
    ix=[i for i,(u,v) in enumerate(enc.spans) if u<b and v>a]
    return enc.vectors[ix].mean(axis=0) if ix else np.zeros(enc.vectors.shape[1],dtype=np.float32)

def assertion_features(enc,e):
    return np.concatenate([span_vector(enc,e),context_vector(enc,max(0,e['start']-50),e['end']+25),enc.pooled])

def relation_features(enc,h,t):
    lo,hi=sorted([h,t],key=lambda x:x['start']); gap=hi['start']-lo['end']
    between=context_vector(enc,lo['end'],hi['start']) if gap>0 else np.zeros(enc.vectors.shape[1],dtype=np.float32)
    # Explicit positional features are part of this trainable relation head.
    return np.concatenate([span_vector(enc,h),span_vector(enc,t),between,np.array([(t['start']-h['start'])/100,abs(gap)/100,float(';' in enc.text[lo['end']:hi['start']]),float('.' in enc.text[lo['end']:hi['start']])],dtype=np.float32)])

def candidate_relations(entities):
    return [(h,t) for h in entities if h['label']=='DRUG' for t in entities if t['label'] in REL_TYPES]

def pair_features(a,b):
    # Symmetric, frozen contextual sentence embeddings; no ground-truth features.
    x,y=a.pooled,b.pooled
    return np.concatenate([np.abs(x-y),x*y,(x+y)/2])

def make_head():
    return make_pipeline(StandardScaler(),SGDClassifier(loss='log_loss',alpha=1e-4,max_iter=500,tol=1e-3,class_weight='balanced',random_state=SEED,average=True))

class ClinicalHeads:
    def fit(self,docs,pairs,encoded):
        if any(d['split']!='train' for d in docs) or any(p['split']!='train' for p in pairs): raise ValueError('Training accepts only train records.')
        by={d['id']:d for d in docs}
        if not docs or not pairs or any(p['left'] not in by or p['right'] not in by for p in pairs): raise ValueError('Invalid training pair membership.')
        nx=[]; ny=[]; ax=[]; ay=[]; rx=[]; ry=[]; px=[]; py=[]
        for d in docs:
            enc=encoded[d['text']]; nx.append(enc.vectors); ny.extend(bio_targets(d,enc))
            for e in d['entities']:
                if e['label']=='SYMPTOM': ax.append(assertion_features(enc,e)); ay.append(e['assertion'])
            # All type-compatible drug-to-attribute candidates, including negatives.
            rel={(r['head'],r['tail']):r['label'] for r in d['relations']}
            for h,t in candidate_relations(d['entities']):
                rx.append(relation_features(enc,h,t)); ry.append(rel.get((h['id'],t['id']),'NONE'))
        for p in pairs:
            px.append(pair_features(encoded[by[p['left']]['text']],encoded[by[p['right']]['text']])); py.append(p['disagreement'])
        self.ner=make_head().fit(np.concatenate(nx),ny)
        self.assertion=make_head().fit(np.asarray(ax),ay)
        self.relation=make_head().fit(np.asarray(rx),ry)
        self.semantic=make_head().fit(np.asarray(px),py)
        self.training_counts=dict(ner_words=len(ny),assertion_examples=len(ay),relation_candidates=len(ry),semantic_pairs=len(py))
        return self
    def context(self,enc,entities):
        ents=[dict(e) for e in entities]
        symptoms=[e for e in ents if e['label']=='SYMPTOM']
        if symptoms:
            for e,tag in zip(symptoms,self.assertion.predict(np.asarray([assertion_features(enc,e) for e in symptoms]))): e['assertion']=str(tag)
        candidates=candidate_relations(ents); relations=[]
        if candidates:
            # One best candidate drug per attribute; NONE can abstain. Scores uncalibrated.
            probs=self.relation.predict_proba(np.asarray([relation_features(enc,h,t) for h,t in candidates]))
            classes=list(self.relation.classes_); best={}
            for (h,t),pr in zip(candidates,probs):
                label=REL_TYPES[t['label']]
                if label not in classes: continue
                idx=classes.index(label)
                if int(np.argmax(pr))!=idx: continue
                score=float(pr[idx]); key=t['id']
                if key not in best or score>best[key][0]: best[key]=(score,dict(head=h['id'],tail=t['id'],label=label))
            relations=[x[1] for x in best.values()]
        return dict(text=enc.text,entities=ents,relations=relations)
    def predict(self,enc):
        if not len(enc.spans): return dict(text=enc.text,entities=[],relations=[])
        tags=self.ner.predict(enc.vectors)
        return self.context(enc,decode_bio(enc,tags))
    def semantic_score(self,a,b):
        col=list(self.semantic.classes_).index(1)
        return float(self.semantic.predict_proba(pair_features(a,b)[None,:])[0,col])

# Legacy code itself is copied byte-for-byte from the user's phase14_web.zip.
def rule_predict(text):
    # Common normalized text is the evaluation coordinate system.
    if legacy.normalize_v2(text)!=text: raise ValueError('Pass normalized text to rule_predict.')
    ents=[dict(e,id=f'r{i}') for i,e in enumerate(legacy.extract(text)) if e['label'] in NER_TYPES]
    return dict(text=text,entities=ents,relations=[])

def same_clause(text,a,b):
    lo,hi=sorted([a,b],key=lambda x:x['start']); gap=text[lo['end']:hi['start']]
    return not re.search(r'[;.!?]|\b(?:but|however)\b',gap)

def heuristic_context(pred):
    # NEW comparison heuristic; not falsely presented as an existing Phase 14 feature.
    text=pred['text']; ents=[dict(e) for e in pred['entities']]; relations=[]
    for e in ents:
        if e['label']=='SYMPTOM':
            neg=any(n['label']=='NEGATION' and n['end']<=e['start'] and e['start']-n['end']<=45 and same_clause(text,n,e) for n in ents)
            e['assertion']='NEGATED' if neg else 'PRESENT'
        if e['label'] in REL_TYPES:
            drugs=[h for h in ents if h['label']=='DRUG' and same_clause(text,h,e)]
            if drugs:
                h=min(drugs,key=lambda h:abs((h['start']+h['end'])/2-(e['start']+e['end'])/2))
                relations.append(dict(head=h['id'],tail=e['id'],label=REL_TYPES[e['label']]))
    return dict(text=text,entities=ents,relations=relations)

def entity_key(e): return (e['start'],e['end'],e['label'])
def entity_bag(d): return Counter(entity_key(e) for e in d['entities'])
def assertion_bag(d): return Counter((*entity_key(e),e['assertion']) for e in d['entities'] if e['label']=='SYMPTOM' and e.get('assertion') in ('PRESENT','NEGATED'))
def relation_bag(d):
    ids={e['id']:e for e in d['entities']}
    return Counter((*entity_key(ids[r['head']]),r['label'],*entity_key(ids[r['tail']])) for r in d['relations'])
def canonical_bag(d): return Counter((e['label'],legacy.canonical(e['label'],e['text'])) for e in d['entities'])
def semantic_facts(d):
    ids={e['id']:e for e in d['entities']}
    return Counter([(legacy.canonical(ids[r['head']]['label'],ids[r['head']]['text']),r['label'],legacy.canonical(ids[r['tail']]['label'],ids[r['tail']]['text'])) for r in d['relations']]+[(legacy.canonical(e['label'],e['text']),'ASSERTION',e['assertion']) for e in d['entities'] if e['label']=='SYMPTOM' and 'assertion' in e])

def safe_research_pair(a,b,rule_a,rule_b,enc_a,enc_b,heads):
    text_a,text_b=a['text'],b['text']; score=heads.semantic_score(enc_a,enc_b)
    # Existing Phase 14 risk function without terminology lookup or ASR confidence.
    legacy_risk=legacy.assess('phase15',{'whisper':text_a,'wav2vec':text_b},{'whisper':rule_a['entities'],'wav2vec':rule_b['entities']},{'whisper':[],'wav2vec':[]})
    facts_a,facts_b=semantic_facts(a),semantic_facts(b)
    # For semantic equivalence, negation cue surface form can differ. Use the symptom assertion head instead.
    bags=lambda d:Counter({k:v for k,v in canonical_bag(d).items() if k[0]!='NEGATION'})
    structured=bool(bags(a)!=bags(b) or facts_a!=facts_b)
    semantic=bool(score>=PAIR_THRESHOLD)
    return dict(text_mismatch=int(text_a!=text_b),legacy_entity_bag=int(canonical_bag(rule_a)!=canonical_bag(rule_b)),legacy_priority_no_lookup=int(legacy_risk['priority_alert']),legacy_risk_score=legacy_risk['score'],neural_structured=int(structured),semantic_head=int(semantic),semantic_score=score,hybrid_research=int(structured or semantic),conservative_union=int(structured or semantic or legacy_risk['priority_alert']),only_left_facts=list((facts_a-facts_b).elements()),only_right_facts=list((facts_b-facts_a).elements()),review_required=True,clinical_acceptance=False,automatic_correction=False,shared_failure_possible=True)

# Exact span and label matches (micro). Undefined denominators are NaN, not invented zeros.
def prf(tp,fp,fn):
    return dict(tp=int(tp),fp=int(fp),fn=int(fn),precision=tp/(tp+fp) if tp+fp else np.nan,recall=tp/(tp+fn) if tp+fn else np.nan,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan,support=int(tp+fn))
def aggregate(gold,pred,fn):
    tp=fp=miss=0
    for g,p in zip(gold,pred):
        x,y=fn(g),fn(p); tp+=sum((x&y).values()); fp+=sum((y-x).values()); miss+=sum((x-y).values())
    return prf(tp,fp,miss)

def binary_metrics(y,p):
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel(); out=prf(tp,fp,fn)
    out.update(tn=int(tn),accuracy=float((tp+tn)/len(y)) if len(y) else np.nan,specificity=float(tn/(tn+fp)) if tn+fp else np.nan,false_negative_rate=float(fn/(fn+tp)) if fn+tp else np.nan,n=len(y)); return out

PAIR_METHODS=['text_mismatch','legacy_entity_bag','legacy_priority_no_lookup','neural_structured','semantic_head','hybrid_research','conservative_union']

def evaluate_split(docs,pairs,encoded,heads,split):
    ds=[d for d in docs if d['split']==split]; ps=[p for p in pairs if p['split']==split]
    if not ds or not ps: raise ValueError(f'Empty split {split}')
    by={d['id']:d for d in ds}; neural={}; rule={}; heur={}; oracle={}; timing=[]
    for d in ds:
        t=d['text']; s=time.perf_counter(); rule[d['id']]=rule_predict(t); r=(time.perf_counter()-s)*1000
        s=time.perf_counter(); heur[d['id']]=heuristic_context(rule[d['id']]); h=(time.perf_counter()-s)*1000
        s=time.perf_counter(); neural[d['id']]=heads.predict(encoded[t]); n=(time.perf_counter()-s)*1000
        oracle[d['id']]=heads.context(encoded[t],d['entities'])
        timing.append(dict(split=split,id=d['id'],legacy_extraction_ms=r,heuristic_context_ms=h,neural_heads_only_ms=n))
    table=[]
    for name,predictions,with_context in [('legacy_rules',rule,False),('rules_plus_heuristic',heur,True),('bioclinicalbert_heads',neural,True),('neural_context_gold_entities',oracle,True)]:
        pred=[predictions[d['id']] for d in ds]
        if name!='neural_context_gold_entities':
            table.append(dict(split=split,method=name,task='NER_exact_span_micro',label='ALL',**aggregate(ds,pred,entity_bag)))
            for label in sorted(NER_TYPES):
                def select(d,label=label): return Counter({k:v for k,v in entity_bag(d).items() if k[-1]==label})
                table.append(dict(split=split,method=name,task='NER_exact_span',label=label,**aggregate(ds,pred,select)))
        if with_context:
            table.append(dict(split=split,method=name,task='assertion_joint_span_micro',label='ALL',**aggregate(ds,pred,assertion_bag)))
            for tag in ['NEGATED','PRESENT']:
                def select(d,tag=tag): return Counter({k:v for k,v in assertion_bag(d).items() if k[-1]==tag})
                table.append(dict(split=split,method=name,task='assertion_joint_span',label=tag,**aggregate(ds,pred,select)))
            table.append(dict(split=split,method=name,task='relation_joint_span_micro',label='ALL',**aggregate(ds,pred,relation_bag)))
            for tag in REL_TYPES.values():
                def select(d,tag=tag): return Counter({k:v for k,v in relation_bag(d).items() if k[3]==tag})
                table.append(dict(split=split,method=name,task='relation_joint_span',label=tag,**aggregate(ds,pred,select)))
    rows=[]
    for p in ps:
        a,b=p['left'],p['right']; rows.append({**p,**safe_research_pair(neural[a],neural[b],rule[a],rule[b],encoded[by[a]['text']],encoded[by[b]['text']],heads)})
    pair_df=pd.DataFrame(rows); pair_table=[]
    for m in PAIR_METHODS:
        pair_table.append(dict(split=split,method=m,category='ALL',**binary_metrics(pair_df.disagreement,pair_df[m])))
        for cat,sub in pair_df.groupby('category'):
            pair_table.append(dict(split=split,method=m,category=cat,**binary_metrics(sub.disagreement,sub[m])))
    records=[dict(id=d['id'],split=split,gold=d,legacy=rule[d['id']],heuristic=heur[d['id']],neural=neural[d['id']]) for d in ds]
    return dict(entity_metrics=pd.DataFrame(table),pair_metrics=pd.DataFrame(pair_table),pairs=pair_df,timing=pd.DataFrame(timing),records=records)

def evaluate_pilot(pilot,encoded,heads):
    # The existing five reference annotations are not a held-out independent test.
    # ASR entity preservation is measured versus reference annotations, not transcript-level NER gold.
    rows=[]
    for source in ['reference','whisper','wav2vec']:
        for name in ['legacy_rules','bioclinicalbert_heads']:
            total=[0,0,0]
            for r in pilot:
                t=legacy.normalize_v2(r['raw'][source]); g=Counter((e['label'],legacy.canonical(e['label'],e['text'])) for e in r['gold'] if e['label'] in NER_TYPES)
                pred=rule_predict(t) if name=='legacy_rules' else heads.predict(encoded[t]); p=canonical_bag(pred)
                stats=(sum((g&p).values()),sum((p-g).values()),sum((g-p).values())); total=[a+b for a,b in zip(total,stats)]
            rows.append(dict(dataset='historical_single_speaker_development_only',source=source,method=name,metric='canonical_entity_occurrence_preservation_vs_reference',**prf(*total)))
    return pd.DataFrame(rows)

def analyze_demo(raw_a,raw_b,encoder,heads,approved_demo=False):
    if approved_demo is not True: raise ValueError('Explicit approval for synthetic/consented non-patient demo required; no patient data.')
    if any(not isinstance(x,str) or not x.strip() or len(x)>4000 for x in (raw_a,raw_b)): raise ValueError('Two nonempty short transcripts required.')
    a,b=map(legacy.normalize_v2,(raw_a,raw_b)); encoded=encoder.encode([a,b]); ea,eb=encoded[a],encoded[b]
    pa,pb=heads.predict(ea),heads.predict(eb)
    report=safe_research_pair(pa,pb,rule_predict(a),rule_predict(b),ea,eb,heads)
    return dict(schema_version='0.15.0',raw_transcripts={'whisper':raw_a,'wav2vec':raw_b},normalized_transcripts={'whisper':a,'wav2vec':b},clinical_nlp={'whisper':pa,'wav2vec':pb},disagreement=report,decision='REVIEW_REQUIRED',clinical_acceptance=False,automatic_correction=False,review_required=True,limitations=['Experimental text-only NLP; no new ASR inference performed','Scores not calibrated; missing or shared ASR errors possible','No independent clinical validation','Original transcripts preserved; no treatment advice'])

def baseline_only(docs,pairs,split='validation'):
    ds=[d for d in docs if d['split']==split]; ps=[p for p in pairs if p['split']==split]
    rules={d['id']:rule_predict(d['text']) for d in ds}; heurs={k:heuristic_context(v) for k,v in rules.items()}; rows=[]
    for task,fn,pred in [('NER_exact_span_micro',entity_bag,rules),('assertion_joint_span_micro',assertion_bag,heurs),('relation_joint_span_micro',relation_bag,heurs)]:
        rows.append(dict(split=split,method='legacy_rules' if task.startswith('NER') else 'rules_plus_heuristic',task=task,**aggregate(ds,[pred[d['id']] for d in ds],fn)))
    y=[]; methods={k:[] for k in ['text_mismatch','legacy_entity_bag','legacy_priority_no_lookup']}
    for p in ps:
        a,b=rules[p['left']],rules[p['right']]; y.append(p['disagreement']); methods['text_mismatch'].append(int(a['text']!=b['text'])); methods['legacy_entity_bag'].append(int(canonical_bag(a)!=canonical_bag(b)))
        risk=legacy.assess('phase15',{'whisper':a['text'],'wav2vec':b['text']},{'whisper':a['entities'],'wav2vec':b['entities']},{'whisper':[],'wav2vec':[]}); methods['legacy_priority_no_lookup'].append(int(risk['priority_alert']))
    for m,p in methods.items(): rows.append(dict(split=split,method=m,task='pair_disagreement',**binary_metrics(y,p)))
    return pd.DataFrame(rows)
