"""Deterministic offline regression tests. Fake embeddings used only for software smoke test."""
import unittest, hashlib, tempfile, json
from pathlib import Path
import numpy as np
from build_dataset import build, validate, facts, save
from clinical_nlp import (Encoded, words, bio_targets, decode_bio, entity_bag, assertion_bag, relation_bag, canonical_bag, semantic_facts, rule_predict, heuristic_context, ClinicalHeads, safe_research_pair, pair_features, prf, binary_metrics, load_data, evaluate_split, evaluate_pilot, analyze_demo, legacy)

class FakeEncoder:
    """Stable fake features: no clinical knowledge, not reported as model performance."""
    def encode(self,texts):
        result={}
        for t in dict.fromkeys(texts):
            spans=words(t); rows=[]
            for a,b in spans:
                h=hashlib.sha256(t[a:b].encode()).digest()
                rows.append(np.asarray(list(h[:20]),dtype=np.float32)/127.5-1)
            result[t]=Encoded(t,spans,np.asarray(rows,dtype=np.float32))
        return result
class StubHeads:
    def semantic_score(self,a,b): return 0.0

class Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs,cls.pairs=build(); cls.by={d['id']:d for d in cls.docs}; cls.enc=FakeEncoder(); cls.encoded=cls.enc.encode([d['text'] for d in cls.docs])
        cls.group='train-000'
    def doc(self,variant): return self.by[f'{self.group}-{variant}']
    def test_dataset_integrity(self): self.assertTrue(validate(self.docs,self.pairs)); self.assertEqual(len(self.docs),684); self.assertEqual(len(self.pairs),684)
    def test_dataset_hash(self):
        with tempfile.TemporaryDirectory() as f:
            save(f); d,p,m=load_data(f); self.assertEqual(len(d),684)
            with (Path(f)/'clinical_documents.jsonl').open('a') as h:h.write('\n')
            with self.assertRaises(ValueError): load_data(f)
    def test_split_leakage(self):
        train=[d for d in self.docs if d['split']=='train']; test=[d for d in self.docs if d['split']=='test']
        self.assertFalse({d['group'] for d in train}&{d['group'] for d in test})
        for label in ('DRUG','SYMPTOM'):
            get=lambda ds:{e['text'] for d in ds for e in d['entities'] if e['label']==label}
            self.assertFalse(get(train)&get(test))
    def test_pair_gold(self):
        base=self.doc('base'); self.assertEqual(facts(base),facts(self.doc('paraphrase')))
        for v in ('dosage','negation','frequency','duration','swap','symptom','drug'): self.assertNotEqual(facts(base),facts(self.doc(v)))
    def test_bio_roundtrip(self):
        for d in self.docs:
            enc=self.encoded[d['text']]; pred=dict(entities=decode_bio(enc,bio_targets(d,enc)))
            self.assertEqual(entity_bag(d),entity_bag(pred))
    def test_orphan_i(self):
        e=self.enc.encode(['cough'])[ 'cough']; self.assertEqual(decode_bio(e,['I-SYMPTOM'])[0]['text'],'cough')
    def test_legacy_dosage_and_negation(self):
        a=rule_predict(legacy.normalize_v2('amoxicillin five hundred milligrams; no fever'))
        self.assertIn(('DOSAGE','500 mg'),canonical_bag(a)); self.assertIn(('NEGATION','no'),canonical_bag(a))
        h=heuristic_context(a); self.assertEqual(next(e for e in h['entities'] if e['label']=='SYMPTOM')['assertion'],'NEGATED')
    def test_legacy_frequency_suppression(self):
        a=rule_predict('metformin 500 mg every 8 hours for 5 days'); self.assertIn(('FREQUENCY','every 8 hours'),canonical_bag(a)); self.assertNotIn(('DURATION','8 hours'),canonical_bag(a))
    def test_relation_swap(self):
        a,b=self.doc('base'),self.doc('swap'); self.assertEqual(canonical_bag(a),canonical_bag(b)); self.assertNotEqual(semantic_facts(a),semantic_facts(b))
    def test_negation_scope(self):
        h=heuristic_context(rule_predict('no fever but cough')); result={e['text']:e['assertion'] for e in h['entities'] if e['label']=='SYMPTOM'}
        self.assertEqual(result,{'fever':'NEGATED','cough':'PRESENT'})
    def test_relation_metrics(self):
        a=self.doc('base'); self.assertEqual(sum(relation_bag(a).values()),6); self.assertEqual(sum(assertion_bag(a).values()),1)
    def test_metric_math(self):
        self.assertAlmostEqual(prf(2,1,1)['f1'],2/3); m=binary_metrics([0,0,1,1],[0,1,0,1]); self.assertEqual((m['tn'],m['fp'],m['fn'],m['tp']),(1,1,1,1)); self.assertTrue(np.isnan(prf(0,0,0)['f1']))
    def test_pair_symmetry(self):
        a,b=[self.encoded[self.doc(v)['text']] for v in ('base','dosage')]; np.testing.assert_array_equal(pair_features(a,b),pair_features(b,a))
    def test_safe_pair_flags(self):
        a,b=self.doc('base'),self.doc('swap'); r=safe_research_pair(a,b,rule_predict(a['text']),rule_predict(b['text']),self.encoded[a['text']],self.encoded[b['text']],StubHeads())
        self.assertEqual(r['neural_structured'],1); self.assertEqual(r['legacy_entity_bag'],0); self.assertTrue(r['review_required']); self.assertFalse(r['clinical_acceptance']); self.assertFalse(r['automatic_correction'])
    def test_paraphrase_not_structured_disagreement(self):
        a,b=self.doc('base'),self.doc('paraphrase'); r=safe_research_pair(a,b,rule_predict(a['text']),rule_predict(b['text']),self.encoded[a['text']],self.encoded[b['text']],StubHeads()); self.assertEqual(r['neural_structured'],0)
    def test_training_leakage_guard(self):
        with self.assertRaises(ValueError): ClinicalHeads().fit([self.by['test-000-base']],[],self.encoded)
    def test_input_approval(self):
        with self.assertRaises(ValueError): analyze_demo('a','b',None,None,approved_demo=False)
        with self.assertRaises(ValueError): analyze_demo('','b',None,None,approved_demo=True)
    def test_software_smoke_all_heads(self):
        # Fit and evaluate using FAKE vectors, deliberately never export scores.
        tr=[d for d in self.docs if d['split']=='train']; tp=[p for p in self.pairs if p['split']=='train']; heads=ClinicalHeads().fit(tr,tp,self.encoded)
        self.assertEqual(set(heads.semantic.classes_),{0,1}); self.assertEqual(set(heads.assertion.classes_),{'PRESENT','NEGATED'}); self.assertIn('NONE',heads.relation.classes_)
        v=evaluate_split(self.docs,self.pairs,self.encoded,heads,'validation'); self.assertEqual(len(v['pairs']),108); self.assertTrue((v['pairs']['review_required']).all()); self.assertFalse(v['pairs']['clinical_acceptance'].any())
        rep=analyze_demo('No fever.','Fever.',self.enc,heads,approved_demo=True); self.assertEqual(rep['raw_transcripts']['whisper'],'No fever.'); self.assertFalse(rep['clinical_acceptance']); self.assertEqual(rep['decision'],'REVIEW_REQUIRED')

if __name__=='__main__': unittest.main(verbosity=2)
