"""Presentation-only summary of existing engine decisions."""
import math

NAMES={'DRUG':'Medication name','DOSAGE':'Medication dosage','NEGATION':'Negation','ALLERGY':'Allergy','FREQUENCY':'Frequency','DURATION':'Duration','CONDITION':'Condition','MEASUREMENT':'Measurement','ANATOMY':'Anatomy','SYMPTOM':'Symptom'}

def final_result(report):
    r=report['review']; decision=r.get('decision','UNKNOWN'); score=r.get('risk_score')
    alerts=[a for a in report.get('risk',{}).get('alerts',[]) if isinstance(a,dict) and not (a.get('kind')=='agreement_not_verification' and a.get('weight')==0)]
    def weight(a):
        w=a.get('weight'); return w if isinstance(w,(int,float)) and math.isfinite(w) else 0
    def values(items):
        return ', '.join(str(i.get('value',''))+(f" (×{i['count']})" if i.get('count',1)>1 else '') for i in items if isinstance(i,dict)) or 'not extracted'
    reasons=[]
    for a in sorted(alerts,key=weight,reverse=True):
        kind=a.get('kind','alert'); label=a.get('label')
        if kind=='entity_disagreement':
            reasons.append(f"{NAMES.get(label,label or 'Clinical entity')} mismatch — Whisper: {values(a.get('only_whisper',[]))}; Wav2Vec: {values(a.get('only_wav2vec',[]))}.")
        elif kind=='unknown_medication': reasons.append(f"Unresolved medication term ({a.get('model','model')}): {a.get('query','unknown')}.")
        else: reasons.append(str(kind).replace('_',' ').capitalize()+'.')
    blockers=r.get('reasons',[])
    for code,desc in [('insufficient_confidence','Confidence is missing or below the configured threshold.'),('confidence_inconsistent','Confidence evidence is inconsistent.'),('changed_or_invalid_inference','Inference evidence is invalid or changed.'),('medication_review_flag','Medication terminology requires manual review, even for exact lexical matches.'),('empty_transcript','At least one transcript is empty.'),('entity_alignment_disagreement','Extracted entity order or values disagree.'),('text_disagreement','Normalized transcripts differ.'),('upstream_abstention','Upstream confidence or risk checks require abstention.'),('clinical_risk_override','Clinical risk override is active.'),('upstream_alert','A blocking clinical alert is present.')]:
        if code in blockers and desc not in reasons: reasons.append(desc)
    model=r.get('selected_model'); draft=r.get('draft'); raw=r.get('raw_transcripts',{})
    eligible=decision=='DRAFT_FOR_REVIEW' and not blockers and not alerts and model in ('whisper','wav2vec') and isinstance(draft,str) and bool(draft.strip()) and draft==raw.get(model)
    if eligible:
        title='DRAFT FOR REVIEW'; tone='draft'; reason='No blocking rules triggered at the configured threshold. Both models may still share errors.'; selected=f"{model.title()} — {draft}"; action='Verify the selected draft against the original audio before any use.'
    else:
        title=('CRITICAL DISAGREEMENT' if any(a.get('kind')=='entity_disagreement' and weight(a)>=90 for a in alerts) else 'CRITICAL ALERT' if isinstance(score,(int,float)) and score>=90 else 'REVIEW REQUIRED'); tone='alert'; reason=reasons[0] if reasons else 'No eligible verified draft is available.'; selected='None'; action='Review the original audio and resolve all flagged information before accepting either transcript.'
    return dict(title=title,tone=tone,reason=reason,decision=decision,recommended_action=action,selected_transcript=selected,additional_reasons=reasons[1:] if not eligible else [],risk_score=score)
