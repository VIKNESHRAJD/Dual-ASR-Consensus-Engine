# MedSignal 2.0 — Phase 15: Advanced Clinical NLP

**Milestone: v0.15.0 (experimental; real-model evaluation pending)**

Phase 15 adds an independent NLP research layer to the existing Dual-ASR project. It consumes two text transcripts rather than replacing Whisper, Wav2Vec 2.0 or the Phase 14 web app. No patient data, clinical decision automation, medication changes or production deployment are supported.

## Run in Google Colab (recommended)

1. Open [Google Colab](https://colab.research.google.com/), upload `DUAL_ASR_Phase_15.ipynb`, select Runtime → Change runtime type → T4 GPU (if available), and run the cells in order. CPU also works, more slowly.
2. The notebook recreates the code and datasets in an isolated `MedSignal_Phase15` working folder. The official BioClinicalBERT checkpoint is downloaded once from Hugging Face. Internet access is needed for installation and model weights. No cloud clinical API is called and no text is sent to a remote inference endpoint.
3. The notebook runs regression tests first, then loads the checkpoint, fits four supervised linear classifiers on frozen transformer features, evaluates validation and held-out synthetic test data, optionally evaluates the historical development pilot separately, and exports predictions, metrics, timings, plots, provenance and fitted task heads.
4. Download the results ZIP from the last cell. Runtime storage is temporary. Keep results and model-head artifacts locally; the checkpoint is downloaded from the recorded model revision when needed.

The model is `emilyalsentzer/Bio_ClinicalBERT`, a pretrained contextual encoder, not a ready-to-use clinical NER model. Only task heads are trained here. The encoder is frozen. The semantic head is a supervised binary disagreement classifier, **not** a clinical NLI model. Its score is not calibrated. The research hybrid combines semantic and structured disagreement; the conservative union also retains the legacy priority flag. No method produces a clinically approved transcript.

## Datasets

`datasets/clinical_documents.jsonl`: 684 normalized synthetic texts with nonoverlapping character spans, BIO-compatible entities, PRESENT/NEGATED symptom assertions and explicit drug-to-dosage/frequency/duration relations.

`datasets/transcript_pairs.jsonl`: 684 text pairs with explicit labels for identical text, paraphrase, dosage, negation, frequency, duration, drug, symptom and swapped drug–dose associations. Each group contains a base text and eight variants. Pair labels are derived from authored facts, not from predictions. The generator is `build_dataset.py`; the manifest contains SHA-256 hashes.

| Split | Groups | Texts | Pairs |
|---|---:|---:|---:|
| Train | 48 | 432 | 432 |
| Validation | 12 | 108 | 108 |
| Held-out synthetic test | 16 | 144 | 144 |

Groups, exact text across splits, template families and medication/symptom vocabularies are disjoint. The held-out vocabulary deliberately stresses the limited dictionary baseline, not a representative estimate of real-world error frequency. The examples are highly structured artificial sentences, not independent clinical data or prescribing instructions. Counts are text records, not audio recordings or patients. Some text may repeat within one group/split. The five original single-speaker development reference recordings and 12 reference entities are included as a separate historical text fixture derived from the user's supplied Phase 5 result JSON. They are never used to fit the new classifiers. Historical ASR outputs have no independent transcript-level annotation, so the historical metric is **entity preservation versus the reference**. This is not held-out clinical accuracy. Keep the historical fixture private unless publication is authorized. The standalone notebook does not embed historical transcripts: enable the optional historical-pilot cell and upload the supplied `historical_pilot.json` or original `results.zip`. The synthetic benchmark needs no separate upload.

Phase 16 will expand the corpus with licensed public clinical speech/text data, independent human annotation and real speaker-disjoint evaluation. No external clinical dataset is claimed to have been downloaded or incorporated in this phase.

## Evaluation design

- Compare exactly the existing Phase 14 normalization and extractor on six common labels. `legacy_engine.py` is copied from the uploaded `phase14_web.zip`; its original report dependencies are included solely to make the import work. No ASR or RxNorm calls are made from that engine here.
- Compare new rule-plus-nearest-clause heuristics and new trained heads for assertion/relation extraction. Phase 14 did not have equivalent explicit assertion/relationship labels. Gold-entity context results are an oracle diagnostic, not end-to-end performance.
- NER uses exact character-span + label micro precision, recall and F1; assertion uses exact symptom span + assertion; relations use exact endpoints + relation label. Report per-label breakdowns.
- Pair metrics: accuracy, precision, recall, F1, specificity, false-negative rate, confusion counts, and category breakdown. Undefined metrics are blank/NaN, not fabricated. Compare normalized text mismatch, legacy entity bag, legacy priority without lookup, structured neural comparison, semantic classifier, hybrid, conservative union. The Phase 14 clinical risk score is not a calibrated probability.
- Fit only train, keep threshold 0.5 fixed, validate, then run the synthetic test once. Do not tune using test results. Once inspected for development, this test must be retired for a future independent claim.
- Encoder timing is separate from head-only timing; do not compare them as equivalent end-to-end latency.
- The supplied `baseline_validation.csv` contains actual local validation baseline metrics only. Real BioClinicalBERT download/training was not performed in the authoring environment. The 18 offline tests include a fake-embedding software smoke test; its scores are never reported as real model performance.

## Integration

`clinical_nlp.analyze_demo(raw_a, raw_b, encoder, heads, approved_demo=True)` accepts short approved synthetic/consented non-patient transcript pairs, retains originals and returns JSON-compatible evidence. All output is marked `REVIEW_REQUIRED`; no automatic correction or acceptance. Treat normalized-text offsets as offsets in the normalized text, not the original audio or transcript. Longer text is rejected rather than silently truncated. The original Phase 14 server is unchanged.

## Local regression tests

In the existing project environment (Python 3.12 recommended, compatible PyTorch/Transformers):

```bash
cd phase15_nlp
python -m pip install -r requirements-colab.txt
python -m unittest -v test_phase15
```

The tests work without downloading the checkpoint. Do not load task-head joblib files from untrusted sources. Version-specific joblib artifacts may require the recorded environment.

## References

- Alsentzer et al. (2019), [Publicly Available Clinical BERT Embeddings](https://arxiv.org/abs/1904.03323), DOI 10.18653/v1/W19-1909.
- [Bio+Clinical BERT model card](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT).
- Baseline: user-provided MedSignal Phase 14 `engine.py` and Phase 5 result annotations.

## Git

Keep Phase 15 on a feature branch until the real notebook finishes and results have been reviewed. Commit code, notebook, synthetic fixtures and manifest only. Do not commit private transcripts, model weights, secrets, joblib files or raw output folders. Clear notebook outputs before pushing. Report actual metrics only after evaluation. Tag `v0.15.0` after completing the phase (do not claim clinical deployment).
