# MedSignal — Phase 14 local web interface
Research prototype for approved synthetic English demonstrations only. Not a medical device or clinical decision tool. The interface adapts the reference video's glass frame, oversized type, teal atmosphere and animated entrance using local SVG/CSS rather than a copied video. No external UI assets.

From the existing project root, activate `.venv`, install `python -m pip install -r phase14_web/requirements-web.txt`, and run `python phase14_web/app.py`. Open http://127.0.0.1:5050. Use Explore sample report to see the illustrative UI before loading models. For real inference, choose an approved demo, confirm the checkbox and click Analyze. Requires Phase 13 dependencies, FFmpeg, cached Whisper small.en and Wav2Vec Large LV60, and `data/terminology/rxnorm.sqlite`. Engine assumes ~/DataScience/Dual-ASR. Run `python phase14_web/test_engine.py` for synthetic checks. Temporary uploaded audio is deleted after analysis; reports remain private in results/phase13. Do not publish the Flask development server or use real patient data. No production authentication or encryption at rest is provided.

## v0.14.1
Continuous decorative ECG animation (not patient monitoring) and standalone HTML report with entity agreement, confidence charts, rule risk, alerts and evidence. Entity agreement is multiset Dice overlap; N/A when neither model extracts any entity. Clinical safety probability is not established. Existing reports are unchanged; generate a new analysis to use the new HTML renderer.

## v0.14.2
Final Result card in live workspace and exported HTML, generated from existing engine evidence. No change to inference or decision rules. Run `python phase14_web/test_report.py` and `python phase14_web/test_result.py`. Regenerate reports to see the update.
