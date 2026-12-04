
<div align="center">

# ✚ MedSignal

### Dual-ASR Consensus Engine for Clinical Safety

**Every word. Every detail. Matters.**

An intelligent clinical speech verification framework integrating Deep Learning, Automatic Speech Recognition, Medical NLP, Knowledge Retrieval and Uncertainty-Aware Decision Making.

![Version](https://img.shields.io/badge/Version-0.14.2-00897B?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active_Development-2EA44F?style=for-the-badge)
![Research](https://img.shields.io/badge/Research-Clinical_AI-6A5ACD?style=for-the-badge)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![OpenAI](https://img.shields.io/badge/Whisper-412991?style=flat-square&logo=openai&logoColor=white)
![Meta](https://img.shields.io/badge/Wav2Vec_2.0-0467DF?style=flat-square&logo=meta&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

</div>

---

## Overview

MedSignal is an AI-powered clinical speech verification system designed to identify potentially dangerous transcription errors in medical conversations.

The system uses two independent deep learning-based Automatic Speech Recognition (ASR) models to generate transcripts from the same audio recording. It compares the generated transcripts, extracts important clinical information, identifies disagreements, retrieves medical terminology and produces a risk-aware consensus decision.

Unlike conventional speech-to-text applications that focus mainly on transcription accuracy, MedSignal focuses on the reliability of clinically important information, including medication names, dosages, symptoms, negations, treatment durations and frequencies.

The project combines speech recognition, natural language processing, medical knowledge retrieval, confidence estimation and human-in-the-loop verification into a unified research framework.

---

## Research Motivation

Automatic speech recognition is increasingly used in healthcare documentation. However, even a small transcription error can significantly change the meaning of clinical information.

For example:

| Original Information | Incorrect Transcription |
|---|---|
| Amoxicillin 500 mg | Amoxicillin 50 mg |
| No fever | Fever |
| Twice daily | Once daily |
| Five days | Fifteen days |
| Patient is allergic | Patient is not allergic |

Traditional Word Error Rate alone cannot fully represent the clinical importance of these errors.

MedSignal investigates how heterogeneous ASR models, clinical entity comparison, medical terminology retrieval and uncertainty-aware consensus can support safer clinical transcription workflows.

---

## Research Objectives

- Develop a dual-model speech recognition framework.
- Detect clinically significant transcription disagreements.
- Extract and compare medical entities from generated transcripts.
- Improve medical terminology recognition using RxNorm.
- Investigate pronunciation-aware medication retrieval.
- Develop a risk-aware consensus and abstention mechanism.
- Evaluate model confidence and uncertainty.
- Optimize inference latency, memory consumption and model storage.
- Compare online API-based retrieval with offline medical vocabulary retrieval.
- Develop an interactive clinical AI web application.
- Establish a foundation for future intelligent clinical transcription correction and automation.

---

## Core Features

| Feature | Description |
|---|---|
| Dual-ASR Engine | Independent transcription using Whisper and Wav2Vec 2.0 |
| Clinical Normalization | Standardization of numerical expressions, units and clinical text |
| Medical Entity Extraction | Identification of medication, dosage, symptoms and other clinical information |
| Medical Knowledge Retrieval | RxNorm-based terminology lookup |
| Phonetic Matching | Pronunciation-aware medication candidate retrieval |
| Indexed Search | Efficient character bigram-based vocabulary retrieval |
| Clinical Risk Scoring | Prioritization of clinically important disagreements |
| Confidence Estimation | Individual and joint ASR confidence proxies |
| Intelligent Consensus | Evidence-based draft selection and abstention |
| Model Quantization | Dynamic INT8 model compression experiments |
| Performance Profiling | Inference latency, memory and storage evaluation |
| Offline Processing | Local medical terminology database and caching |
| Unified Prediction | Audio-to-clinical-analysis pipeline |
| Web Application | Interactive medical analysis dashboard |
| Report Generation | Downloadable HTML and JSON reports |

---

## System Architecture

```mermaid
flowchart TD
    A[Clinical Audio Input] --> B[Audio Preprocessing]

    B --> C[Whisper Small]
    B --> D[Wav2Vec 2.0 Large]

    C --> E[Transcript A]
    D --> F[Transcript B]

    E --> G[Clinical Text Normalization]
    F --> G

    G --> H[Clinical Entity Extraction]

    H --> I[Clinical Entity Alignment]
    H --> J[Medical Terminology Retrieval]

    J --> K[RxNorm SQLite Database]
    K --> L[Indexed Search and Phonetic Matching]
    L --> M[LRU Cache]

    I --> N[Clinical Risk Assessment]
    M --> N

    C --> O[ASR Confidence Estimation]
    D --> O

    N --> P[Intelligent Consensus Engine]
    O --> P

    P --> Q{Consensus Decision}

    Q --> R[Draft for Review]
    Q --> S[Abstain and Escalate]

    R --> T[Human Clinical Verification]
    S --> T

    T --> U[MedSignal Dashboard]
    U --> V[HTML and JSON Reports]

    style C fill:#2563eb,color:#fff
    style D fill:#7c3aed,color:#fff
    style J fill:#0f766e,color:#fff
    style P fill:#0891b2,color:#fff
    style R fill:#15803d,color:#fff
    style S fill:#b91c1c,color:#fff
```

---

## Deep Learning Models

### Whisper

Whisper is a deep learning-based speech recognition model developed by OpenAI and introduced in 2022.

It uses a Transformer encoder-decoder architecture trained on approximately 680,000 hours of multilingual and multitask audio data.

Whisper converts audio into log-Mel spectrogram representations and generates text through an autoregressive decoder.

**Models evaluated:**

- Whisper Base.en
- Whisper Small.en

**Role in MedSignal:**

- Primary speech recognition.
- Clinical transcript generation.
- Segment-level confidence feature extraction.
- Baseline and optimized model comparison.

### Wav2Vec 2.0

Wav2Vec 2.0 is a self-supervised speech representation learning framework introduced by Facebook AI Research, now Meta AI, in 2020.

It uses a convolutional feature encoder and a Transformer-based contextual representation network to learn speech features directly from raw audio.

Fine-tuned Wav2Vec 2.0 speech recognition models use Connectionist Temporal Classification (CTC) to decode audio representations into text.

**Models evaluated:**

- facebook/wav2vec2-base-960h
- facebook/wav2vec2-large-960h-lv60-self

**Role in MedSignal:**

- Independent secondary transcription.
- Cross-model disagreement detection.
- CTC confidence and entropy estimation.
- FP32 and INT8 performance comparison.

### Why Two ASR Models?

Whisper and Wav2Vec 2.0 use different architectures, training strategies and decoding mechanisms.

Their differences provide complementary recognition evidence. Disagreements between their predictions are used to identify potentially unreliable clinical information.

Agreement between both models does not guarantee correctness, since correlated recognition errors remain possible.

---

## Medical Knowledge and API Integration

### RxNorm

RxNorm is a standardized medication terminology system maintained by the United States National Library of Medicine (NLM).

MedSignal uses RxNorm to retrieve and compare medication names against recognized medical terminology.

### Online API

The project evaluates the RxNorm REST API for online medication retrieval and approximate name matching.

The API benchmark is performed using fixed, non-patient medication queries.

### Offline Medical Terminology Engine

To reduce network dependency and improve retrieval efficiency, an offline terminology engine was implemented using:

- SQLite database.
- Character bigram inverted indexing.
- Character similarity.
- Pronunciation-aware matching.
- Top-K candidate ranking.
- Least Recently Used (LRU) caching.

The local vocabulary contains approximately 27,369 medication entries.

Medication candidates are generated as review suggestions rather than automatically replacing uncertain clinical information.

---

## Clinical Entity Extraction

The current clinical NLP pipeline identifies the following information using terminology dictionaries and rule-based extraction.

| Entity | Example |
|---|---|
| Medication | Amoxicillin |
| Dosage | 500 mg |
| Frequency | Twice daily |
| Duration | Five days |
| Symptom | Cough |
| Negation | No fever |
| Condition | Diabetes |
| Allergy | Penicillin allergy |
| Measurement | 120 mmHg |

The extracted entities are aligned and compared across both ASR transcripts.

Future versions will replace or supplement the existing rule-based extraction with trainable biomedical Transformer models.

---

## Mathematical Framework

### Word Error Rate

The transcription error rate is calculated as:

$$
WER = \frac{S+D+I}{N}
$$

Where:

- S — Substitutions.
- D — Deletions.
- I — Insertions.
- N — Number of reference words.

### Clinical Entity Agreement

The agreement between extracted entity occurrences is calculated using Dice overlap:

$$
A = \frac{2M}{N_W+N_V}
$$

Where:

- M — Matched clinical entity occurrences.
- N_W — Number of Whisper entities.
- N_V — Number of Wav2Vec entities.

Entity agreement is not a probability of clinical safety.

### Medication Candidate Ranking

The hybrid retrieval score combines character and phonetic similarity.

$$
S = 0.7S_{character}+0.3S_{phonetic}
$$

### Clinical Risk Score

The current risk engine uses the maximum applicable clinical alert weight.

$$
R = \max(w_1,w_2,\ldots,w_n)
$$

The resulting score represents rule-based alert priority rather than an estimated probability of patient harm.

### Confidence Fusion

Three confidence fusion methods are investigated.

**Minimum confidence:**

$$
C_{min}=\min(C_W,C_V)
$$

**Geometric mean:**

$$
C_{geo}=\sqrt{C_WC_V}
$$

**Entropy-aware confidence:**

$$
C_{entropy}=\min(C_W,C_V)(1-H_V)
$$

These confidence values are uncalibrated proxies.

### Real-Time Factor

$$
RTF=\frac{T_{inference}}{T_{audio}}
$$

An RTF below 1 indicates that inference finishes faster than the audio duration under the measured experimental conditions.

---

## Dataset

The current project uses a custom self-recorded clinical speech dataset.

| Parameter | Description |
|---|---|
| Dataset type | Custom experimental dataset |
| Audio source | Self-recorded clinical sentences |
| Number of speakers | 1 |
| Language | English |
| Development recordings | 5 |
| Annotated clinical entities | 12 |
| Recording type | Simulated clinical speech |
| Real patient recordings | Not used |

Additional demonstration recordings are used to investigate the unified prediction pipeline.

The current dataset supports preliminary development experiments. It is not sufficient to establish independent clinical accuracy or generalization across different speakers.

---

## Experimental Results

### ASR Model Performance

The following results were obtained from the development dataset.

| Model | WER ↓ | CER ↓ | Entity F1 ↑ |
|---|---:|---:|---:|
| Whisper Base | 17.50% | 9.88% | 81.82% |
| **Whisper Small** | **5.00%** | **4.07%** | **90.91%** |
| Wav2Vec Base | 22.50% | 13.37% | 73.68% |
| Wav2Vec Large | 12.50% | 8.72% | **90.91%** |

### Relative WER Improvement

| Model Comparison | Relative Reduction |
|---|---:|
| Whisper Base → Small | 71.43% |
| Wav2Vec Base → Large | 44.44% |

```mermaid
xychart-beta
    title "Normalized Word Error Rate (%)"
    x-axis ["Whisper Base", "Whisper Small", "Wav2Vec Base", "Wav2Vec Large"]
    y-axis "WER (%)" 0 --> 25
    bar [17.5, 5, 22.5, 12.5]
```

### Medical Terminology Retrieval

Representative results from the Phase 11 performance benchmark:

| Retrieval Method | Median Latency |
|---|---:|
| RxNorm API | 1,433.03 ms |
| Local Full Scan | 305.35 ms |
| Indexed Local Retrieval | 10.08 ms |
| Cache Miss | 10.00 ms |
| Cache Hit | 0.0005 ms |

**Key findings:**

- Approximately 142× faster indexed lookup compared with the online API in this benchmark.
- Approximately 99.3% reduction in median lookup latency.
- 100% Top-5 retrieval on six known-medication benchmark queries.
- Offline terminology database size of approximately 3.96 MiB.

The API latency depends on network conditions. Cache-hit latency measures the cached retrieval operation, not complete clinical analysis time.

### Model Compression

| Model | FP32 Size | INT8 Size | Reduction |
|---|---:|---:|---:|
| Wav2Vec Base | 360.16 MiB | 116.02 MiB | 67.79% |
| Wav2Vec Large | 1,203.56 MiB | 338.08 MiB | 71.91% |

Dynamic INT8 quantization significantly reduced the serialized model size.

However, the quantized configurations showed higher inference latency on the tested CPU backend.

This demonstrates an important trade-off between model storage, inference speed and runtime resource requirements.

### Confidence and Risk-Coverage Analysis

The project evaluates confidence fusion methods at multiple predefined thresholds.

The development experiments demonstrated that lowering confidence thresholds alone cannot resolve clinical disagreements.

Clinical safety overrides remain active during risk-coverage evaluation.

All results are preliminary development findings, not independent clinical validation.

---

## Clinical Consensus Decision

MedSignal generates two possible final decisions.

### DRAFT FOR REVIEW

An original transcript is selected as an unverified draft when the applicable confidence and disagreement checks are satisfied.

### ABSTAIN

The system identifies clinical disagreements, uncertainty or insufficient evidence and does not select a transcript.

Both outcomes require human verification.

### Example

| Information | Whisper | Wav2Vec |
|---|---|---|
| Medication | Amoxicillin | Amoxicillin |
| Dosage | 500 mg | 50 mg |

**Final Result:** Critical Disagreement

**Risk Score:** 95/100

**Decision:** ABSTAIN

**Recommended Action:** Review the original audio and resolve the dosage disagreement.

This is an illustrative example of the decision mechanism.

---

## MedSignal Web Application

The project includes a custom web application developed using Flask, HTML, CSS and JavaScript.

### Interface Features

- Modern medical-themed interface.
- Continuous decorative ECG animation.
- Drag-and-drop audio upload.
- WAV, MP3 and M4A input support.
- Audio playback.
- Dual-ASR transcript visualization.
- Clinical entity comparison.
- Medication candidate analysis.
- Confidence comparison charts.
- Clinical risk dashboard.
- Dynamic final result explanation.
- Downloadable HTML and JSON reports.
- Responsive interface.

The ECG animation is decorative and does not represent live patient measurements.

---

## Technology Stack

### Artificial Intelligence and Deep Learning

- OpenAI Whisper
- Wav2Vec 2.0
- PyTorch
- Hugging Face Transformers
- Transformer Architectures
- Connectionist Temporal Classification
- Dynamic INT8 Quantization

### Natural Language Processing

- Clinical Text Normalization
- Rule-Based Named Entity Recognition
- Sequence Alignment
- Character Similarity
- Phonetic Matching
- Medical Terminology Retrieval

### Data Science and Evaluation

- NumPy
- Pandas
- Matplotlib
- Statistical Evaluation
- Ablation Studies
- Confidence Analysis
- Risk-Coverage Analysis

### Backend and Frontend

- Python
- Flask
- HTML5
- CSS3
- JavaScript
- SQLite
- JSON
- REST API

### Development Tools

- Jupyter Notebook
- Google Colab
- Git
- GitHub
- FFmpeg

---

## Project Structure

```text
Dual-ASR/
│
├── notebooks/
│   ├── DUAL_ASR_Phase_1.ipynb
│   ├── DUAL_ASR_Phase_2.ipynb
│   ├── DUAL_ASR_Phase_3.ipynb
│   ├── DUAL_ASR_Phase_4.ipynb
│   ├── DUAL_ASR_Phase_5.ipynb
│   ├── DUAL_ASR_Phase_6.ipynb
│   ├── DUAL_ASR_Phase_7.ipynb
│   ├── DUAL_ASR_Phase_8.ipynb
│   ├── DUAL_ASR_Phase_9.ipynb
│   ├── DUAL_ASR_Phase_10.ipynb
│   ├── DUAL_ASR_Phase_11.ipynb
│   ├── DUAL_ASR_Phase_12.ipynb
│   └── DUAL_ASR_Phase_13.ipynb
│
├── phase14_web/
│   ├── app.py
│   ├── engine.py
│   ├── report_ui.py
│   ├── result_summary.py
│   ├── test_engine.py
│   ├── test_report.py
│   ├── test_result.py
│   ├── requirements-web.txt
│   ├── templates/
│   │   └── index.html
│   └── static/
│       ├── style.css
│       └── app.js
│
├── data/                  # Local, excluded from Git
├── results/               # Local, excluded from Git
├── models/                # Local model storage
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/VIKNESHRAJD/Dual-ASR-Consensus-Engine.git

cd Dual-ASR-Consensus-Engine
```

### 2. Create a Virtual Environment

Python 3.12 is recommended for the existing implementation.

```bash
python3.12 -m venv .venv

source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -r requirements.txt

python -m pip install -r phase14_web/requirements-web.txt
```

### 4. Install FFmpeg

For macOS:

```bash
brew install ffmpeg
```

For Ubuntu:

```bash
sudo apt install ffmpeg
```

### 5. Prepare the Models and Medical Database

Complete the required setup cells in the project notebooks to prepare the pretrained ASR models and local RxNorm database.

The inference engine requires these local resources, which are not included in the Git repository.

### 6. Launch the Application

```bash
python phase14_web/app.py
```

Open the application in your browser:

```text
http://127.0.0.1:5050
```

---

## Automated Testing

The project includes regression tests for the inference engine, report generation and final result interface.

```bash
python phase14_web/test_engine.py

python phase14_web/test_report.py

python phase14_web/test_result.py
```

The tests cover:

- Clinical disagreement detection.
- Dosage and negation preservation.
- Medication candidate retrieval.
- Confidence handling.
- Consensus decision logic.
- Original transcript preservation.
- HTML report generation.
- Input validation.
- Mandatory human verification.

---

## Development Progress — MedSignal 1.0

![Progress](https://img.shields.io/badge/Version_1-14_Phases_Implemented-2EA44F?style=for-the-badge)

| Phase | Implementation | Status |
|---:|---|:---:|
| 01 | Transcript Comparison Engine | ✅ |
| 02 | Dual-ASR Integration | ✅ |
| 03 | Clinical Audio Dataset Preparation | ✅ |
| 04 | Clinical Text Normalization | ✅ |
| 05 | Clinical Entity Extraction | ✅ |
| 06 | RxNorm and Medical Terminology Engine | ✅ |
| 07 | Clinical Risk Scoring | ✅ |
| 08 | Confidence Estimation | ✅ |
| 09 | Intelligent Consensus Engine | ✅ |
| 10 | Accuracy Optimization | ✅ |
| 11 | Mobile Performance Optimization | ✅ |
| 12 | Final Development Evaluation | ✅ |
| 13 | Unified Inference and Prediction Engine | ✅ |
| 14 | MedSignal Web Application | ✅ |

---

# MedSignal 2.0 — Future Research and Development

![Roadmap](https://img.shields.io/badge/MedSignal_2.0-Planned-7C3AED?style=for-the-badge)
![AI](https://img.shields.io/badge/Advanced_AI-Deep_Learning-2563EB?style=for-the-badge)
![Deployment](https://img.shields.io/badge/Deployment-Hybrid_Cloud-0891B2?style=for-the-badge)

The next version of MedSignal aims to extend the existing rule-based clinical verification framework into a hybrid deep learning and medical NLP system.

The future research will investigate intelligent transcript correction, automated clinical information extraction, learned consensus, calibrated uncertainty and secure cloud-based deployment.

## Phase 15 — Advanced Clinical NLP

- BioClinicalBERT integration.
- Transformer-based medical named entity recognition.
- Clinical negation detection.
- Temporal context extraction.
- Clinical relationship extraction.
- Semantic disagreement detection.
- Comparison against existing rule-based extraction.

## Phase 16 — Dataset Engineering

- Public medical speech datasets.
- Biomedical and clinical text datasets.
- Custom clinical audio collection.
- Medical entity annotation.
- Speaker diversity and accent variation.
- Dataset quality assessment.
- Independent training, validation and test splits.
- Data leakage prevention.

## Phase 17 — Cloud ASR Integration

- Online and offline speech recognition comparison.
- Cloud-based ASR APIs.
- Hybrid speech recognition.
- Adaptive model selection.
- Multi-model transcription comparison.
- Cloud inference latency and cost analysis.
- Privacy-aware API communication.

## Phase 18 — Medical Knowledge and RAG

- Advanced RxNorm integration.
- SNOMED CT terminology integration.
- Retrieval-Augmented Generation (RAG).
- Biomedical semantic search.
- Medical knowledge indexing.
- Context-aware terminology retrieval.
- Evidence-grounded clinical information verification.

## Phase 19 — LLM Correction Engine

- Context-aware transcript correction proposals.
- Large Language Model integration.
- Medical terminology disambiguation.
- Evidence-based candidate ranking.
- Structured clinical information extraction.
- Unsupported correction detection.
- Preservation of original transcription evidence.

## Phase 20 — Deep Learning Consensus Network

- Whisper and Wav2Vec embedding extraction.
- Clinical language model embeddings.
- Attention-based evidence fusion.
- Neural clinical error prediction.
- Trainable medication candidate ranking.
- Multitask learning.
- Risk-aware neural consensus.
- Comparison against the rule-based consensus baseline.

## Phase 21 — Uncertainty Calibration

- Learned confidence estimation.
- Temperature scaling.
- Probability calibration.
- Epistemic and aleatoric uncertainty investigation.
- Selective prediction.
- Risk-coverage optimization.
- Validated confidence thresholds.
- Uncertainty-aware model escalation.

## Phase 22 — Advanced Evaluation

- Independent dataset evaluation.
- Clinical entity error analysis.
- Model accuracy comparison.
- End-to-end ablation studies.
- Statistical significance analysis where appropriate.
- Inference latency evaluation.
- Computational resource analysis.
- Cloud API cost benchmarking.
- Robustness and generalization assessment.

## Phase 23 — Cloud Deployment

- FastAPI backend.
- Docker containerization.
- Cloud inference infrastructure.
- Authentication and authorization.
- Secure data storage.
- Encryption and access controls.
- API rate limiting.
- Monitoring and audit logging.
- Scalable deployment architecture.

## Phase 24 — Mobile and Clinical Integration

- Android application.
- iOS application.
- Hybrid cloud and offline processing.
- Mobile model optimization.
- Clinical documentation workflows.
- FHIR-based medical record integration.
- Electronic Health Record interoperability.
- Clinical review and approval workflows.

---

## Proposed MedSignal 2.0 Architecture

```mermaid
flowchart TD
    A[Clinical Audio] --> B[Intelligent Audio Preprocessing]

    B --> C[Whisper]
    B --> D[Wav2Vec 2.0]
    B --> E[Cloud ASR]

    C --> F[Multi-Model Speech Evidence]
    D --> F
    E --> F

    F --> G[Advanced Clinical NLP]

    G --> H[BioClinicalBERT]
    G --> I[Medical NER]
    G --> J[Negation and Relation Extraction]

    H --> K[Clinical Semantic Representations]
    I --> K
    J --> K

    L[RxNorm] --> M[Medical Knowledge and RAG]
    N[SNOMED CT] --> M

    K --> O[LLM Correction Engine]
    M --> O

    O --> P[Deep Learning Consensus Network]
    F --> P

    P --> Q[Learned Confidence and Calibration]

    Q --> R[Clinical Safety Validation]

    R --> S[Evidence-Supported Draft]
    R --> T[Unresolved Clinical Disagreement]

    S --> U[Clinical Review Workflow]
    T --> U

    U --> V[Web Application]
    U --> W[Mobile Application]
    U --> X[FHIR and EHR Integration]

    style G fill:#0f766e,color:#fff
    style O fill:#7c3aed,color:#fff
    style P fill:#2563eb,color:#fff
    style Q fill:#0891b2,color:#fff
    style R fill:#b45309,color:#fff
```

---

## Future Technology Stack

![BERT](https://img.shields.io/badge/BioClinicalBERT-NLP-7C3AED?style=for-the-badge)
![LLM](https://img.shields.io/badge/LLM-Reasoning-412991?style=for-the-badge)
![RAG](https://img.shields.io/badge/RAG-Medical_Knowledge-00897B?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Android](https://img.shields.io/badge/Android-3DDC84?style=for-the-badge&logo=android&logoColor=white)
![iOS](https://img.shields.io/badge/iOS-000000?style=for-the-badge&logo=apple&logoColor=white)
![FHIR](https://img.shields.io/badge/HL7-FHIR-E53935?style=for-the-badge)

| Domain | Proposed Technologies |
|---|---|
| Advanced NLP | BioClinicalBERT, BioBERT, BiomedBERT |
| Deep Learning | PyTorch, Transformers, Attention Networks |
| Generative AI | Large Language Models |
| Knowledge Retrieval | RAG, Semantic Search, Vector Databases |
| Medical Knowledge | RxNorm, SNOMED CT |
| Backend | FastAPI |
| Deployment | Docker, Cloud Infrastructure |
| Mobile | Android, iOS |
| Clinical Integration | HL7 FHIR |
| Security | Authentication, Encryption, Audit Logging |

---

## Research Contributions

The current project investigates the integration of:

- Heterogeneous dual-ASR clinical speech verification.
- Clinical entity-level disagreement detection.
- Risk-aware transcription consensus.
- Pronunciation-aware medication retrieval.
- Offline medical vocabulary optimization.
- Confidence-based selective prediction.
- Resource-aware speech recognition.
- Explainable clinical review interfaces.

Future research will investigate trainable neural evidence fusion, contextual medical NLP, knowledge-grounded correction and hybrid cloud deployment.

Research novelty and comparative performance will be established through further literature analysis and independent experimental evaluation.

---

## Research Limitations

- The current dataset contains a single speaker.
- Independent clinical validation remains pending.
- Existing clinical entity extraction is primarily rule-based.
- ASR confidence values are not yet calibrated probabilities.
- Both ASR models can produce correlated errors.
- Medical terminology retrieval does not establish clinical correctness.
- Physical smartphone performance has not yet been established.
- Production cloud deployment and clinical record integration are planned for future versions.

MedSignal is currently an academic research prototype and is not intended to replace professional clinical judgment.

---

## References

1. Radford et al. (2022). Robust Speech Recognition via Large-Scale Weak Supervision.

   https://arxiv.org/abs/2212.04356

2. Baevski et al. (2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations.

   https://arxiv.org/abs/2006.11477

3. Alsentzer et al. (2019). Publicly Available Clinical BERT Embeddings.

   https://arxiv.org/abs/1904.03323

4. OpenAI Whisper.

   https://github.com/openai/whisper

5. Hugging Face Wav2Vec 2.0.

   https://huggingface.co/docs/transformers/model_doc/wav2vec2

6. National Library of Medicine — RxNorm.

   https://www.nlm.nih.gov/research/umls/rxnorm/

7. RxNorm REST API.

   https://lhncbc.nlm.nih.gov/RxNav/APIs/RxNormAPIs.html

8. SNOMED International.

   https://www.snomed.org/

9. HL7 FHIR.

   https://hl7.org/fhir/

---

## Author

<div align="center">

### VIKNESHRAJ D

**M.Sc. Data Science | SASTRA University**

Artificial Intelligence · Deep Learning · Data Science · Medical AI

[![GitHub](https://img.shields.io/badge/GitHub-VIKNESHRAJD-181717?style=for-the-badge&logo=github)](https://github.com/VIKNESHRAJD)

</div>

---

<div align="center">

### MedSignal

**Speech Intelligence. Clinical Awareness. Intelligent Consensus.**

Built for research, driven by data, designed for safer clinical documentation.

![Version](https://img.shields.io/badge/Current_Version-0.14.2-00897B?style=flat-square)
![Future](https://img.shields.io/badge/Next-MedSignal_2.0-7C3AED?style=flat-square)

</div>
