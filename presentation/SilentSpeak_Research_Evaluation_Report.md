# Comprehensive Evidence-Based Research & Competitive Evaluation Report: SilentSpeak

**Project Name:** SilentSpeak – Real-Time Multimodal Sign Language-to-Speech Translation & Accessibility Engine  
**Team:** Team 90 | GLA University, Mini-Project (CS AIML) — Vansh Gupta, Shatrudhan Pandey, Anshul Kumar Singh  
**Source Basis:** Project Synopsis (`SilentSpeak_Synopsis.docx`, v1.0, 10 Oct 2026), Implemented Repository (`ML-Project-1` v1.1.0), and External Market & Academic Research (2020–2026)  
**Epistemic Labeling Key:**
- **[Synopsis / Codebase Verified]** — Directly verified in `SilentSpeak_Synopsis.docx`, source code, or `artifacts/metrics/` in this repository.
- **[Research Evidence]** — Verified from WHO/government statistics, official product records, or peer-reviewed/arXiv papers.
- **[Critical Assessment]** — Unbiased analytical comparison separating genuine novelty from combinations of existing techniques.

---

## Project Baseline Summary (Extracted & Verified)

- **Project Name:** **SilentSpeak** — Real-Time Multimodal Sign Language, Alphabet & Lip-Cue Engine.
- **Problem Statement:** **[Synopsis Verified]** Deaf and speech-impaired individuals face severe communication barriers at hospitals, banks, courts, and public service desks because most staff do not understand sign language. Human interpreters are costly and scarce, cloud-based vision APIs introduce network latency and raise medical/financial privacy risks, and existing translation prototypes struggle with fast hand motions, facial/mouth cues, continuous transitions, and varied lighting on consumer hardware.
- **Our Proposed Solution / Model:** **[Synopsis / Codebase Verified]** A 100% offline, CPU-only Windows desktop assistive engine that captures webcam video strictly in memory, extracts MediaPipe Holistic hand/pose/lip landmarks, combines **four multimodal recognition streams** (36-class dynamic ISL word/phrase Residual Dilated 1D-CNN, 26-class static A–Z MobileNetV3-Small fingerspelling, 7-class MediaPipe prebuilt zero-shot gestures, and a 40-landmark lip-cue multimodal fusion stream), applies temporal smoothing and situation-aware bilingual (`English` / `Hindi`) phrase mapping (`General`, `Hospital`, `Bank`), and speaks output asynchronously via offline TTS—backed by a WCAG-aligned PyQt6 interface, an offline 64-entry Sign Directory, and a PIN-protected Admin collector with `.npy`-only custom gesture hot-reloading.
- **Technology Stack:**
  - *Synopsis v1.0 Baseline:* Python 3.10+, OpenCV, MediaPipe Holistic, NumPy, scikit-learn, TensorFlow/TFLite (LSTM / 1D-CNN), `pyttsx3` / Piper TTS, PyQt/Streamlit, local SQLite.
  - *Implemented Production Stack (v1.1.0):* **Python 3.14**, **OpenCV** (`CAP_DSHOW`), **MediaPipe Tasks** (`HolisticLandmarker` + `GestureRecognizer`), **PyTorch + torchvision** (`MobileNetV3-Small`, `ResidualTCNClassifier`, `CNNBiGRUClassifier`, `BiLSTMClassifier`), **ONNX + ONNX Runtime (CPUExecutionProvider)**, **NumPy**, **scikit-learn**, **PyQt6**, **Windows SAPI5 + `pyttsx3`** (threaded offline TTS), **SQLite** (6-table ER schema, logging off by default), **PBKDF2-SHA256** admin auth, **pytest** + **flake8** + GitHub Actions CI.

---

## 1. Understanding the Actual Problem

### 1.1 Detailed Problem Breakdown
Daily civic interactions—explaining symptoms at a hospital OPD desk, verifying identity or requesting assistance at a bank counter, or asking directions at a public kiosk—depend heavily on spoken communication. When a Deaf or hard-of-hearing (DHH) Indian Sign Language (ISL) signer interacts with a hearing clerk who has zero sign-language training, communication collapses into slow handwritten notes, guesswork, or complete dependency on an accompanying family member.

### 1.2 Root Causes
1. **Linguistic Asymmetry:** Sign languages such as ISL are independent visual-spatial languages with distinct syntax, 3D hand trajectories, and non-manual markers (facial expressions, mouthing, head posture)—not word-for-word translations of spoken English or Hindi.
2. **Extreme Shortage of Human Interpreters:** **[Research Evidence]** India has an acute institutional deficit in certified ISL interpreters relative to population need, making on-demand interpretation unavailable in almost all clinics, banks, and local government offices.
3. **Hardware, Cost, and Privacy Barriers in Existing Tech:** Commercial sign-recognition workstations historically required multi-camera arrays or specialized hardware costing thousands of dollars, while cloud-based AI pipelines require continuous broadband and upload sensitive patient/banking video to remote servers.
4. **Data & Regional Diversity Scarcity:** Compared to English speech or American Sign Language (ASL), public dynamic ISL datasets with multi-signer diversity and domain-specific public-desk vocabulary remain relatively small.

### 1.3 Who Faces This Problem & Real-World Impact
- **Primary Affected Group:** Deaf and speech-impaired citizens (e.g., *Persona "Riya"* and *"Aman"* in the SilentSpeak Synopsis) seeking independent, dignified access to healthcare, banking, education, and legal services.
- **Secondary Affected Group:** Front-desk staff (*Persona "Mr. Sharma"*—doctors, nurses, bank tellers, receptionists) who want to understand visitors accurately and rapidly without specialized training.
- **Real-World Impact:** Delayed medical triage, miscommunication of symptoms or pain, loss of financial privacy when forced to share banking needs through third parties, and systemic exclusion from public services.

### 1.4 Statistics & Research Evidence
- **Global Burden (WHO):** **[Research Evidence]** According to the World Health Organization (WHO) Deafness and Hearing Loss fact sheet, **over 1.5 billion people** globally live with some degree of hearing loss, and **430 million people** (over 5% of the world's population, including 34 million children) require rehabilitation for **disabling hearing loss** (>35 dB in the better ear). WHO projects disabling hearing loss will exceed **700 million people by 2050** (1 in 10 people), with nearly **80%** living in low- and middle-income countries.
- **India Burden & Interpreter Gap:** **[Research Evidence]** WHO estimates **over 63 million people in India** (~6% of the population) experience significant auditory impairment (with broader assessments reaching ~70 million). Meanwhile, while the 2011 Census of India recorded ~1.2–1.3 million self-reported hearing-disabled citizens (an undercount attributed to stigma and narrow definitions), active certified human infrastructure stands at **only an estimated 250 to 350 certified ISL interpreters nationwide**—an unsustainable ratio of one interpreter per hundreds of thousands of deaf citizens.

### 1.5 Core Technical & Deployment Challenges
- Capturing fast dynamic gestures and coarticulation without motion blur on standard 30 FPS laptop webcams.
- Handling **signer variation** (hand size, height, camera distance, signing speed) and **environmental variation** (dim hospital corridors, backlighting).
- Preserving real-time responsiveness (**<= 300 ms** end-to-end latency on CPU-only desktops) without GPU acceleration.
- Preventing false-positive triggers during idle hand movements or transitions.
- Ensuring strict **privacy-by-design** (zero stored video, zero outbound data leaks) in sensitive hospital and banking settings.

---

## 2. Research on Existing Solutions

### 2.1 Commercial Products & Platforms

| Solution & Developer | How It Works & Tech / Algorithms | Main Features & Capabilities | Advantages | Disadvantages & Limitations | Target Users & Market Status |
|---|---|---|---|---|---|
| **SignAll** *(SignAll Technologies Zrt.)* | **[Research Evidence]** Multi-camera computer vision workstation tracking handshape, posture, and facial non-manual markers; evolved from early sensor gloves to camera arrays + proprietary AI/NLP translation. | ASL-to-text/speech translation kiosks (*SignAll Lab*), live bidirectional desk workflows with speech-to-text for the hearing partner. | High recognition stability in controlled multi-angle environments; accounts for non-manual cues. | Very high cost (**$1,300 to $5,000+** per workstation); stationary hardware footprint; ASL-focused; **[Research Evidence]** SignAll Technologies Zrt. entered **liquidation (`végelszámolás alatt`)** with zero reported revenue/headcount in recent registry filings. | Enterprises, universities, public counters *(now defunct/liquidating)*. |
| **Signapse** *(Signapse AI)* | **[Research Evidence]** Generative AI / photorealistic video synthesis converting text and spoken announcements into sign language videos. | Real-time **Text/Speech-to-BSL, ASL, and DGS** announcements deployed in UK rail stations, airports, and digital platforms. | Active, commercially expanding; solves public-announcement accessibility at scale without avatars looking robotic. | **Reverse direction only** (Hearing $\rightarrow$ Deaf). Does **not** read a deaf visitor's camera signs and speak them to a clerk. | Rail/transport operators, airports, enterprise comms *(Active)*. |
| **Hand Talk** *(Hand Talk Inc.)* | **[Research Evidence]** NLP + 3D avatar animation ("Hugo") translating written text/websites or speech into LIBRAS / ASL. | Mobile app and enterprise web accessibility plugin translating text/voice into animated sign language. | Freemium consumer access; easy website compliance integration. | **One-directional** (Text/Speech $\rightarrow$ Sign); avatars can lose subtle facial/emotional nuance; does not translate live signing into voice. | Deaf learners, websites, digital portals *(Active)*. |
| **Ava** *(Ava Inc.)* | **[Research Evidence]** Cloud/mobile Automatic Speech Recognition (ASR) + optional human scribe captions over mic/meeting audio. | Real-time multi-speaker speech-to-text transcription for in-person rooms, classrooms, Zoom/Teams/Meet. | Fast, accurate in quiet audio setups; cross-platform. | **Speech-to-Text only**—helps deaf users read spoken words but gives no sign-to-speech voice; accuracy drops in noisy rooms; unlimited host tiers cost **~$29+/month**. | Deaf/HoH students & professionals *(Active)*. |
| **Google Live Transcribe** *(Google)* | **[Research Evidence]** On-device / cloud ASR converting environmental speech to large live captions (with downloadable offline language packs). | Free Android live captioning, sound notifications, up to 3-day local transcript history. | Free, widely accessible, supports offline language packs for basic STT. | Primarily **Speech-to-Text** (not an ISL sign-to-speech translator); sensitive to ambient noise and overlapping speech without external mics. | Android DHH users *(Active)*. |

### 2.2 Existing AI/ML Models & Research Methodologies

1. **RGB / 3D-CNN & Spatio-Temporal Video Models (e.g., I3D, Video Transformers on WLASL / INCLUDE):**
   - *How it works:* Feeds raw RGB video clips (e.g., `224x224` frames) into 3D convolutional backbones (I3D) or Vision/Video Transformers to learn spatial + temporal features end-to-end.
   - *Advantages:* Captures fine appearance, clothing, and facial texture directly from pixels without depending on a separate pose detector.
   - *Disadvantages & Performance Limits:* Computationally heavy (typically requires GPUs for real-time inference), sensitive to background clutter/lighting/skin tone, and prone to overfitting to recording studios in small datasets.
2. **Skeleton / Landmark-Based Sequence Models (MediaPipe + LSTM / BiGRU / 1D-CNN / TCN):**
   - *How it works:* **[Research Evidence]** Recent 2024–2026 ISL papers extract 21-point hand and upper-body pose landmarks via MediaPipe, normalize coordinates, and classify sequences using MLPs, LSTMs, or Temporal Convolutional Networks (TCNs / 1D-CNNs).
   - *Advantages:* Compact model footprints (~11–20 MB), background invariance, and CPU-friendly inference (<150 ms in web/desktop setups; **94%–98.3%** reported on constrained alphabets/small custom subsets).
   - *Disadvantages:* Completely dependent on MediaPipe landmark detection quality; struggles when fast motion causes blur or when hands occlude each other/the face.
3. **Hybrid Appearance + Landmark Models (MobileNetV2/V3 + Sequence/Pose):**
   - *How it works:* **[Research Evidence]** Uses lightweight NAS-optimized CNNs like MobileNetV3 on cropped hand ROIs for static alphabets/handshapes (where 2D visual occlusion makes pure 3D coordinates ambiguous) alongside pose trajectories.
   - *Advantages:* High static fingerspelling accuracy on CPU/mobile hardware.
   - *Disadvantages:* Static image classifiers alone cannot model dynamic multi-frame signs.
4. **Continuous Sign Language Recognition (CSLR) & Sign-to-Text NLP Benchmarks:**
   - *How it works:* Uses CTC loss, Transformers, or LLM alignment (e.g., *iSign*, ACL Findings 2024) to translate continuous unsegmented signing streams into natural sentences.
   - *Advantages:* Bridges glosses and full grammar.
   - *Disadvantages:* Requires massive paired video-sentence corpora (e.g., iSign's 118K pairs) and substantial GPU compute, making low-resource domain customization on a clinic laptop difficult.

### 2.3 Open-Source Projects & Public Benchmark Datasets
- **INCLUDE Dataset (IIT Madras / AI4Bharat, ACM MM 2020):** **[Research Evidence]** 4,287 videos (>0.27M frames) across **263 ISL word signs** in 15 categories (plus INCLUDE-50 subset)—one of the primary public benchmarks for word-level ISL.
- **WLASL Dataset (ANU / ACRV, WACV 2020):** **[Research Evidence]** ~2,000 ASL words across >100 signers; benchmark for I3D and Pose-TGCN architectures.
- **iSign Benchmark (ACL Findings 2024):** **[Research Evidence]** >118,000 ISL-English video-sentence/phrase pairs standardizing SignVideo2Text and Text2Pose tasks.
- **GitHub Open-Source Prototypes (`mediapipe-sign-language`, `indian-sign-language-recognition`):** Typically Jupyter/Flask/OpenCV demos training a simple LSTM or Random Forest on raw unnormalized MediaPipe coordinates for 5–26 signs. They generally lack temporal hysteresis/cooldown, domain phrase composition, bilingual offline TTS, accessibility UI, or custom hot-reload pipelines.

### 2.4 Traditional & Manual Approaches
- **Human ISL Interpreters:** Highest linguistic fidelity (handles full ISL grammar, idioms, and emotional nuance), but expensive per hour, requires advance scheduling, and virtually absent at urgent hospital/bank counters due to the ~250–350 interpreter bottleneck in India.
- **Pen-and-Paper / Phone Typing:** Zero setup cost, but excludes signers with lower written literacy in English/Hindi, slows down emergency triage, and strips natural facial/gestural expressiveness.

---

## 3. Critical Limitations of Existing Solutions

Evidence from literature (2024–2026), clinical/public accessibility studies, and commercial deployments highlights six concrete, verified limitations:

1. **Directionality Mismatch in Commercial Software:** Leading active accessibility apps (Signapse, Hand Talk, Ava, Live Transcribe) predominantly assist *Hearing $\rightarrow$ Deaf* communication (generating sign videos/avatars or captioning speech), leaving the *Deaf $\rightarrow$ Hearing* counter interaction unsolved unless an expensive hardware kiosk is installed.
2. **Hardware Cost & Commercial Viability Collapse:** Multi-camera hardware setups like SignAll ($1,300–$5,000+) proved cost-prohibitive for everyday clinics, schools, and bank branches—evidenced by SignAll entering liquidation while pure-software tools survived.
3. **Cloud Dependency, Latency & Medical/Banking Privacy Violations:** Cloud APIs and SaaS captioning platforms require reliable internet and transmit audio/video streams off-premise—unacceptable under hospital patient confidentiality and banking KYC/financial desk policies.
4. **Non-Manual Markers (NMMs) & Lip-Cue Neglect in Lightweight Models:** **[Research Evidence]** 2024–2026 CSLR surveys confirm that lightweight MediaPipe-based models frequently drop facial/mouth cues to save compute, losing critical grammatical emphasis, negation, or visual articulation cues.
5. **Lighting, Motion Blur & Occlusion Fragility:** **[Research Evidence]** Standard 30 FPS consumer webcams suffer motion blur during rapid signs and landmark jitter under harsh backlighting or hand-over-hand/hand-over-face occlusion.
6. **Poor Signer-Independent Generalization & Static Rigidity:** Models trained on raw pixel/unnormalized coordinates overfit to specific signers' proportions and camera distances; conversely, open-source static A–Z classifiers cannot handle dynamic words, and dynamic word classifiers cannot spell unseen proper nouns (names, account IDs).

---

## 4. Research Gap Analysis

Comparing market products against academic literature reveals where the field has already succeeded versus where genuine gaps remain:

### Already Solved (Not Claimed as Gaps)
- Single-modality isolated landmark extraction using MediaPipe Holistic/Hands.
- High-accuracy static alphabet recognition on clean hand crops using MobileNets.
- Speech-to-text live captioning (Google Live Transcribe, Ava) and text-to-sign broadcast announcements (Signapse).

### Genuine Unresolved Gaps
1. **Unified Multi-Stream CPU-Only Desk Translator (Words + Fingerspelling + Zero-Shot + Lip Cues):** Almost all open-source and academic prototypes build *one* isolated classifier (either A–Z images *or* dynamic words). At a real bank or hospital desk, a deaf visitor needs **dynamic words** (*Hello, Hospital, Help*), **A–Z fingerspelling** (to spell their name or account code), **instant universal gestures** (emergency fist, thumbs up/down), and **lip articulation cues** working seamlessly together on an ordinary CPU laptop.
2. **Anatomically Invariant + Velocity-Augmented Lightweight Sequence Modeling:** Many lightweight MediaPipe repos feed raw `(x, y, z)` frame coordinates directly into LSTMs, failing when a user stands 0.7 m vs. 1.6 m from the desk camera. Pairing shoulder-midpoint/width + wrist-relative palm-scale normalization with low-latency dilated 1D-CNNs (TCNs) directly targets signer-distance invariance and sub-millisecond CPU inference.
3. **Domain-Grounded, Bilingual Output with Zero-Cloud Privacy:** Existing academic models output raw class tokens (e.g., `"Hospital"`, `"Closed_Fist"`) rather than contextually appropriate spoken sentences tailored to `Hospital` vs. `Bank` vs. `General` in both English and Hindi, verified to make zero outbound network calls and persist zero video frames.
4. **Zero-Restart Institutional Extensibility:** Hospitals and banks need local vocabularies (e.g., *Pain, ICU, Passbook*) without waiting on ML engineers. Very few offline sign tools bundle a PIN-protected, landmark-only (`.npy`) sample collector with one-click ONNX retraining and live hot-reload.

*Is recent research addressing this?* **[Research Evidence]** Recent 2024–2026 benchmarks like *iSign* (ACL 2024) and canonical-view CSLR papers address large-scale continuous ISL and signer-independence using heavy Transformer/NLP models, whereas practical, privacy-verified, multi-stream **CPU-only edge deployment for Indian public service desks** remains largely unaddressed in turnkey software.

---

## 5. Detailed Analysis of Our Proposed Model (SilentSpeak)

### 5.1 Layered Architecture & Working Process
SilentSpeak uses a 5-layer local pipeline (`main.py` + `silentspeak/`):
1. **Input Layer (`capture.py`):** Captures `640x480` (configurable to `720p`), 30 FPS webcam frames strictly in memory using OpenCV (`CAP_DSHOW` + `BUFFERSIZE=1` + 5-frame warmup + horizontal mirror + 5 s/3 s watchdog with 3 auto-reconnects).
2. **Perception Layer (`landmarks.py`):** Applies square aspect-ratio padding (`pad_to_square_rgb`) and runs MediaPipe `HolisticLandmarker` (`holistic_landmarker.task`) to extract **153 raw spatial floats/frame** (9 upper-body pose landmarks = 27, 21 left-hand = 63, 21 right-hand = 63) plus 11 face subset landmarks and 40 lip landmarks.
3. **Intelligence & Feature Engineering Layer (`features.py`, `model.py`, `alphabet.py`, `lip_reader.py`, `prebuilt_gestures.py`, `postprocess.py`):**
   - **454-Dim Kinematic Engineering:** Transforms 153 raw coordinates into shoulder-midpoint/width normalized coordinates, wrist-relative palm-scaled hand coordinates, fingertip-to-wrist & hand-to-body geometric distances, inter-hand vectors, presence flags, and clipped (`[-5, 5]`) inter-frame velocities.
   - **Stream 1 — Dynamic ISL Words (`silentspeak.onnx`):** Evaluates a 30-frame window via **Residual Dilated 1D-CNN (`ResidualTCNClassifier`, dilations 1, 2, 4)** exported atomically to ONNX CPU. *(Architecture comparison scripts also benchmark `CNNBiGRUClassifier` and `BiLSTMClassifier`).* **Verified Performance:** **91.22%** Top-1 Test Accuracy, **88.89%** Balanced Accuracy, **88.00%** Macro F1 across **36 ISL classes** (757 source videos, 148 test samples), running in **0.35 ms mean** (**0.46 ms p95**) on ONNX CPU.
   - **Stream 2 — Static A–Z Fingerspelling (`silentspeak_alphabet.onnx`):** Crops square padded hand ROIs (`128x128`) and classifies 26 ISL letters using fine-tuned **MobileNetV3-Small**. **Verified Performance:** **99.97%** Top-1 Accuracy and Macro F1 across 2,877 validation images (14,347 total), at **0.498 ms/image** on ONNX CPU, smoothed via `FingerspellingBuilder`.
   - **Stream 3 — Prebuilt Zero-Shot Gestures (`gesture_recognizer.task`):** MediaPipe `GestureRecognizer` gives instant zero-shot detection of 7 universal gestures (`Thumb_Up`, `Thumb_Down`, `Open_Palm`, `Closed_Fist`, `Victory`, `Pointing_Up`, `ILoveYou`).
   - **Stream 4 — Lip-Cue Multimodal Stream (`lip_reader.py` + `silentspeak_lipcue.onnx`):** Extracts 24-dim normalized lip features across a 15-frame window (Mouth Aspect Ratio, lip width, motion energy; classes `Neutral_Closed`, `Speaking_Emphasis`, `Open_Vowel`) and applies `fuse_multimodal_confidence` (`+0.04` boost in Hybrid mode when lip articulation aligns with signing).
   - **Temporal Post-Processing (`TemporalSmoother`):** Enforces confidence + margin gating, sliding majority vote (4/7 frames), 15-frame cooldown debounce, and idle hand-drop latch clearing.
4. **Context & Output Layer (`sentence_builder.py`, `tts.py`, `ui.py`, `settings_page.py`, `sign_directory.py`):**
   - Maps tokens via `data/vocabulary.json` (**40 gestures + 6 multi-sign compositions** like `I+Hospital`, `we+Bank`) into `General`, `Hospital`, and `Bank` phrases in **English or Hindi**.
   - Speaks asynchronously on a dedicated background thread (`OfflineTTS`: Windows SAPI5 with `pyttsx3` fallback, 2.5 s deduplication).
   - PyQt6 accessible desktop UI (`1280x720` no-scroll live layout, Dark/Light/System OS-synced themes, 80–200% text scaling, keyboard shortcuts, 3-step onboarding, and a **64-entry offline Sign Directory**).
5. **Storage, Privacy & Extensibility Layer (`database.py`, `collector.py`, `admin_auth.py`, `verify_privacy.py`):**
   - Local 6-table SQLite ER database (`enable_logging: false` by default).
   - PBKDF2-SHA256 (120,000 iterations + 16-byte salt) PIN-protected Admin panel to record `.npy`-only landmark bursts (`(30, 153)`) and trigger **Retrain & Hot-Reload** without restarting.
   - `scripts/verify_privacy.py` performs static AST verification confirming **0 network imports** and **0 `cv2.VideoWriter`/`imwrite` calls** in `silentspeak/`.

### 5.2 Honest Novelty & Differentiation Audit
**[Critical Assessment]** To ensure academic integrity, SilentSpeak's contributions are classified rigorously without overclaiming:

- **Improvements / Combinations of Existing Techniques (Not Invented from Scratch):**
  - *MediaPipe Holistic + Deep Sequence Classification:* Well-established paradigm in 2024–2026 literature; SilentSpeak improves upon naive implementations via square-padding ROI preservation, 454-dim anatomical+velocity normalization, and switching from slower LSTM prototypes to a **0.35 ms Residual Dilated 1D-CNN (TCN)** in ONNX Runtime.
  - *MobileNetV3-Small A–Z Classifier:* Standard pretrained backbone fine-tuned on ISL hand crops (`99.97%` val accuracy), integrated cleanly alongside dynamic words rather than standing alone.
  - *Offline TTS & PyQt6 GUI:* Uses standard Windows SAPI5/`pyttsx3` and PyQt6, engineered thoughtfully with non-blocking worker threads, OS theme detection, and WCAG text scaling.
- **Genuinely Distinctive System-Level Contributions:**
  1. **Unified 4-Stream CPU Multimodal Architecture for Public Desks:** Combining dynamic 36-class ISL words, 26-class A–Z fingerspelling, 7 zero-shot emergency/confirmation gestures, and 40-landmark lip-cue confidence fusion in a single **sub-millisecond ONNX CPU** application.
  2. **Situation-Aware Bilingual Phrase Engine (`General` / `Hospital` / `Bank` in EN/HI):** Transforming bare gesture labels (e.g., `Closed_Fist` or `Hello`) into actionable, context-specific sentences at service counters without cloud LLMs.
  3. **Verifiable Privacy-by-Design + Zero-Restart Custom Hot-Reload:** Combining AST-enforced zero-network/zero-video-storage guarantees with a salted-PIN Admin workflow that captures anonymous `.npy` landmarks and hot-reloads an updated ONNX model live.
- **Honest Current Limitations (Acknowledge Openly in Viva/Reports):**
  - Dynamic word vocabulary is currently **36 trained classes** (with 40 vocabulary mappings + 7 prebuilt gestures + 26 letters), not unrestricted continuous ISL grammar.
  - Some minority classes with small test support (e.g., `you (plural)` with 3 test samples in `evaluation_report.txt`) still exhibit 0% test recall and need expanded multi-signer data.
  - Supports **one active signer** in front of the camera at a time (`0.5–2.0 m`, decent lighting), and full continuous lip-reading requires external licensed LRW/LRS2/LRS3 datasets (~50–300 GB) beyond the current 3-state lip-cue model.

---

## 6. Quick Comparative Summary: Existing Approaches vs. SilentSpeak

| Evaluation Dimension | Human Interpreters | SignAll *(Liquidating)* | Signapse / Hand Talk | Ava / Live Transcribe | Open-Source MediaPipe Demos | **SilentSpeak (Ours)** |
|---|---|---|---|---|---|---|
| **Translation Direction** | Bidirectional | Sign $\rightarrow$ Text/Speech | **Text/Speech $\rightarrow$ Sign only** | **Speech $\rightarrow$ Text only** | Sign $\rightarrow$ Label | **Sign + Lip + A–Z $\rightarrow$ Contextual Text & Speech** |
| **Hardware Requirement** | N/A | Multi-camera kiosk ($1.3k–$5k+) | Cloud / Web / Display | Smartphone / Mic | Laptop Webcam | **Standard Laptop Webcam (CPU-only)** |
| **Offline & Privacy** | Human confidentiality | Local/Enterprise | Cloud APIs | Cloud (Live Transcribe has offline STT) | Usually local, unverified | **100% Offline; AST-verified 0 network & 0 video writes** |
| **Dynamic + A–Z + Lip** | Full language | Multi-camera ASL | Avatar/Video output | Audio only | Usually single-mode only | **All 4 streams unified** |
| **Domain Context (EN/HI)** | Full context | General ASL | Custom enterprise | Raw transcript | Raw class label | **Hospital / Bank / General (English & Hindi)** |
| **Custom Sign Expansion** | Training required | Vendor dependent | Vendor dependent | Custom vocab | Manual code edits | **PIN-protected `.npy` collector + 1-click ONNX Hot-Reload** |

---

## 7. Verified Sources & Citations

1. **World Health Organization (WHO) — *Deafness and Hearing Loss Fact Sheet*:** Over 1.5 billion globally with hearing loss; 430 million (>5%) requiring rehabilitation for disabling hearing loss; >700 million projected by 2050; ~80% in LMICs: [WHO Fact Sheet](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQE2lvPBkfkODSOtYeogSSkxXYNUDF9RhDuoMfjj6C19P7-d1_r9VUdAxwbjB0BEgfU1KS9TQ_nr9NM7VEYYkERBd9WAMyVpH-G0InA8QPLZJmZ3CkTcbVYD4T3dYIkTsKYNrwlyGAXQOpb2nLm-yr4idjbtKXUPyVzETuQr1oEjfQ==).
2. **India Hearing Loss & ISL Interpreter Shortage Evidence:** WHO India >63 million affected (~6%) vs. Census 2011 self-reported baseline and **~250–350 certified ISL interpreters** nationwide; ISLRTC / RCI training expansion: [Medical & Public Health Overview (`nmji.in`)](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEEdptv6YZrx2JWM_f3OGCJDFa03WpAEzuuv50pcdz9-oQrZ7CJ92PiBOrfOhpvwD2-XTLXw4JoA5LoAMdrzkM0RiN-xSgQ6DmqNWqLoywQ_MvQoDysfRUfh-c_p8pvkj-Bme4VTEcwvAx7), [Interpreter Shortage Data (`icact.org`)](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHCIJPMf0Z-WRVl4wq9uT2kclgmgB4oh5fDCVbj7IJg7aQ4dX-4rgsBFt3XJ13cOwuJBhcOHhVvqTIhWm6Ehxt5QltgoeO1UAfLIUliF5B3IP5ztcvorGZhYnweywWFIhP7F_SxIzX-TqJzfJN5NC8FY8XOldI=), and [PIB Government Release (`pib.gov.in`)](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHr9Zc27umb2jS2allmEY1vURw-P_H7tza8y8KqjVztBH5bm-fXFtw0jmXgQkq0hH2ZmFx7EiEZE-eZiMLVvj2lh2EK6PYLxCbW5UH5c3ER7dxYKWIBmR6o2h_PGjd8HW2Z0LI9EHLKrt9Ff97tN7Qsun7Pl5rN4dymOnui3179-QT6ag==).
3. **Commercial Competitors & Market Status (2024–2026):**
   - **SignAll Cost & Hardware Setup ($1,300–$5,000+):** [3 Seas Europe](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQG7ps9_WgvfzpZGtzThbnOgiDwzP2Azcy7L-v8gBJpwwRdvhN7aUFk9KMNiKCEbS4w7aSGq06oqvID_ADWfCrRUouVQ4J1NwQ6WHVUjsLh5MCt-DqChcrLjpMyITE_ErEYIjQdN_aFcExzdND4nnQ==) and **SignAll Liquidation Registry Status (`ceginformacio.hu`)**: [SignAll Technologies Zrt. Registry](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQE3d3bDakqoPKCh4ATlO82kxjcd1dc7HiU_EOnidpkxbcb1Cz0y0lAVkwPDNpV6sWFzbN0eH6m7-1EqVXoOmViRNXC_0KR6Y_KF69Wy1re9e5S5_WWXa04PNURCgyoA87TAdg==).
   - **Signapse (Active BSL/ASL/DGS Public Transport Deployments):** [Signapse](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHBmN933Om2kG5w4kEjMxtXyfjU8WsKMvQj5CzSmlwHcu-SyWG4OmEe2WGwQP45IL3TmYsel1pd39m99urk4K8qRS7S9RA6nuL4KgSd_QE=) and [Zero Project](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQH_C3jJB6RyrE1oe-RtWGNhHTuIJhJVtxeSGq_cP9Bdn3w9nHZ62ShXMjRctjL6kLewKHnJe4PTzoXP7Gyk4T3QuzK69D6sxlnwdZKZJmYK1zUJ3ye4sTYhe42UBtjFWbyKpaw9ey3yR46Tf4H4Wk2Mwd59aM0drm0ov9kudX88).
   - **Ava & Google Live Transcribe:** [Ava Official](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQH6hPwHvnNkkQ1CrhcA2RQ2Tbbz772BWEqmDJVoFaEll7-GtS6AZiCO5XepMV5Zwsh1A2Df7QwKRi7myIvXA8mBYIquj7zjz7P-oK11Yf35Pg==), [Google Live Transcribe Support](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEKsGAn-YXoYvTg5Ip_HrPPgeGrFeBOlTI67UZo2gP3AiYkW0a9x_jK8i8mzEnsWgHhWdLAHX_91BFHu7WkMdc1Z57h9vCxVzNGVsM8FGZXv8RckLiP46mA9hg7LAf8WdGncc45P3zD1AtifFkPM4LrooU55uzfxq0WQZAwEHa49CbAA14thcX35QNDoPmPNRdc0otMngH2g0UShkjlwJWD8-iwerxpcgc=), and [Offline Mode Coverage (`9to5google.com`)](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEa9qKUxQFrOH1-LaNcwpCvT1DPDl54h3Dl7nj3K0HFK1YxHTvobOwG0xA35IPsej7Gulhty0AKqPuHC45Z3g3658xtEkCt31STm9nYyOydzdvFngPHcuy63gAu9Ef5mAv2KAdF7j9t2q_hGKbtgAJc-pu07Wv9Xi0Zf8syEJe5a_T_cEap575va81Rd71Z).
4. **Benchmark Datasets & Academic Literature (2020–2026):**
   - **INCLUDE Dataset** (Sridhar et al., IIT Madras / AI4Bharat, ACM MM 2020): [INCLUDE Paper](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGjIGzRXvaNnqAFeN_SkPTbq3JrpVNqyiqFR3NDz2qYWpEzzNvTXSwTanvXZlBtDAd5Tw0fjVm_Q0K4RRUx4QAvDt1gj7BcWZ6Ps0TRAEirNEPcsybW2k5xxRhWBZnJyeCUL3rfV4y2etIn_pdtvGr-YYJy0GItazTlACFb3JHX7vqcd0jiom9F4gO0hUPdHSNwSAZh48Jx-RltejZJ44Zi4dZBrqgKNANwo4I3hpZmLW0D504MoPJeVLxnxoTtUNwbG6SodLQ=).
   - **WLASL Dataset** (Li et al., WACV 2020): [WLASL Paper (`arxiv.org`)](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFCyCoxQPqUV96BwE-LSJsUxCowbIMAiOxwidmJHEy22wPwA6A_czfdC8kcv0DneOGqfiV1kf2FueDfhzyXLMdSPwv8wr3v8VlFmCdab0MYhgigoRCfEQ==).
   - **iSign Benchmark** (Joshi et al., Findings of ACL 2024): [iSign Paper (`arxiv.org`)](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFSdkyDxpD3ikkjiwHMFYF91fnKANZ6goo0LwasziCyF9sClqvfMo9gCosYLWwaAPI2EbNdTrOmYG0s65Dx0MGZkZgbVwPEg_0FEEYmGtG2y8cH47Zs6w==).
   - **Recent MediaPipe / TCN / MobileNetV3 & CSLR Challenges (2024–2026):** [NMMs & Facial Cues (`arxiv.org`)](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFAHfcvfT1tzARmX-o9JXPaVi-6r6oujdQwTrvaUQx_70wmNFtDGY0FXrYT60V9zP0XKLPMpB4J8dXscoXq-5qyxMP4bz0iEH105LfJZVWI9C8kzIsJsw==), [Signer-Independent Generalization (`arxiv.org`)](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGid2PXLOkCDNzWN8tsTb7NkZ0iYP1JuFwvPy8dnnjsdPq_KdeSf2lDXA1J4pidj1gK6hWcDsEMbWZEiIvslhe5qENptCrbVwu335vvayPU2G9tOQrwsFqL7A==), and [Lightweight MediaPipe ISL Frameworks (`semanticscholar.org`)](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQG8rqu5SUI7JZgRWP91flC7yhDDwZ7_qhtxn3VQBlGnsIfZu_IWTswRDkhQXqqh1t0FhC_nOITYcenKt6KxuPVZVwsI7SLG9pgdTHkhDsS0MFTbANuOMa7ExFnaWBKY8ztVMtKnuqpMANfswA3fDxLe8wqNekyXu60h06Yph9iJ1-aU4Is=).
5. **Internal Repository Evidence (`E:\mini project\ML-Project-1`):**
   - `presentation/SilentSpeak_Synopsis.docx` (v1.0, 10 Oct 2026)
   - `artifacts/metrics/metrics.json` & `evaluation_report.txt` (91.22% Top-1, 88.89% Balanced Accuracy, 88.00% Macro F1, 0.35 ms ONNX CPU)
   - `artifacts/metrics/alphabet_metrics.json` & `alphabet_evaluation.txt` (99.97% Top-1, 99.97% Macro F1, 0.498 ms/img)
   - `scripts/verify_privacy.py`, `silentspeak/features.py`, `silentspeak/model.py`, `silentspeak/lip_reader.py`, `silentspeak/ui.py`
