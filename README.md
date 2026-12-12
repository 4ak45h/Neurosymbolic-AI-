<div align="center">

# Neurosymbolic AI for Explainable Brain Tumor Diagnosis

**An Explainable Medical Imaging, Clinical Decision Support & Interactive Medical Education Platform**

[![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)](.)
[![Stack](https://img.shields.io/badge/Stack-React%20%2B%20FastAPI%20%2B%20TensorFlow%20%2B%20MongoDB-blue?style=for-the-badge)](.)
[![Batch](https://img.shields.io/badge/Batch-2025-orange?style=for-the-badge)](.)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](.)

</div>

---

## Table of Contents

- [Overview & Motivation](#overview--motivation)
- [How the Neurosymbolic Pipeline Works](#how-the-neurosymbolic-pipeline-works)
- [Platform Features](#platform-features)
  - [For Clinicians (Clinical Support)](#for-clinicians-clinical-support)
  - [For Medical Students (Education & Training)](#for-medical-students-education--training)
- [Results](#results)
- [Architecture & Repository Structure](#architecture--repository-structure)
- [API Endpoints](#api-endpoints)
- [Tech Stack](#tech-stack)
- [Visual Walkthrough](#visual-walkthrough)
- [Installation & Setup](#installation--setup)

---

## Overview & Motivation

Traditional medical AI models act as **"Black Boxes"**—they output a tumor prediction without explaining *where* the model focused, *why* it reached that conclusion, or *what* clinical action should follow.

This project implements a **Neurosymbolic Artificial Intelligence** platform to diagnose and analyze brain tumors (**Glioma**, **Meningioma**, **Pituitary**, and **No Tumor**) from MRI and DICOM scans by uniting:
- **Neural Perception (Deep Learning):** Visual classification, pixel-level tumor segmentation, and attention heatmaps.
- **Symbolic Reasoning (Clinical Logic):** Rule-based medical inference combining extracted geometric tumor facts with molecular/genetic markers.

The platform serves **two distinct user roles** through a unified, role-aware web interface:
1. **Clinicians (`doctor`):** Automated diagnosis, segmentation, Grad-CAM explainability, human-in-the-loop mask correction, longitudinal scan tracking, and clinical reporting.
2. **Students (`student`):** An interactive **Learning Lab** featuring brain anatomy, a tumor pathology library, 3D neural architecture visualization, a gamified IoU diagnosis quiz, and a multimodal AI tutor.

---

## How the Neurosymbolic Pipeline Works

The diagnostic engine (`backend_simple/app_simple/ai_pipeline_simple.py`) executes a structured multi-stage pipeline:

1. **Image Ingestion & DICOM Support (`patient_routes.py`):**
   - Accepts `.png`, `.jpg`/`.jpeg`, and clinical **DICOM (`.dcm`)** scans.
   - `process_dicom()` extracts DICOM metadata (`PatientName`, `PatientID`, `Modality`, `StudyDate`) via `pydicom` and converts pixel arrays into PNG images.
2. **Stage 1 — Neural Classification (VGG16):**
   - Preprocesses the scan to `128×128` RGB normalized to `[0, 1]` and classifies it using `model.h5` into `["glioma", "meningioma", "notumor", "pituitary"]` with a confidence score.
3. **Stage 2 — Explainability & Segmentation (Grad-CAM + U-Net):**
   - When a tumor is detected (`predicted_class != "notumor"`):
     - **Grad-CAM (`xai_simple.py`):** Uses `tf.GradientTape` on VGG16's `block5_conv3` layer to compute class-specific attention gradients and overlays a `COLORMAP_JET` heatmap on the MRI.
     - **U-Net Segmentation:** Resizes the scan to `256×256` and runs `segmentation_model.h5` (compiled with custom `dice_loss`) to generate a binary tumor segmentation mask.
4. **Neuro-to-Symbolic Fact Extraction (`extract_facts_from_mask`):**
   - Applies OpenCV (`cv2.countNonZero`, `cv2.moments`, `cv2.findContours`) on the segmentation mask to derive structured symbolic facts:
     - `tumor_volume_cm2`: Computed from non-zero mask pixel area (`pixels / 500`).
     - `affected_lobes`: Estimated from mask vertical centroid (`frontal_lobe`, `parietal_lobe`, `temporal_lobe`).
     - `shape_irregularity`: Derived from contour circularity (`1.0 - (4π × area / perimeter²)`).
5. **Symbolic Clinical Reasoning (`reasoner_simple.py`):**
   - `AdvancedSymbolicReasoner` integrates visual `ai_facts` with optional multi-modal **genetic markers** (`idh_status`: Mutant/Wildtype, `mgmt_status`: Methylated/Unmethylated).
   - Generates a human-readable clinical explanation, a **Severity Score (`0–99`)**, follow-up intervals, and structured treatment protocols.

---

## Platform Features

### For Clinicians (Clinical Support)
- **Multi-Modal AI Analysis:**
  - **CNN (VGG16):** Classifies tumor type (`glioma`, `meningioma`, `pituitary`, `notumor`) with confidence scores.
  - **U-Net:** Generates pixel-level tumor segmentation masks.
  - **Grad-CAM:** Visualizes AI attention heatmaps (Explainable AI).
- **Neurosymbolic Reasoning:** Converts raw pixel data and molecular markers (`IDH`, `MGMT`) into transparent clinical logic (e.g., tumor volume, affected lobe, prognostic implications).
- **Human-in-the-Loop Mask Editing:** Doctors can manually refine/correct AI segmentation masks with an interactive HTML5 Canvas brush tool (`MaskEditor.js`); the backend (`POST /studies/{study_id}/update-mask`) automatically recalculates tumor volume, lobe, and irregularity.
- **Longitudinal Tracking & Scan Comparison:** Compare "Before vs. After" scans side-by-side with growth vs. shrinkage analysis and Chart.js progress graphs (`PatientDetail.js`).
- **Clinical Decision Support:** Automated Severity Score and treatment protocol suggestions aligned with clinical guidelines.
- **Reporting & Accessibility:** Client-side PDF report generation (`jsPDF` + `html2canvas`) and Web Speech API Text-to-Speech audio summaries.
- **DICOM Support:** Native `.dcm` ingestion alongside standard image formats.
- **Federated Learning Hub:** Dedicated interface (`FederatedDashboard.js`) for collaborative multi-institutional AI training visualization.

### For Medical Students (Education & Training)
- **Interactive Learning Lab (`LearningLabPage.js`):** Dedicated module for brain anatomy (`BrainAnatomyPage.js`) and tumor pathology (`TumorLibraryPage.js`).
- **3D Neural Visualization (`AiArchitecturePage.js`):** Interactive layer-by-layer visualization of the neural network architecture.
- **Diagnosis Challenge Quiz (`InteractiveDiagnosis.js`):** Gamified module loading random MRI cases from the test dataset where students draw tumor boundaries on an HTML5 Canvas and receive an **IoU (Intersection over Union) Accuracy Score** against the AI's U-Net mask.
- **NeuroEdu Bot (`NeuroEduBot.js`):** Integrated multimodal AI tutor powered by **Google Gemini (`gemini-2.5-flash`)** for answering medical/AI queries and analyzing uploaded images or diagrams.

---

## Results

- **Achieved 90% classification accuracy** on the MRI dataset using the VGG16-based CNN model.

---

## Architecture & Repository Structure

```text
NeuroSymbolic-AI-System-For-Explainable-Brain-Tumour-Analysis-main/
├── backend_simple/
│   ├── main.py                     # FastAPI entry point, CORS, static /uploads, router registration
│   ├── auth.py                     # OAuth2 + JWT (HS256) authentication & Bcrypt password verification
│   ├── database.py                 # Async MongoDB (Motor) connection & Pydantic v2 models
│   ├── ai_models.py                # Model loader for classification (model.h5) & segmentation (segmentation_model.h5)
│   ├── patient_routes.py           # /patients & /studies CRUD, DICOM parsing, mask editing, treatment plans
│   ├── chatbot_routes.py           # /api/edu/chat endpoint powered by Google Gemini 2.5 Flash
│   ├── quiz_routes.py              # /api/quiz/next-case & /api/quiz/score (IoU boundary evaluation)
│   ├── create_default_users.py     # Seeds default doctor1 & student1 accounts in MongoDB
│   ├── init_users.py               # User initialization helper
│   ├── import_students.py          # Bulk student CSV importer (students_list.csv)
│   ├── reset_demo_data.py          # Resets demo database records
│   ├── train_model.py              # CNN training script
│   ├── requirements.txt            # Backend Python dependencies
│   ├── .env.example                # Environment template (GOOGLE_API_KEY, MONGODB_URI)
│   └── app_simple/
│       ├── ai_pipeline_simple.py   # 2-stage pipeline & OpenCV neuro-to-symbolic fact extraction
│       ├── reasoner_simple.py      # AdvancedSymbolicReasoner (explanations & treatment plans)
│       └── xai_simple.py           # Grad-CAM heatmap & segmentation mask overlay utilities
├── frontend_simple/
│   └── visualizer/
│       ├── package.json            # React 19, Tailwind CSS 3.4, Chart.js, jsPDF, Axios
│       └── src/
│           ├── App.js              # Role-based routing (doctor vs. student) & global layout
│           ├── pages/              # LoginPage, DoctorDashboard, PatientDetail, AnalysisPage,
│           │                       # FederatedDashboard, LearningLabPage, BrainAnatomyPage,
│           │                       # TumorLibraryPage, AiArchitecturePage
│           └── components/         # Navbar, MaskEditor, GenomicPanel, InteractiveDiagnosis,
│                                   # MedicalReportTemplate, NeuroEduBot, CreatePatientModal
├── screenshots/                    # Application UI screenshots
├── preprocess_brats.py             # BraTS dataset preprocessing script
├── train_segmentation.py           # U-Net segmentation training script
├── list_models.py                  # Lists available Google Gemini models
├── test_chatbot.py                 # Chatbot API test script
└── *_DOCUMENTATION.md              # Architecture, Detailed Design, Flowchart & Extension docs
```

---

## API Endpoints

| Module | Method & Endpoint | Description |
| :--- | :--- | :--- |
| **Auth** | `POST /auth/token` | Authenticates user credentials and returns a JWT bearer token. |
| **Auth** | `GET /auth/users/me` | Returns the currently authenticated user profile. |
| **Patients** | `POST /patients` / `GET /patients` | Creates a new patient record or lists all patients. |
| **Patients** | `GET /patients/{patient_id}` | Fetches patient details along with sorted longitudinal studies. |
| **Patients** | `DELETE /patients/{patient_id}` | Deletes a patient and all associated studies. |
| **Studies** | `POST /studies/upload` | Uploads MRI/DICOM scan + genetic markers (`idh_status`, `mgmt_status`), runs the Neurosymbolic pipeline, and stores results. |
| **Studies** | `POST /studies/{study_id}/update-mask` | Saves clinician-edited mask and recalculates symbolic facts. |
| **Quiz** | `GET /api/quiz/next-case` | Samples a random MRI case and runs AI analysis for the student quiz. |
| **Quiz** | `POST /api/quiz/score` | Scores student canvas drawing against the AI U-Net mask using IoU. |
| **Chatbot** | `POST /api/edu/chat` | Multimodal educational Q&A (text + optional base64 image) via Gemini 2.5 Flash. |

---

## Tech Stack

### Frontend (`React.js`)
- **Framework:** React.js v19.2.0
- **Styling:** Tailwind CSS v3.4 (Glassmorphism dark UI)
- **State Management:** React Hooks & Context API (`ToastContext`)
- **HTTP Client:** Axios v1.13
- **Data Visualization & Drawing:** Chart.js v4.5, `react-chartjs-2` v5.3, HTML5 Canvas (interactive mask editing & quiz drawing)
- **Reporting & Audio:** jsPDF v3.0, `html2canvas` v1.4, Web Speech API (Text-to-Speech summaries)
- **Testing:** Jest, React Testing Library

### Backend (`FastAPI + Python`)
- **Framework & Server:** FastAPI v0.120 (async REST API + auto-generated Swagger/OpenAPI), Uvicorn v0.38 (ASGI server)
- **Database:** MongoDB (`neurosymbolic_db`), Motor v3.7 (async driver), PyMongo v4.15
- **Authentication & Security:** Python-JOSE v3.5 (JWT `HS256`), Passlib v1.7, Bcrypt v5.0, Cryptography v46.0

### Machine Learning, Computer Vision & AI
- **Deep Learning:** TensorFlow v2.19.0, Keras v3.11
- **Model Architectures:** VGG16 (classification), U-Net (segmentation), Grad-CAM (explainability)
- **Computer Vision & Medical Imaging:** OpenCV v4.12, Pillow v12.0, Pydicom (`.dcm` processing)
- **Scientific Computing:** NumPy v2.1.3, SciPy v1.16.2, Scikit-learn v1.7.2
- **LLM Integration:** Google Generative AI (`gemini-2.5-flash` for NeuroEdu Bot)

### Development & Tooling
- **Version Control:** Git, GitHub
- **Package & Environment Management:** `npm`, `pip`, Python `venv`, `python-dotenv`
- **Logging:** Python `logging`, Rich v14.2

---

## Visual Walkthrough

### Authentication & Clinical Workspace
| Login Interface | Doctor Dashboard |
| :---: | :---: |
| ![Login Page](screenshots/login.png)<br>*Secure role-based authentication for doctors and students* | ![Doctor Dashboard](screenshots/Doctor%20Dashboard.png)<br>*Main interface for clinicians with patient management and AI analysis* |

### AI-Powered Diagnosis, Segmentation & Reasoning
| MRI Analysis | Detailed Segmentation & Heatmaps |
| :---: | :---: |
| ![MRI Analysis](screenshots/Analysis%20page.png)<br>*Real-time tumor classification with confidence scores* | ![Detailed Analysis](screenshots/Analysis%20page%202.png)<br>*Comprehensive AI analysis with segmentation and heatmaps* |

| Neurosymbolic Classification & Reasoning | Treatment Recommendations |
| :---: | :---: |
| ![Tumor Classification](screenshots/Tumour%20Classification%20and%20reasoning.png)<br>*AI-powered tumor classification with symbolic reasoning* | ![Classification Details](screenshots/Tumour%20Classificationa%20dn%20reasoning%202.png)<br>*Detailed reasoning and treatment recommendations* |

### Multi-Modal Genomic Integration
| Multi-Modal AI | Molecular & Genetic Profiling |
| :---: | :---: |
| ![Multi-Modal AI](screenshots/Multi-modal%20analysis.png)<br>*Integration of MRI imaging with genetic data* | ![Genomic Analysis](screenshots/mutli-modal%20analysis%202.png)<br>*Genetic markers (IDH, MGMT) and molecular profiling* |

### System Pipeline, 3D Architecture & Federated Learning
| System Pipeline | Federated Learning Hub |
| :---: | :---: |
| ![System Pipeline](screenshots/System%20Pipeline.png)<br>*End-to-end AI processing pipeline visualization* | ![Federated Learning](screenshots/federated%20learnign%20hub.png)<br>*Collaborative multi-institutional AI training platform* |

| 3D Neural Network Visualization | Layer-by-Layer Network Explanation |
| :---: | :---: |
| ![3D Brain Architecture](screenshots/3D%20Brain%20Explanation.png)<br>*Interactive 3D visualization of neural network architecture* | ![3D Brain Details](screenshots/3D%20Brain%20Explanation2.png)<br>*Detailed layer-by-layer network explanation* |

### Patient Tracking & Longitudinal Comparison
| Longitudinal Patient Graphs | Before / After Scan Comparison |
| :---: | :---: |
| ![Patient Graphs](screenshots/Graph%20of%20patients.png)<br>*Longitudinal patient data and treatment progress* | ![Before/After Comparison](screenshots/comaprison%20page.png)<br>*Side-by-side scan comparison with growth analysis* |

### Student Learning Lab & NeuroEdu Bot
| Brain Anatomy Learning | Interns Learning Hub |
| :---: | :---: |
| ![Brain Cells](screenshots/Brain%20cells.png)<br>*Interactive brain anatomy and cell structure education* | ![Learning Platform](screenshots/Interns%20leaning%20page.png)<br>*Dedicated training module for medical students* |

| Tumor Types Library | Tumor Pathology Details |
| :---: | :---: |
| ![Tumor Types](screenshots/Tumours%20Types%20page.png)<br>*Comprehensive tumor classification library* | ![Tumor Details](screenshots/Tumour%20Types%20page%202.png)<br>*Detailed tumor characteristics and pathology* |

| Diagnosis Quiz Challenge (IoU Scoring) | NeuroEdu AI Chatbot |
| :---: | :---: |
| ![Interactive Quiz](screenshots/Diagonisis%20quiz.png)<br>*Gamified learning with real-time feedback and IoU scoring* | ![AI Chatbot](screenshots/chatbot.png)<br>*Google Gemini-powered educational assistant for medical queries* |

---

## Installation & Setup

### 1. Prerequisites
- **Python** 3.9+
- **Node.js** & **npm**
- **MongoDB** running locally on default port `27017` (database: `neurosymbolic_db`)

### 2. Environment Configuration
Create `backend_simple/.env` from `backend_simple/.env.example` and add your Gemini API key:
```env
GOOGLE_API_KEY=your_google_api_key_here
```

### 3. Backend Setup
From the repository root (note: `backend_simple` uses package-relative imports, so launch Uvicorn from the root folder):
```powershell
# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install backend dependencies
pip install -r backend_simple\requirements.txt

# (Optional) Seed default doctor and student accounts in MongoDB
cd backend_simple
python create_default_users.py
cd ..

# Start FastAPI server (http://127.0.0.1:8000 | Docs: http://127.0.0.1:8000/docs)
uvicorn backend_simple.main:app --reload
```

### 4. Frontend Setup
```powershell
cd frontend_simple\visualizer
npm install
npm start
```
The React application runs at `http://localhost:3000`.

### 5. Default Demo Credentials (`create_default_users.py`)
| Role | Username | Password |
| :--- | :--- | :--- |
| **Doctor** | `doctor1` | `doctor123` |
| **Student** | `student1` | `student123` |
