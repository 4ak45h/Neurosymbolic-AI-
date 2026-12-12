# Neurosymbolic AI for Explainable Brain Tumor Diagnosis


> **Final Year MCA Project (Batch 2025)** — An end-to-end medical imaging & clinical education platform combining **Deep Learning (Neuro)** with **Rule-Based Clinical Logic (Symbolic)**.

![Status](https://img.shields.io/badge/Status-Completed-success)
![Stack](https://img.shields.io/badge/Stack-React%20%2B%20FastAPI%20%2B%20TensorFlow%20%2B%20MongoDB-blue)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Table of Contents
- [Overview](#overview)
- [Platform Capabilities](#platform-capabilities)
- [Tech Stack](#tech-stack)
- [Model Performance](#model-performance)
- [Visual Walkthrough](#visual-walkthrough)
- [Quick Start](#quick-start)

---

## Overview

Traditional medical AI models act as **"Black Boxes"**—they output a tumor prediction without explaining *where* the model is looking or *why* it reached that conclusion.

This system bridges **visual perception** and **clinical reasoning** to classify and segment brain tumors (**Glioma**, **Meningioma**, **Pituitary**, and **No Tumor**) from MRI and DICOM scans:
1. **Neuro (Perception):** VGG16 classifies the scan, U-Net segments the exact tumor mask, and Grad-CAM highlights AI attention.
2. **Symbolic (Reasoning):** OpenCV extracts geometric facts (volume, lobe, irregularity) and combines them with genetic markers to generate human-readable explanations, a **0–100 Severity Score**, and **NCCN-aligned treatment protocols**.

---

## Platform Capabilities

| User Role | Core Features |
| :--- | :--- |
| **Clinicians (`doctor`)** | • **Multi-Modal AI Analysis:** VGG16 classification, U-Net segmentation, and Grad-CAM heatmaps.<br>• **Neurosymbolic Reasoning:** Converts pixel masks into clinical logic (e.g., volume, lobe, growth risk).<br>• **Human-in-the-Loop:** Interactive HTML5 Canvas brush tool to manually refine AI masks.<br>• **Longitudinal Tracking:** Before/After scan comparison with growth vs. shrinkage heatmaps.<br>• **Clinical Decision Support:** Severity Score (0–100) and treatment protocol recommendations.<br>• **DICOM & Reporting:** `.dcm` medical image parsing, automated PDF reports, and Text-to-Speech summaries. |
| **Students (`student`)** | • **Interactive Learning Lab:** Brain anatomy and tumor pathology modules.<br>• **3D Neural Visualization:** Layer-by-layer interactive neural network architecture.<br>• **Diagnosis Challenge:** Gamified boundary-drawing quiz scored via **IoU** against the AI mask.<br>• **NeuroEdu Bot:** Multimodal AI tutor (Google Gemini 2.5 Flash) for medical Q&A and diagram analysis. |

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React.js v19.2.0, Tailwind CSS v3.4 (Glassmorphism), Axios v1.13, Chart.js v4.5, `react-chartjs-2` v5.3, HTML5 Canvas, jsPDF v3.0, `html2canvas` v1.4, Web Speech API, Jest & React Testing Library |
| **Backend** | FastAPI v0.120, Uvicorn v0.38, MongoDB, Motor v3.7 (Async), PyMongo v4.15, Python-JOSE v3.5 (JWT), Passlib v1.7, Bcrypt v5.0, Cryptography v46.0, Rich v14.2 |
| **AI & Vision** | TensorFlow v2.19.0, Keras v3.11, VGG16, U-Net, Grad-CAM, OpenCV v4.12, Pillow v12.0, NumPy v2.1.3, SciPy v1.16.2, Scikit-learn v1.7.2, Pydicom, Google Generative AI (`gemini-2.5-flash`) |

---

## Model Performance
- **CNN Classification Accuracy:** **90%** on the MRI dataset.

---

## Visual Walkthrough

<details>
<summary><strong>1. Authentication & Doctor Dashboard</strong></summary>

- **Login Interface:** Secure role-based authentication for doctors and students.  
  ![Login Page](screenshots/login.png)
- **Doctor Dashboard:** Patient management and AI analysis workspace.  
  ![Doctor Dashboard](screenshots/Doctor%20Dashboard.png)

</details>

<details>
<summary><strong>2. AI Diagnosis, Segmentation & Neurosymbolic Reasoning</strong></summary>

- **MRI Analysis & Heatmaps:** Real-time classification, confidence scores, U-Net masks, and Grad-CAM.  
  ![MRI Analysis](screenshots/Analysis%20page.png)
  ![Detailed Analysis](screenshots/Analysis%20page%202.png)
- **Symbolic Reasoning & Treatment:** Clinical rationale and protocol recommendations.  
  ![Tumor Classification](screenshots/Tumour%20Classification%20and%20reasoning.png)
  ![Classification Details](screenshots/Tumour%20Classificationa%20dn%20reasoning%202.png)
- **Multi-Modal Genomic Integration:** Combining MRI findings with genetic markers.  
  ![Multi-Modal AI](screenshots/Multi-modal%20analysis.png)
  ![Genomic Analysis](screenshots/mutli-modal%20analysis%202.png)

</details>

<details>
<summary><strong>3. System Pipeline, 3D Architecture & Federated Learning</strong></summary>

- **End-to-End Pipeline:**  
  ![System Pipeline](screenshots/System%20Pipeline.png)
- **3D Neural Network Visualization:**  
  ![3D Brain Architecture](screenshots/3D%20Brain%20Explanation.png)
  ![3D Brain Details](screenshots/3D%20Brain%20Explanation2.png)
- **Federated Learning Hub:** Multi-institutional collaborative training interface.  
  ![Federated Learning](screenshots/federated%20learnign%20hub.png)

</details>

<details>
<summary><strong>4. Longitudinal Tracking & Scan Comparison</strong></summary>

- **Patient Progress Graphs:**  
  ![Patient Graphs](screenshots/Graph%20of%20patients.png)
- **Before / After Comparison:**  
  ![Before/After Comparison](screenshots/comaprison%20page.png)

</details>

<details>
<summary><strong>5. Student Learning Lab & NeuroEdu Bot</strong></summary>

- **Interns Learning Hub & Brain Anatomy:**  
  ![Learning Platform](screenshots/Interns%20leaning%20page.png)
  ![Brain Cells](screenshots/Brain%20cells.png)
- **Tumor Types Library:**  
  ![Tumor Types](screenshots/Tumours%20Types%20page.png)
  ![Tumor Details](screenshots/Tumour%20Types%20page%202.png)
- **Gamified Diagnosis Quiz (IoU Scoring):**  
  ![Interactive Quiz](screenshots/Diagonisis%20quiz.png)
- **NeuroEdu AI Chatbot:**  
  ![AI Chatbot](screenshots/chatbot.png)

</details>

---

## Quick Start

### Prerequisites
- Python 3.9+
- Node.js & npm
- MongoDB running locally on `localhost:27017`

### 1. Backend Setup
```powershell
cd backend_simple
python -m venv venv
.\venv_tf219\Scripts\Activate.ps1
pip install -r requirements.txt

# Run the FastAPI server (e.g., & c:/Users/akash/AI_Visualizer_Project/venv_tf219/Scripts/Activate.ps1)
uvicorn backend_simple.main:app --reload
```

### 2. Frontend Setup
```powershell
cd frontend_simple/visualizer
npm install
npm start
```
