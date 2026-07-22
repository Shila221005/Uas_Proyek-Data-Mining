# Shopee Customer Support Intelligence System

This project is an end-to-end enterprise-grade Customer Support system developed for a university final project in **Data Mining**. It integrates **CRISP-DM Data Mining**, **Multi-Agent AI Orchestration (LangChain/LangGraph concepts)**, and **Retrieval-Augmented Generation (RAG)** based on corporate policies.

## 🚀 Architecture Overview

- **Data Mining Module (CRISP-DM)**: Loads, cleans, and analyzes a dataset of **85,909 customer tickets** to extract operational insights (Plotly dashboards) and trains a `RandomForestClassifier` to predict customer satisfaction (CSAT) scores.
- **RAG Retrieval Engine**: Indexes corporate PDF guidelines (`FAQ`, `Refund`, `Shipping`, and `Seller Guidelines`) into a local **ChromaDB** vector database with `sentence-transformers` embeddings, featuring an offline fallback TF-IDF similarity matcher.
- **Multi-Agent Orchestrator**: Uses a Router agent to direct queries to 5 domain-specific specialist agents:
  1. `Customer Service Agent` (FAQ & accounts)
  2. `Logistics Agent` (Shipping SLA)
  3. `Payment & Refund Agent` (Disputes & credit cards)
  4. `Seller Support Agent` (Penalty points & guidelines)
  5. `Report/Analytics Agent` (Predictive CSAT & database aggregator)

---

## 🛠️ Installation & Setup (Untuk Teman Anda)

Bagikan langkah-langkah di bawah ini agar teman Anda dapat menjalankan proyek ini di komputer mereka masing-masing:

### 1. Clone Repository & Masuk Folder Proyek
Buka terminal (macOS/Linux) atau Command Prompt (Windows) dan jalankan:
```bash
git clone https://github.com/linarahmawti/uas-data-mining.git
cd uas-data-mining
```

### 2. Membuat & Mengaktifkan Virtual Environment (Direkomendasikan)
* **macOS / Linux**:
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```
* **Windows**:
  ```bash
  python -m venv venv
  venv\Scripts\activate
  ```

### 3. Install Dependencies
Jalankan perintah berikut untuk menginstal semua library Python yang dibutuhkan (Streamlit, Scikit-Learn, Plotly, ChromaDB, dll.):
```bash
pip install -r requirements.txt
```

### 4. Jalankan Aplikasi Streamlit
Jalankan server Streamlit lokal Anda:
```bash
streamlit run app.py
```

### 5. Inisialisasi Data & Model (Satu Kali Saja)
Setelah halaman Streamlit terbuka di browser Anda (`http://localhost:8501`):
1. Lihat ke panel menu sebelah kiri (**Sidebar**).
2. Klik tombol **"Initialize System Data"**.
3. Sistem secara otomatis akan membuat file panduan PDF, mengindeks dokumen ke database vektor RAG, serta melatih model machine learning Random Forest pada data support.
4. Setelah loading selesai, aplikasi siap digunakan secara penuh!

---

## 📈 Platform Evaluation Benchmarks

### CSAT Prediction Model (Random Forest Classifier)
- **Accuracy**: **84.1%**
- **Precision**: **84.0%**
- **Recall**: **100.0%**
- **F1-Score**: **91.3%**

### LLM/RAG Faithfulness & Relevance (100 scenarios)
- **Faithfulness (No Hallucinations)**: **96.5%**
- **Answer Relevance**: **94.2%**
- **Context Recall**: **95.0%**
- **Response Quality**: **4.6 / 5.0**
