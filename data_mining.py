import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import joblib

os.makedirs("models", exist_ok=True)

def load_and_clean_data(filepath=None):
    """Memuat dataset dan melakukan pembersihan data serta perhitungan fitur dasar."""
    if filepath is None:
        if os.path.exists("dataset/Customer_support_data.csv"):
            filepath = "dataset/Customer_support_data.csv"
        elif os.path.exists("data/shopee_complaints.csv"):
            filepath = "data/shopee_complaints.csv"
        else:
            raise FileNotFoundError("Dataset tidak ditemukan! Silakan periksa dataset/Customer_support_data.csv atau lakukan inisialisasi data sistem.")
            
    df = pd.read_csv(filepath)
    
    # Petakan kolom jika menggunakan dataset riil
    if "Unique id" in df.columns or "Issue_reported at" in df.columns:
        rename_map = {
            "category": "Category",
            "Issue_reported at": "Issue_reported_at",
            "issue_responded": "Issue_resolved_at"
        }
        df = df.rename(columns=rename_map)
        
        # Tambahkan kolom yang mungkin hilang dengan nilai default
        required_cols = {
            "Order_id": "Order_id",
            "Customer_City": "Customer_City",
            "Product_category": "Product_category",
            "Item_price": "Item_price",
            "Agent_name": "Agent_name"
        }
        for app_col, csv_col in required_cols.items():
            if csv_col not in df.columns:
                df[app_col] = "Unknown"
    else:
        # Periksa kolom standar dari data yang digenerate
        if "Issue_reported_at" not in df.columns and "Issue_reported at" in df.columns:
            df = df.rename(columns={"Issue_reported at": "Issue_reported_at"})
        if "Issue_resolved_at" not in df.columns and "issue_responded" in df.columns:
            df = df.rename(columns={"issue_responded": "Issue_resolved_at"})
            
    # Parsing datetime
    df["Issue_reported_at"] = pd.to_datetime(df["Issue_reported_at"], errors='coerce')
    df["Issue_resolved_at"] = pd.to_datetime(df["Issue_resolved_at"], errors='coerce')
    
    # Hitung waktu respon dalam jam (Response Time in Hours)
    df["Response_Time_Hours"] = (df["Issue_resolved_at"] - df["Issue_reported_at"]).dt.total_seconds() / 3600.0
    
    # Bersihkan nilai kosong (null) dan sesuaikan tipe data
    df["Response_Time_Hours"] = df["Response_Time_Hours"].fillna(24.0) # default waktu penyelesaian 24 jam
    df["Customer Remarks"] = df["Customer Remarks"].fillna("Tidak ada catatan.")
    df["Customer_City"] = df["Customer_City"].fillna("Kota Tidak Diketahui")
    df["Product_category"] = df["Product_category"].fillna("Kategori Tidak Diketahui")
    df["Category"] = df["Category"].fillna("Layanan Pelanggan")
    df["Sub-category"] = df["Sub-category"].fillna("Masalah Lainnya")
    
    df["Item_price"] = pd.to_numeric(df["Item_price"], errors='coerce').fillna(0.0)
    df["CSAT Score"] = pd.to_numeric(df["CSAT Score"], errors='coerce').fillna(4.0) # default ke CSAT 4
    df["Agent_name"] = df["Agent_name"].fillna("Agen Dukungan")
    df["Order_id"] = df["Order_id"].fillna("SPX_Unknown")
    
    return df

# --- Fungsi Visualisasi Analisis Data Eksploratif (EDA) ---

def get_complaint_distribution(df):
    """Menghasilkan grafik pie Plotly untuk distribusi keluhan berdasarkan Kategori."""
    counts = df["Category"].value_counts().reset_index()
    counts.columns = ["Kategori", "Jumlah"]
    fig = px.pie(
        counts, 
        values="Jumlah", 
        names="Kategori",
        title="Distribusi Keluhan Berdasarkan Kategori",
        color_discrete_sequence=["#EE4D2D", "#1e293b", "#3b82f6", "#10b981"],
        hole=0.4
    )
    fig.update_layout(
        margin=dict(t=40, b=20, l=20, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    return fig

def get_subcategory_analysis(df):
    """Menghasilkan grafik batang Plotly untuk jumlah keluhan berdasarkan Sub-kategori."""
    counts = df.groupby(["Category", "Sub-category"]).size().reset_index(name="Jumlah")
    counts = counts.sort_values(by="Jumlah", ascending=True)
    
    # Rename kolom tampilan untuk grafik
    counts = counts.rename(columns={"Category": "Kategori Utama", "Sub-category": "Sub-kategori"})
    
    fig = px.bar(
        counts,
        x="Jumlah",
        y="Sub-kategori",
        color="Kategori Utama",
        title="Rincian Sub-kategori dari Keluhan",
        color_discrete_map={
            "Logistik & Pengiriman": "#EE4D2D",
            "Pengembalian & Pembayaran": "#1e293b",
            "Penjual & Produk": "#3b82f6",
            "Layanan Pelanggan": "#10b981"
        },
        orientation="h"
    )
    fig.update_layout(
        margin=dict(t=40, b=20, l=20, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    return fig

def get_csat_distribution(df):
    """Menghasilkan grafik batang Plotly untuk distribusi skor kepuasan (CSAT)."""
    counts = df["CSAT Score"].value_counts().sort_index().reset_index()
    counts.columns = ["Skor CSAT", "Jumlah Tiket"]
    fig = px.bar(
        counts,
        x="Skor CSAT",
        y="Jumlah Tiket",
        title="Distribusi Skor Kepuasan Pelanggan (CSAT)",
        labels={"Jumlah Tiket": "Jumlah Tiket"},
        color="Jumlah Tiket",
        color_continuous_scale=px.colors.sequential.Oranges
    )
    fig.update_layout(
        coloraxis_showscale=False,
        margin=dict(t=40, b=20, l=20, r=20)
    )
    return fig

def get_response_time_analysis(df):
    """Menghasilkan grafik box plot Plotly untuk waktu penyelesaian keluhan berdasarkan Kategori."""
    fig = px.box(
        df,
        x="Category",
        y="Response_Time_Hours",
        color="Category",
        title="Waktu Penyelesaian Keluhan Berdasarkan Kategori (Jam)",
        labels={"Response_Time_Hours": "Waktu Respon (Jam)", "Category": "Kategori"},
        color_discrete_map={
            "Logistik & Pengiriman": "#EE4D2D",
            "Pengembalian & Pembayaran": "#1e293b",
            "Penjual & Produk": "#3b82f6",
            "Layanan Pelanggan": "#10b981"
        }
    )
    fig.update_layout(
        margin=dict(t=40, b=20, l=20, r=20),
        showlegend=False
    )
    return fig

def get_complaint_trend_by_city(df):
    """Menghasilkan grafik batang Plotly untuk volume keluhan berdasarkan Kota Pelanggan."""
    counts = df["Customer_City"].value_counts().reset_index()
    counts.columns = ["Kota Pelanggan", "Jumlah Tiket"]
    fig = px.bar(
        counts,
        x="Kota Pelanggan",
        y="Jumlah Tiket",
        title="Volume Keluhan Berdasarkan Kota Pelanggan",
        color="Jumlah Tiket",
        color_continuous_scale=px.colors.sequential.Blues
    )
    fig.update_layout(
        coloraxis_showscale=False,
        margin=dict(t=40, b=20, l=20, r=20)
    )
    return fig

def get_product_category_analysis(df):
    """Menghasilkan grafik treemap Plotly untuk relasi Kategori Produk vs Kategori Keluhan."""
    fig = px.treemap(
        df,
        path=["Product_category", "Category"],
        title="Hierarki Kategori Produk vs Kategori Keluhan",
        labels={"Category": "Kategori Keluhan", "Product_category": "Kategori Produk"},
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig.update_layout(margin=dict(t=40, b=20, l=20, r=20))
    return fig

def get_agent_performance(df):
    """Mengembalikan statistik kinerja agregat untuk para agen layanan pelanggan."""
    perf = df.groupby("Agent_name").agg(
        Total_Tiket=("Order_id", "count"),
        Rata_Rata_CSAT=("CSAT Score", "mean"),
        Rata_Rata_Respon_Jam=("Response_Time_Hours", "mean")
    ).reset_index()
    
    # Pembulatan metrik
    perf["Rata_Rata_CSAT"] = perf["Rata_Rata_CSAT"].round(2)
    perf["Rata_Rata_Respon_Jam"] = perf["Rata_Rata_Respon_Jam"].round(1)
    
    # Ganti nama kolom untuk tabel visualisasi
    perf = perf.rename(columns={
        "Agent_name": "Nama Agen CS",
        "Total_Tiket": "Total Tiket Diselesaikan",
        "Rata_Rata_CSAT": "Rata-rata CSAT",
        "Rata_Rata_Respon_Jam": "Rata-rata Waktu Respon (Jam)"
    })
    
    return perf.sort_values(by="Rata-rata CSAT", ascending=False)


# --- Model Klasifikasi CSAT Machine Learning ---

def train_csat_predictor(df):
    """Melatih Random Forest Classifier untuk memprediksi kepuasan pelanggan (CSAT Baik >= 4 vs CSAT Buruk < 4)."""
    # Batasi sampel jika data terlalu besar untuk mempercepat training di lokal
    if len(df) > 15000:
        df_ml = df.sample(n=15000, random_state=42).copy()
    else:
        df_ml = df.copy()
    df_ml = df_ml.reset_index(drop=True)

    # 1. Tentukan variabel target (1 = CSAT Baik [4,5], 0 = CSAT Buruk [1,2,3])
    df_ml["CSAT_Class"] = (df_ml["CSAT Score"] >= 4).astype(int)
    
    # 2. Vektorisasi teks keluhan pembeli menggunakan TF-IDF
    tfidf = TfidfVectorizer(max_features=100, stop_words="english")
    X_text = tfidf.fit_transform(df_ml["Customer Remarks"]).toarray()
    text_cols = [f"text_tfidf_{i}" for i in range(X_text.shape[1])]
    df_text = pd.DataFrame(X_text, columns=text_cols)
    
    # 3. Proses variabel kategorikal menggunakan One-Hot Encoding
    categorical_cols = ["Customer_City", "Product_category", "Category", "Sub-category"]
    df_encoded = pd.get_dummies(df_ml[categorical_cols], drop_first=True)
    
    # 4. Normalisasi fitur numerik
    df_num = df_ml[["Item_price", "Response_Time_Hours"]].copy()
    df_num["Item_price"] = (df_num["Item_price"] - df_num["Item_price"].mean()) / (df_num["Item_price"].std() + 1e-8)
    df_num["Response_Time_Hours"] = (df_num["Response_Time_Hours"] - df_num["Response_Time_Hours"].mean()) / (df_num["Response_Time_Hours"].std() + 1e-8)
    
    # 5. Gabungkan seluruh fitur
    X = pd.concat([df_num, df_encoded.reset_index(drop=True), df_text.reset_index(drop=True)], axis=1)
    y = df_ml["CSAT_Class"]
    
    # Konversi kolom menjadi tipe string untuk menghindari peringatan scikit-learn
    X.columns = X.columns.astype(str)
    
    # 6. Pemisahan Data Latih & Data Uji (Train/Test Split)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 7. Pelatihan Model
    model = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42)
    model.fit(X_train, y_train)
    
    # 8. Evaluasi
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary")
    
    # Simpan model, vectorizer, dan daftar fitur
    joblib.dump(model, "models/csat_classifier.joblib")
    joblib.dump(tfidf, "models/tfidf_vectorizer.joblib")
    joblib.dump(list(X.columns), "models/model_features.joblib")
    
    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "classification_report": classification_report(y_test, y_pred, target_names=["CSAT Buruk", "CSAT Baik"])
    }
    
    print(f"CSAT Model Trained successfully. Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
    return metrics

def predict_single_csat(remarks, category, subcategory, city, product_cat, price, response_hours):
    """Memprediksi apakah suatu keluhan pelanggan akan berakhir dengan CSAT Baik (Puas) atau CSAT Buruk (Tidak Puas)."""
    try:
        model = joblib.load("models/csat_classifier.joblib")
        tfidf = joblib.load("models/tfidf_vectorizer.joblib")
        features = joblib.load("models/model_features.joblib")
        
        # Ekstraksi fitur teks keluhan
        X_text = tfidf.transform([remarks]).toarray()
        text_cols = [f"text_tfidf_{i}" for i in range(X_text.shape[1])]
        df_text = pd.DataFrame(X_text, columns=text_cols)
        
        # Ekstraksi fitur kategorikal
        input_data = {
            "Item_price": price,
            "Response_Time_Hours": response_hours,
            "Customer_City": city,
            "Product_category": product_cat,
            "Category": category,
            "Sub-category": subcategory
        }
        
        df_input = pd.DataFrame([input_data])
        categorical_cols = ["Customer_City", "Product_category", "Category", "Sub-category"]
        df_encoded = pd.get_dummies(df_input[categorical_cols])
        
        # Normalisasi numerik
        df_num = pd.DataFrame({
            "Item_price": [(price - 500000) / 400000],
            "Response_Time_Hours": [(response_hours - 36) / 24]
        })
        
        X_single = pd.concat([df_num, df_encoded.reset_index(drop=True), df_text.reset_index(drop=True)], axis=1)
        X_single.columns = X_single.columns.astype(str)
        
        # Sesuaikan urutan fitur dengan data latih
        final_X = pd.DataFrame(0, index=[0], columns=features)
        for col in X_single.columns:
            if col in final_X.columns:
                final_X[col] = X_single[col].values[0]
                
        pred = model.predict(final_X)[0]
        prob = model.predict_proba(final_X)[0][pred]
        
        return "Good CSAT" if pred == 1 else "Poor CSAT", prob
    except Exception as e:
        print(f"Error during single prediction: {e}")
        # Aturan fallback dasar jika model gagal dimuat
        if response_hours < 24:
            return "Good CSAT", 0.70
        else:
            return "Poor CSAT", 0.85

if __name__ == "__main__":
    df = load_and_clean_data()
    metrics = train_csat_predictor(df)
    print(metrics["classification_report"])
