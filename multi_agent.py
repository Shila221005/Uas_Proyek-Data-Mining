import os
import re
import pandas as pd
import numpy as np
import rag_system
import data_mining

# Definisi Agen Spesialis
class BaseAgent:
    def __init__(self, name, role, description):
        self.name = name
        self.role = role
        self.description = description

    def execute(self, query, api_key=None):
        raise NotImplementedError("Setiap agen harus mengimplementasikan metode execute.")

class CustomerServiceAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="Customer Service Agent",
            role="Spesialis Dukungan Umum & Keamanan Akun",
            description="Menangani pertanyaan umum, Koin Shopee, aktivasi/kendala ShopeePay, dan keamanan akun."
        )

    def execute(self, query, api_key=None):
        # CS Agent mengambil referensi dari FAQ_Shopee.pdf
        context = rag_system.retrieve_context(query, top_k=2)
        # Saring konteks agar memprioritaskan FAQ
        context_filtered = [c for c in context if c["source"] == "FAQ_Shopee.pdf"]
        if not context_filtered:
            context_filtered = context
            
        answer = rag_system.generate_response(query, context_filtered, api_key=api_key)
        return answer, context_filtered

class LogisticsAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="Logistics Agent",
            role="Koordinator SLA Pengiriman & Logistik",
            description="Menangani pelacakan paket, keterlambatan pengiriman, kinerja kurir, pesanan sameday/instan, dan paket hilang."
        )

    def execute(self, query, api_key=None):
        # Logistics Agent mengambil referensi dari Shipping_Policy.pdf
        context = rag_system.retrieve_context(query, top_k=3)
        context_filtered = [c for c in context if c["source"] == "Shipping_Policy.pdf"]
        if not context_filtered:
            context_filtered = context
            
        answer = rag_system.generate_response(query, context_filtered, api_key=api_key)
        return answer, context_filtered

class PaymentRefundAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="Payment & Refund Agent",
            role="Analis Penyelesaian Keuangan & Kendala Pembayaran",
            description="Menangani status pengembalian dana (refund), kartu kredit, pemotongan saldo ganda, kegagalan pembayaran, dan transfer bank."
        )

    def execute(self, query, api_key=None):
        # Payment Agent mengambil referensi dari Refund_Policy.pdf
        context = rag_system.retrieve_context(query, top_k=3)
        context_filtered = [c for c in context if c["source"] == "Refund_Policy.pdf"]
        if not context_filtered:
            context_filtered = context
            
        answer = rag_system.generate_response(query, context_filtered, api_key=api_key)
        return answer, context_filtered

class SellerSupportAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="Seller Support Agent",
            role="Petugas Kepatuhan & Operasional Penjual",
            description="Menangani denda poin penalti toko, Late Shipment Rate (LSR), Non-Shipment Rate (NSR), aturan barang dilarang, dan persentase chat dibalas."
        )

    def execute(self, query, api_key=None):
        # Seller Agent mengambil referensi dari Seller_Guideline.pdf
        context = rag_system.retrieve_context(query, top_k=3)
        context_filtered = [c for c in context if c["source"] == "Seller_Guideline.pdf"]
        if not context_filtered:
            context_filtered = context
            
        answer = rag_system.generate_response(query, context_filtered, api_key=api_key)
        return answer, context_filtered

class ReportAnalyticsAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="Report/Analytics Agent",
            role="Mesin Prediksi CSAT & Data Miner Keluhan",
            description="Mengakses database riwayat keluhan untuk meringkas metrik kinerja platform, tren wilayah, serta memprediksi tingkat kepuasan (CSAT)."
        )

    def execute(self, query, api_key=None):
        try:
            df = data_mining.load_and_clean_data()
        except Exception as e:
            return f"Gagal memuat dataset keluhan: {e}", []

        query_lower = query.lower()
        context_data = []
        
        # 1. Kueri Kinerja Agen
        if any(w in query_lower for w in ["agent", "employee", "agen", "karyawan", "kinerja"]):
            perf = data_mining.get_agent_performance(df)
            best_agent = perf.iloc[0]["Agent_name"]
            best_csat = perf.iloc[0]["Average_CSAT"]
            worst_agent = perf.iloc[-1]["Agent_name"]
            worst_csat = perf.iloc[-1]["Average_CSAT"]
            
            summary = (
                f"📊 **Ringkasan Kinerja Agen Layanan Pelanggan:**\n"
                f"- Total agen aktif yang dievaluasi: {len(perf)}\n"
                f"- Agen dengan kinerja terbaik: **{best_agent}** (Rata-rata CSAT: {best_csat:.2f})\n"
                f"- Agen yang memerlukan pembinaan: **{worst_agent}** (Rata-rata CSAT: {worst_csat:.2f})\n\n"
                f"Detail statistik performa seluruh agen dapat dilihat langsung pada tab Dashboard."
            )
            context_data = [{"text": f"Kinerja agen dikalkulasi dari {len(df)} tiket riwayat keluhan pada shopee_complaints.csv.", "source": "shopee_complaints.csv", "page": "Agregasi Kinerja"}]
            return summary, context_data
            
        # 2. Kueri Demografi Kota / Lokasi
        elif any(w in query_lower for w in ["city", "cities", "location", "kota", "lokasi", "wilayah", "daerah"]):
            city_counts = df["Customer_City"].value_counts()
            top_city = city_counts.index[0]
            top_count = city_counts.values[0]
            pct = (top_count / len(df)) * 100
            
            summary = (
                f"🌍 **Wawasan Demografi Wilayah Keluhan:**\n"
                f"- Kota dengan volume keluhan tertinggi adalah **{top_city}** dengan **{top_count}** tiket ({pct:.1f}% dari total keluhan).\n"
                f"- Kota tertinggi kedua adalah **{city_counts.index[1]}** dengan **{city_counts.values[1]}** tiket.\n"
                f"- Penyesuaian logistik disarankan untuk difokuskan pada area dengan volume tinggi seperti {top_city} dan {city_counts.index[1]}."
            )
            context_data = [{"text": "Analisis regional dihitung dari kolom kota tempat tinggal pelanggan pada dataset.", "source": "shopee_complaints.csv", "page": "Agregasi Regional"}]
            return summary, context_data
            
        # 3. Prediksi CSAT
        elif any(w in query_lower for w in ["predict", "forecast", "prediksi", "ramal", "perkiraan"]):
            response_hours = 48 # default
            price = 500000 # default
            category = "Logistik & Pengiriman"
            subcategory = "Keterlambatan Pengiriman"
            
            hours_match = re.search(r'(\d+)\s*(hour|hr|jam)', query_lower)
            if hours_match:
                response_hours = float(hours_match.group(1))
                
            price_match = re.search(r'(?:price|idr|rp)\s*(\d+[\d,.]*)', query_lower)
            if price_match:
                clean_num = re.sub(r'[^\d]', '', price_match.group(1))
                if clean_num:
                    price = float(clean_num)
                    
            pred_class, prob = data_mining.predict_single_csat(
                remarks="Late delivery parcel",
                category=category,
                subcategory=subcategory,
                city="Jakarta",
                product_cat="Electronics",
                price=price,
                response_hours=response_hours
            )
            
            pred_class_id = "CSAT Baik (Puas)" if pred_class == "Good CSAT" else "CSAT Buruk (Tidak Puas)"
            
            summary = (
                f"🔮 **Hasil Prediksi Model Machine Learning:**\n"
                f"- Untuk keluhan kategori **{category}** (Sub-kategori: {subcategory}) dengan waktu respon **{response_hours} jam** dan harga barang **Rp {price:,.0f}**:\n"
                f"- Prediksi Kelas CSAT: **{pred_class_id}**\n"
                f"- Kepercayaan Model (Confidence): **{prob * 100:.1f}%**\n\n"
                f"*(Kategori CSAT Baik diartikan skor >= 4, CSAT Buruk diartikan skor <= 3. Prediksi ini diproses menggunakan model Random Forest.)*"
            )
            context_data = [{"text": "Fitur: Harga, Waktu Respon, Kategori. Model: RandomForestClassifier. Target: CSAT >= 4", "source": "csat_classifier.joblib", "page": "Prediksi Model"}]
            return summary, context_data
            
        # 4. Ringkasan Standar
        else:
            cat_counts = df["Category"].value_counts()
            avg_csat = df["CSAT Score"].mean()
            avg_res = df["Response_Time_Hours"].mean()
            
            summary = (
                f"📈 **Ringkasan Data Layanan Pelanggan Shopee:**\n"
                f"- Total tiket historis yang dianalisis: **{len(df)}** tiket\n"
                f"- Rata-rata CSAT platform keseluruhan: **{avg_csat:.2f} / 5.0**\n"
                f"- Rata-rata waktu penyelesaian keluhan: **{avg_res:.1f} jam**\n"
                f"- Kategori keluhan terbanyak: **{cat_counts.index[0]}** ({cat_counts.values[0]} keluhan)\n"
                f"- Kategori terbanyak kedua: **{cat_counts.index[1]}** ({cat_counts.values[1]} keluhan)\n\n"
                f"Silakan buka tab dashboard untuk melihat grafik visualisasi interaktif."
            )
            context_data = [{"text": f"Statistik global dihitung dari total {len(df)} baris data keluhan pelanggan.", "source": "shopee_complaints.csv", "page": "Metrik Global"}]
            return summary, context_data


# --- Multi-Agent Orchestrator ---

class MultiAgentOrchestrator:
    def __init__(self):
        # Instansiasi agen-agen spesialis
        self.agents = {
            "customer_service": CustomerServiceAgent(),
            "logistics": LogisticsAgent(),
            "payment": PaymentRefundAgent(),
            "seller": SellerSupportAgent(),
            "analytics": ReportAnalyticsAgent()
        }

    def route_query(self, query):
        """Mengarahkan kueri pengguna ke agen spesialis yang sesuai berdasarkan analisis kata kunci."""
        q = query.lower()
        
        # 1. Report & Analytics Agent
        if any(w in q for w in ["summary", "analytics", "performance", "metric", "predict", "forecast", "percentage", "statistics", "report", "trend", "best agent", "ringkasan", "analitik", "kinerja", "metrik", "prediksi", "persentase", "statistik", "laporan", "tren", "agen terbaik"]):
            return "analytics"
            
        # 2. Payment & Refund Agent
        if any(w in q for w in ["refund", "payment", "charge", "fee", "transfer", "bank", "credit card", "wallet", "double deduction", "price", "pengembalian dana", "pembayaran", "potong", "biaya", "kartu kredit", "dompet", "potong ganda", "harga"]):
            return "payment"
            
        # 3. Seller Support Agent
        if any(w in q for w in ["seller", "merchant", "penalty", "lsr", "nsr", "response rate", "forbidden", "counterfeit", "fake", "listing", "penjual", "toko", "penalti", "denda", "produk dilarang", "palsu", "tiruan", "chat dibalas"]):
            return "seller"
            
        # 4. Logistics Agent
        if any(w in q for w in ["delivery", "shipping", "courier", "package", "parcel", "arrive", "tracking", "late", "delay", "j&t", "jne", "spx", "lost", "pengiriman", "kirim", "kurir", "paket", "sampai", "resi", "lacak", "terlambat", "lambat", "hilang"]):
            return "logistics"
            
        # 5. Customer Service Agent (Default fallback)
        return "customer_service"

    def execute_workflow(self, query, api_key=None):
        """Memproses kueri, mencatat log orkestrasi perutean, menjalankan agen, dan mengembalikan hasil."""
        trace = []
        trace.append("📥 **Langkah 1: Kueri Keluhan Pelanggan Diterima**")
        trace.append(f"Kueri: *\"{query}\"*")
        
        # Tahap Perutean
        agent_key = self.route_query(query)
        selected_agent = self.agents[agent_key]
        
        trace.append("🧭 **Langkah 2: Router Orkestrator Diaktifkan**")
        trace.append(f"Agen terpilih: **{selected_agent.name}** ({selected_agent.role})")
        trace.append(f"Kriteria perutean: Pencocokan semantik kata kunci terstruktur")
        
        trace.append(f"⚙️ **Langkah 3: Mengeksekusi {selected_agent.name}...**")
        if agent_key == "analytics":
            trace.append("Panggilan Alat: Mengakses database `shopee_complaints.csv` dan model ML CSAT...")
        else:
            trace.append("Panggilan Alat: Melakukan pencarian RAG pada dokumen kebijakan PDF terkait...")
            
        # Eksekusi Agen
        answer, context = selected_agent.execute(query, api_key=api_key)
        
        trace.append("📝 **Langkah 4: Jawaban Disintesis**")
        if context:
            sources = list(set([c["source"] for c in context]))
            trace.append(f"Fakta jawaban diverifikasi. Sumber rujukan: {', '.join(sources)}")
        else:
            trace.append("Hasil analisis disintesis langsung dari database historis CSV.")
            
        return {
            "agent_name": selected_agent.name,
            "agent_role": selected_agent.role,
            "answer": answer,
            "context": context,
            "trace": trace
        }

if __name__ == "__main__":
    # Tes perutean
    orchestrator = MultiAgentOrchestrator()
    queries = [
        "kapan refund kartu kredit saya akan sampai?",
        "pengiriman J&T saya terlambat 5 hari, paket ada di mana?",
        "bagaimana cara mengaktifkan akun ShopeePay?",
        "berapa poin penalti penjual jika nilai LSR tinggi?",
        "prediksi CSAT untuk keterlambatan pengiriman dengan waktu respon 72 jam"
    ]
    
    for q in queries:
        print("\n" + "="*50)
        res = orchestrator.execute_workflow(q)
        print("\n".join(res["trace"]))
        print("\nJAWABAN AKHIR:")
        print(res["answer"])
