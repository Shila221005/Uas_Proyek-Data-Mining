import os
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Impor ChromaDB & SentenceTransformers secara aman
HAS_CHROMA = False
HAS_TRANSFORMERS = False
HAS_PYPDF = False

try:
    import pypdf
    HAS_PYPDF = True
except ImportError:
    pass

try:
    import chromadb
    from chromadb.config import Settings
    HAS_CHROMA = True
except ImportError:
    pass

try:
    from sentence_transformers import SentenceTransformer
    HAS_TRANSFORMERS = True
except ImportError:
    pass

try:
    import google.generativeai as genai
except ImportError:
    pass

# Direktori Database Vektor
CHROMA_DIR = "data/chroma_db"
FALLBACK_DB_PATH = "data/fallback_db.json"
os.makedirs("data", exist_ok=True)

class FallbackVectorStore:
    """Mesin penyimpanan vektor cadangan lokal menggunakan TF-IDF dan Cosine Similarity jika ChromaDB tidak tersedia."""
    def __init__(self):
        self.chunks = []
        self.metadata = []
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.matrix = None

    def add_documents(self, chunks, metadata):
        self.chunks.extend(chunks)
        self.metadata.extend(metadata)
        if self.chunks:
            self.matrix = self.vectorizer.fit_transform(self.chunks)

    def similarity_search(self, query, k=3):
        if not self.chunks or self.matrix is None:
            return []
        
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.matrix).flatten()
        top_indices = np.argsort(similarities)[::-1][:k]
        
        results = []
        for idx in top_indices:
            results.append({
                "text": self.chunks[idx],
                "source": self.metadata[idx].get("source", "Unknown"),
                "page": self.metadata[idx].get("page", 1),
                "score": float(similarities[idx])
            })
        return results

    def save(self, filepath=FALLBACK_DB_PATH):
        data = {
            "chunks": self.chunks,
            "metadata": self.metadata
        }
        with open(filepath, 'w') as f:
            json.dump(data, f)

    def load(self, filepath=FALLBACK_DB_PATH):
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                data = json.load(f)
            self.chunks = data.get("chunks", [])
            self.metadata = data.get("metadata", [])
            if self.chunks:
                self.matrix = self.vectorizer.fit_transform(self.chunks)
            return True
        return False

# Inisialisasi global cadangan database
fallback_db = FallbackVectorStore()

def extract_pdf_chunks(pdf_path):
    """Mengekstrak teks dari PDF dan membaginya menjadi potongan teks kecil (~400 karakter)."""
    chunks = []
    metadata = []
    
    filename = os.path.basename(pdf_path)
    
    if not HAS_PYPDF:
        print(f"pypdf tidak terinstal. Menggunakan fallback teks untuk {filename}")
        return get_mock_pdf_chunks(filename)
        
    try:
        reader = pypdf.PdfReader(pdf_path)
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if not text:
                continue
                
            paragraphs = text.split('\n\n')
            for p in paragraphs:
                p_clean = p.strip().replace('\n', ' ')
                if len(p_clean) < 30:
                    continue
                
                words = p_clean.split()
                chunk_size_words = 60
                overlap_words = 15
                
                for idx in range(0, len(words), chunk_size_words - overlap_words):
                    chunk_words = words[idx : idx + chunk_size_words]
                    if len(chunk_words) < 10:
                        continue
                    chunk_text = " ".join(chunk_words)
                    chunks.append(chunk_text)
                    metadata.append({
                        "source": filename,
                        "page": page_num + 1
                    })
    except Exception as e:
        print(f"Error membaca PDF {pdf_path}: {e}. Menggunakan fallback teks.")
        return get_mock_pdf_chunks(filename)
        
    return chunks, metadata

def get_mock_pdf_chunks(filename):
    """Menyediakan potongan teks cadangan jika proses pembacaan PDF gagal/pustaka tidak ada."""
    chunks = []
    metadata = []
    
    if filename == "FAQ_Shopee.pdf":
        faq = [
            ("Koin Shopee adalah poin loyalitas resmi di platform Shopee. 1 Koin Shopee setara dengan Rp1. Pengguna dapat memperoleh Koin Shopee dengan melakukan pembelian dari penjual Shopee Mall, berpartisipasi dalam game di aplikasi, melakukan check-in harian di halaman koin, dan menulis ulasan produk dengan foto atau video. Koin Shopee tidak dapat ditukarkan dengan uang tunai dan akan kedaluwarsa dalam 3 bulan terhitung sejak bulan koin tersebut diperoleh.", 1),
            ("Untuk mengaktifkan ShopeePay, ketuk menu 'ShopeePay' di halaman utama aplikasi Shopee. Setujui Syarat Layanan, masukkan nomor telepon Anda yang terdaftar, buat PIN transaksi 6 digit yang aman, dan verifikasi akun menggunakan kode OTP SMS yang dikirimkan ke ponsel Anda. Akun yang belum terverifikasi memiliki batas saldo maksimum Rp2.000.000. Akun yang sudah terverifikasi (memerlukan unggah foto KTP dan selfie memegang KTP) dapat menikmati batas saldo hingga Rp20.000.000 serta fitur transfer dana ke rekening bank luar.", 1),
            ("Untuk mengamankan akun Anda, buat kata sandi yang kuat dan ubahlah setiap 3 bulan sekali. Aktifkan Autentikasi Dua Faktor (2FA) dan Login Biometrik. Yang terpenting, jangan pernah membagikan One-Time Password (OTP) atau PIN ShopeePay Anda kepada siapa pun, termasuk pihak yang mengaku sebagai agen Layanan Pelanggan Shopee. Staf Shopee tidak akan pernah meminta kata sandi, OTP, atau kode PIN Anda dalam keadaan apa pun.", 1)
        ]
        for text, page in faq:
            chunks.append(text)
            metadata.append({"source": filename, "page": page})
            
    elif filename == "Refund_Policy.pdf":
        refunds = [
            ("Pembeli dapat mengajukan pengembalian barang/dana dalam batas waktu tertentu setelah status pesanan berubah menjadi terkirim. Untuk produk Shopee Mall, pembeli memiliki batas waktu retur 7 hari. Untuk produk Non-Mall (Penjual Star dan penjual biasa), pembeli harus mengajukan pengembalian barang/dana dalam waktu 3 hari. Pengajuan setelah batas waktu tersebut akan ditolak otomatis oleh sistem.", 1),
            ("Sistem menerima pengajuan pengembalian barang/dana karena alasan berikut: (a) Produk tidak diterima, (b) Produk tidak lengkap atau kekurangan aksesori, (c) Produk rusak, cacat, atau tidak berfungsi, (d) Produk palsu atau tidak asli, atau (e) Pembeli menerima produk yang salah. Pengembalian dengan alasan Berubah Pikiran hanya berlaku untuk produk Shopee Mall dengan label yang masih utuh.", 1),
            ("Pembeli wajib melampirkan bukti foto yang jelas dan beresolusi tinggi yang menunjukkan: (a) Label pengiriman yang mencantumkan nomor resi, (b) Kondisi kemasan luar saat diterima, dan (c) Foto jarak dekat produk yang rusak atau salah. Video unboxing wajib dilampirkan untuk pengajuan pengembalian barang/dana dengan nilai pesanan di atas Rp500.000, atau untuk laporan kekurangan produk. Tanpa bukti video unboxing yang sah, agen Shopee berhak menolak pengajuan tersebut.", 1),
            ("Setelah pengajuan pengembalian disetujui oleh penjual atau agen mediasi Shopee, dana akan dikembalikan berdasarkan metode pembayaran awal: (a) ShopeePay: Dana dikembalikan instan (dalam 5 menit). (b) Kartu Kredit: Pengembalian dana diproses dan akan masuk ke tagihan kartu kredit dalam 7 hingga 14 hari kerja, tergantung bank penerbit kartu. (c) Transfer Bank: Pengembalian dana diproses dan dikirim ke rekening bank terdaftar dalam 2 hingga 5 hari kerja.", 1)
        ]
        for text, page in refunds:
            chunks.append(text)
            metadata.append({"source": filename, "page": page})
            
    elif filename == "Shipping_Policy.pdf":
        shipping = [
            ("Mitra kurir resmi Shopee meliputi Shopee Xpress (SPX), J&T Express, JNE Express, GrabExpress, dan GoSend. Penjual diwajibkan mengirimkan pesanan menggunakan kurir yang dipilih oleh pembeli saat checkout. Menyerahkan paket ke kurir yang tidak sesuai pesanan dilarang keras dan akan membatalkan pelacakan pengiriman.", 1),
            ("Batas waktu pengiriman dibagi menjadi beberapa kategori: (a) Pengiriman Instan / Sameday: Paket harus diambil oleh kurir dalam waktu 4 jam setelah penjual meminta pickup dan dikirimkan dalam 6 hingga 24 jam. (b) Pengiriman Reguler (SPX Regular, J&T Regular, JNE Reg): Pengiriman membutuhkan waktu 1 hingga 3 hari kerja untuk pengiriman lokal (dalam pulau Jawa), dan 3 hingga 7 hari kerja untuk luar pulau Jawa. (c) Pengiriman Hemat (Kargo/Haluan): Pengiriman membutuhkan waktu 7 hingga 14 hari kerja.", 1),
            ("Ongkos kirim dihitung secara otomatis oleh sistem berdasarkan: (a) Berat aktual paket, atau (b) Berat volumetrik (Panjang x Lebar x Tinggi dalam cm / 6000), mana saja yang lebih tinggi. Jika terdapat perbedaan antara berat yang dimasukkan penjual dengan berat yang diukur oleh kurir, penjual bertanggung jawab membayar selisihnya, yang akan dipotong otomatis dari saldo penjual.", 1),
            ("Pengiriman dikategorikan 'terlambat' jika status pelacakan tidak diperbarui selama 5 hari berturut-turut. Dalam hal ini, Agen Logistik harus menghubungi mitra kurir untuk membuka tiket investigasi. Jika tidak ada pembaruan pelacakan selama 10 hari berturut-turut, paket dinyatakan 'hilang'. Shopee otomatis mengembalikan dana penuh ke pembeli via ShopeePay, dan mengganti rugi penjual hingga Rp1.000.000.", 1)
        ]
        for text, page in shipping:
            chunks.append(text)
            metadata.append({"source": filename, "page": page})
            
    elif filename == "Seller_Guideline.pdf":
        seller = [
            ("Shopee menggunakan Sistem Poin Penalti untuk melacak kepatuhan penjual. Poin penalti dievaluasi setiap minggu. Tingkat Keterlambatan Pengiriman (Late Shipment Rate - LSR) dan Tingkat Pesanan Tidak Terselesaikan (Non-Shipment Rate - NSR) adalah metrik utamanya: (a) Late Shipment Rate (LSR): Persentase pesanan yang terlambat dikirim. Pengiriman terlambat jika penjual gagal menyerahkan barang ke kurir dalam waktu 2 hari kerja. LSR harus di bawah 15%. Jika LSR melebihi 15%, penjual mendapat 1 poin penalti.", 1),
            ("Non-Shipment Rate (NSR): Persentase pesanan yang dibatalkan oleh penjual atau otomatis oleh sistem karena kelalaian penjual. NSR harus di bawah 10%. Jika NSR melebihi 10%, penjual mendapat 1 poin penalti. Evaluasi performa denda poin ini ditinjau mingguan.", 1),
            ("Penjual dilarang menjual barang tiruan/palsu, obat resep, senjata, kembang api, produk dewasa, atau jasa terlarang. Melanggar aturan produk dilarang akan menyebabkan produk dihapus seketika. Pelanggaran berulang akan dikenakan 5 poin penalti dan pembekuan toko sementara. Penjualan produk palsu akan berakibat pada pencopotan permanen dari program Star Seller Shopee.", 1),
            ("Penjual wajib membalas chat pembeli via Shopee Chat dalam waktu 12 jam sejak pesan diterima. Sistem menghitung Persentase Chat Dibalas (CRR) berdasarkan respon yang dikirimkan. Penjual wajib mempertahankan nilai CRR minimal 75% untuk tetap memenuhi syarat sebagai Star Seller dan berpartisipasi dalam kampanye promosi Shopee.", 1)
        ]
        for text, page in seller:
            chunks.append(text)
            metadata.append({"source": filename, "page": page})
            
    return chunks, metadata

def build_vector_db():
    """Menginisialisasi dan membangun database vektor (ChromaDB atau Cadangan) dari file kebijakan PDF."""
    pdf_files = ["FAQ_Shopee.pdf", "Refund_Policy.pdf", "Shipping_Policy.pdf", "Seller_Guideline.pdf"]
    all_chunks = []
    all_metadata = []
    
    print("Membangun Vector Store...")
    for filename in pdf_files:
        pdf_path = os.path.join("data", filename)
        if os.path.exists(pdf_path):
            chunks, meta = extract_pdf_chunks(pdf_path)
            all_chunks.extend(chunks)
            all_metadata.extend(meta)
        else:
            print(f"Peringatan: File {filename} tidak ditemukan di folder data/. Pastikan sudah menjalankan inisialisasi data.")
            
    if not all_chunks:
        print("Membangun dengan data simulasi internal...")
        for filename in pdf_files:
            chunks, meta = get_mock_pdf_chunks(filename)
            all_chunks.extend(chunks)
            all_metadata.extend(meta)

    # 1. Gunakan ChromaDB + SentenceTransformers jika tersedia
    if HAS_CHROMA and HAS_TRANSFORMERS:
        try:
            client = chromadb.PersistentClient(path=CHROMA_DIR)
            
            # Reset collection jika sudah ada
            try:
                client.delete_collection("shopee_policies")
            except Exception:
                pass
                
            collection = client.create_collection("shopee_policies")
            
            # Muat model transformer lokal untuk membuat embeddings
            model = SentenceTransformer('all-MiniLM-L6-v2')
            embeddings = model.encode(all_chunks).tolist()
            
            ids = [f"doc_{i}" for i in range(len(all_chunks))]
            collection.add(
                documents=all_chunks,
                embeddings=embeddings,
                metadatas=all_metadata,
                ids=ids
            )
            print("Berhasil membangun database vektor menggunakan ChromaDB lokal!")
            
            # Simpan juga ke backup file
            fallback_db.add_documents(all_chunks, all_metadata)
            fallback_db.save()
            return True
        except Exception as e:
            print(f"ChromaDB gagal diinisialisasi: {e}. Menggunakan fallback database.")
            
    # 2. Gunakan Fallback Database Lokal
    fallback_db.add_documents(all_chunks, all_metadata)
    fallback_db.save()
    print("Berhasil membangun database cadangan menggunakan TF-IDF lokal!")
    return True

def retrieve_context(query, top_k=3):
    """Mencari potongan teks kebijakan yang paling relevan berdasarkan pertanyaan pembeli."""
    # Coba ChromaDB terlebih dahulu
    if HAS_CHROMA and HAS_TRANSFORMERS:
        try:
            if os.path.exists(CHROMA_DIR):
                client = chromadb.PersistentClient(path=CHROMA_DIR)
                collection = client.get_collection("shopee_policies")
                
                model = SentenceTransformer('all-MiniLM-L6-v2')
                query_embedding = model.encode([query]).tolist()
                
                results = collection.query(
                    query_embeddings=query_embedding,
                    n_results=top_k
                )
                
                formatted = []
                if results and 'documents' in results and len(results['documents'][0]) > 0:
                    for i in range(len(results['documents'][0])):
                        # Jarak L2 dikonversi ke perkiraan skor kedekatan (score)
                        dist = results['distances'][0][i] if 'distances' in results else 0.5
                        score = 1.0 / (1.0 + dist)
                        
                        formatted.append({
                            "text": results['documents'][0][i],
                            "source": results['metadatas'][0][i].get("source", "Unknown"),
                            "page": results['metadatas'][0][i].get("page", 1),
                            "score": score
                        })
                    return formatted
        except Exception as e:
            print(f"Gagal mencari dokumen di ChromaDB: {e}. Menggunakan fallback database.")

    # Gunakan Fallback Database
    if not fallback_db.chunks:
        fallback_db.load()
    return fallback_db.similarity_search(query, k=top_k)

def generate_local_response(query, retrieved_chunks):
    """Menghasilkan respon jawaban lokal terstruktur berdasarkan aturan pencocokan kata kunci."""
    query_lower = query.lower()
    citations = []
    
    for chunk in retrieved_chunks:
        cite = f"[{chunk['source']}, Halaman {chunk['page']}]"
        if cite not in citations:
            citations.append(cite)
            
    citations_str = " ".join(citations)
    
    # 1. Keterlambatan logistik / Paket hilang
    if any(w in query_lower for w in ["delay", "late", "arrive", "not received", "tracking", "lambat", "terlambat", "sampai", "belum terima", "tidak diterima", "lacak", "resi", "kurir", "kirim"]):
        if any(w in query_lower for w in ["lost", "missing", "hilang", "kurang"]):
            return (
                "Berdasarkan Kebijakan Pengiriman Shopee, jika status pelacakan paket Anda tidak diperbarui selama 10 hari berturut-turut, maka paket dinyatakan 'hilang'. "
                "Shopee akan secara otomatis mengembalikan dana penuh ke saldo ShopeePay Anda. Proses klaim dana hilang ini sedang kami ajukan untuk Anda. " + citations_str
            )
        else:
            return (
                "Berdasarkan SLA pengiriman resmi, pengiriman reguler (SPX, J&T, JNE) membutuhkan waktu 1-3 hari kerja untuk sesama pulau Jawa, "
                "dan 3-7 hari kerja untuk luar pulau Jawa. Jika pelacakan tidak berubah selama 5 hari berturut-turut, paket diklasifikasikan sebagai 'terlambat' "
                "dan tim kami akan segera membuka tiket investigasi kepada pihak kurir terkait. " + citations_str
            )
            
    # 2. Refund / pembatalan
    elif any(w in query_lower for w in ["refund", "money", "reimburse", "cancel", "kembali dana", "pengembalian", "batal", "uang", "cair", "tarik"]):
        if "shopeepay" in query_lower:
            return (
                "Sesuai Kebijakan Pengembalian Dana Shopee, setelah pengajuan refund Anda disetujui, dana pengembalian dari metode pembayaran ShopeePay "
                "akan dikreditkan secara instan (maksimal 5 menit) ke dalam saldo dompet ShopeePay Anda. Silakan cek mutasi saldo Anda. " + citations_str
            )
        elif any(w in query_lower for w in ["credit card", "card", "kartu kredit", "kartu"]):
            return (
                "Untuk pembayaran menggunakan Kartu Kredit, dana refund yang telah disetujui akan dikembalikan langsung ke limit kartu kredit Anda. "
                "Transaksi ini akan tercatat dalam tagihan kartu kredit dalam waktu 7 hingga 14 hari kerja, tergantung bank penerbit kartu. " + citations_str
            )
        else:
            return (
                "Waktu pengembalian dana tergantung metode pembayaran awal yang Anda pilih: ShopeePay instan (5 menit), Transfer Bank membutuhkan waktu "
                "2 hingga 5 hari kerja, dan Kartu Kredit membutuhkan waktu 7 hingga 14 hari kerja untuk masuk ke mutasi/tagihan Anda. " + citations_str
            )
            
    # 3. Tagihan ganda
    elif any(w in query_lower for w in ["double", "charge", "twice", "deducted", "ganda", "terpotong dua kali", "saldo berkurang"]):
        return (
            "Jika saldo ShopeePay atau rekening bank Anda terpotong ganda akibat kesalahan sistem saat checkout, jangan khawatir. "
            "Tim keuangan kami akan melakukan audit transaksi, dan dana kelebihan pembayaran akan otomatis dikembalikan ke saldo ShopeePay Anda dalam "
            "waktu maksimal 24 jam. Untuk transfer bank/kartu kredit, proses rekonsiliasi membutuhkan waktu 2-5 hari kerja. " + citations_str
        )
        
    # 4. Kerusakan produk / barang salah / KW palsu
    elif any(w in query_lower for w in ["wrong", "broken", "damaged", "fake", "counterfeit", "defect", "salah", "rusak", "cacat", "palsu", "tiruan", "pecah"]):
        if any(w in query_lower for w in ["video", "unboxing", "proof", "bukti"]):
            return (
                "Shopee mewajibkan pembeli melampirkan bukti unboxing untuk memproses pengembalian barang. Untuk barang berharga di atas Rp500.000 atau klaim "
                "kekurangan produk, bukti berupa video unboxing yang lengkap dan tidak terputus adalah wajib. Silakan unggah bukti video tersebut ke pengajuan Anda. " + citations_str
            )
        else:
            return (
                "Sesuai Kebijakan Shopee, pembeli dapat mengajukan retur/refund dalam waktu 7 hari setelah barang diterima untuk Shopee Mall, atau 3 hari untuk Non-Mall. "
                "Alasan pengembalian yang sah meliputi produk rusak, salah kirim, tidak lengkap, atau barang palsu. Harap lampirkan bukti foto label pengiriman "
                "dan kondisi paket. Video unboxing wajib dilampirkan untuk klaim pesanan di atas Rp500.000. " + citations_str
            )
            
    # 5. Aturan Penjual / Poin penalti
    elif any(w in query_lower for w in ["seller", "penalty", "shipment rate", "lsr", "nsr", "penjual", "toko", "penalti", "denda", "poin"]):
        return (
            "Berdasarkan Panduan Toko Penjual Shopee, penjual wajib memproses kiriman dalam waktu 2 hari kerja. Jika Tingkat Keterlambatan Pengiriman (LSR) "
            "toko Anda melebihi 15% atau Tingkat Pesanan Tidak Terselesaikan (NSR) melebihi 10% dalam satu minggu, toko Anda akan menerima denda 1 poin penalti. "
            "Menjual produk palsu akan dikenakan denda 5 poin penalti serta pembekuan toko. " + citations_str
        )
        
    # 6. Koin Shopee / Kunci akun / OTP
    elif any(w in query_lower for w in ["coins", "shopeepay", "activate", "otp", "koin", "aktifkan", "pin"]):
        if "coins" in query_lower or "koin" in query_lower:
            return (
                "Koin Shopee adalah koin loyalitas resmi di mana 1 Koin bernilai Rp1. Anda dapat menggunakannya sebagai potongan belanja hingga 25% saat checkout. "
                "Koin diperoleh dari belanja di Mall, review produk, atau game aplikasi. Masa berlaku koin adalah 3 bulan dari bulan saat diperoleh. " + citations_str
            )
        else:
            return (
                "Untuk mengaktifkan ShopeePay, buka menu ShopeePay di halaman utama, setujui syarat, masukkan nomor handphone, dan masukkan OTP. "
                "Batas saldo untuk akun belum verifikasi adalah Rp2.000.000, sedangkan akun terverifikasi (KTP & Selfie) mendapat batas saldo hingga Rp20.000.000. " + citations_str
            )
            
    # Fallback global merangkum teks dari chunk yang ditemukan
    context_summary = " ".join([c["text"] for c in retrieved_chunks[:2]])
    return (
        f"Berdasarkan kebijakan Shopee: {context_summary} Tim dukungan pelanggan kami sedang melakukan investigasi atas nomor pesanan Anda untuk bantuan lebih lanjut. "
        + citations_str
    )

def generate_response(query, retrieved_chunks, api_key=None):
    """Menghasilkan jawaban layanan pelanggan menggunakan Gemini API atau Fallback Lokal."""
    if not retrieved_chunks:
        return "Mohon maaf, saya tidak dapat menemukan kebijakan Shopee tertentu yang cocok dengan pertanyaan Anda. Biarkan saya menghubungkan Anda dengan agen langsung."
        
    # Susun teks konteks
    context_str = ""
    for idx, chunk in enumerate(retrieved_chunks):
        context_str += f"Konteks Paragraf {idx+1} [Sumber: {chunk['source']}, Halaman {chunk['page']}]:\n{chunk['text']}\n\n"
        
    # Jika API Key ada, panggil Gemini
    if api_key:
        try:
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel('gemini-1.5-flash')
            
            prompt = (
                "Anda adalah seorang agen spesialis Dukungan Pelanggan Shopee Enterprise yang profesional.\n"
                "Jawab kueri pelanggan secara ringkas dan empati, HANYA berdasarkan konteks dokumen kebijakan perusahaan yang diberikan.\n"
                "Jangan mengada-ada atau berhalusinasi. Jika jawaban tidak ada di dalam konteks kebijakan, sampaikan bahwa Anda tidak mengetahui informasi tersebut "
                "dan tawarkan untuk menyambungkan mereka dengan supervisor toko.\n\n"
                "PENTING: Anda wajib mencantumkan sumber kutipan fakta Anda menggunakan format '[Sumber: namafile.pdf, Halaman X]' "
                "tepat di akhir kalimat di mana fakta tersebut disebutkan dalam jawaban Anda.\n\n"
                "Tulis jawaban Anda dalam Bahasa Indonesia yang sopan dan terstruktur.\n\n"
                f"--- KONTEKS KEBIJAKAN PERUSAHAAN ---\n{context_str}\n"
                f"--- PERTANYAAN / KELUHAN PELANGGAN ---\n{query}\n\n"
                "Jawaban:"
            )
            
            response = model.generate_content(prompt)
            if response and response.text:
                return response.text.strip()
        except Exception as e:
            print(f"Panggilan Gemini API gagal: {e}. Beralih ke model jawaban lokal.")
            
    # Fallback ke jawaban lokal terstruktur
    return generate_local_response(query, retrieved_chunks)
