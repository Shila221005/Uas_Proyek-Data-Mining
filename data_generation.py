import os
import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Buat direktori data jika belum ada
os.makedirs("data", exist_ok=True)

# Definisikan konfigurasi untuk pembuatan dataset simulasi
CITIES = ["Jakarta", "Surabaya", "Bandung", "Medan", "Tangerang", "Bekasi", "Depok", "Semarang", "Makassar", "Palembang"]
CITY_PROBS = [0.40, 0.15, 0.10, 0.10, 0.08, 0.05, 0.04, 0.03, 0.03, 0.02]

PRODUCT_CATEGORIES = ["Elektronik", "Fashion", "Peralatan Rumah Tangga", "Kecantikan", "Bahan Makanan", "Olahraga"]
PRODUCT_PROBS = [0.25, 0.30, 0.15, 0.15, 0.10, 0.05]

AGENTS = ["Budi", "Siti", "Andi", "Dewi", "Rian", "Indah", "Hendra", "Lisa", "Tono", "Rina"]

# Pemetaan Kategori dan Sub-kategori
CATEGORIES = {
    "Logistik & Pengiriman": [
        "Keterlambatan Pengiriman",
        "Paket Hilang",
        "Perilaku Kurir Buruk"
    ],
    "Pengembalian & Pembayaran": [
        "Refund Tertunda",
        "Pemotongan Ganda",
        "Kendala ShopeePay"
    ],
    "Penjual & Produk": [
        "Barang Salah",
        "Produk Cacat/Rusak",
        "Produk Palsu"
    ],
    "Layanan Pelanggan": [
        "Agen Kasar",
        "Tidak Ada Respon"
    ]
}

CATEGORY_PROBS = {
    "Logistik & Pengiriman": 0.35,
    "Pengembalian & Pembayaran": 0.30,
    "Penjual & Produk": 0.25,
    "Layanan Pelanggan": 0.10
}

# Template keluhan pembeli (Customer Remarks)
COMPLAINT_TEMPLATES = {
    "Keterlambatan Pengiriman": [
        "Pesanan saya {order_id} belum sampai juga. Sudah 5 hari sejak dikirim menggunakan J&T reguler.",
        "Status pelacakan untuk pesanan {order_id} tidak diperbarui selama 4 hari terakhir. Tolong periksa.",
        "Keterangan pengiriman reguler, tapi ini sudah lewat 3 hari dari tanggal perkiraan tiba.",
        "Di mana paket saya? Kurir belum memperbarui nomor resinya.",
        "Saya sangat membutuhkan paket ini untuk ulang tahun, tetapi tertahan di gudang sortir."
    ],
    "Paket Hilang": [
        "Status pelacakan pesanan {order_id} menunjukkan sudah diterima, tetapi saya belum menerima apa pun.",
        "Status kurir 'Terkirim' tetapi foto bukti kosong dan saya ada di rumah seharian.",
        "Paket saya hilang dalam pengiriman. Pihak JNE bilang paket kemungkinan hilang. Bagaimana ini?",
        "Saya membeli HP mahal dan kurir meninggalkan paket di luar pagar. Sekarang paketnya hilang.",
        "Sistem menyelesaikan pesanan otomatis, padahal paket belum pernah saya terima."
    ],
    "Perilaku Kurir Buruk": [
        "Kurir J&T sangat tidak sopan. Dia menolak mengantarkan paket ke lantai atas.",
        "Kurir melemparkan paket melewati pagar saat hujan sehingga kotaknya basah dan rusak.",
        "Kurir tidak menelepon saya sebelum mengantarkan paket, lalu langsung menulis penerima tidak di rumah.",
        "Kurir meminta saya membayar tunai padahal saya sudah bayar pakai ShopeePay.",
        "Agen logistik tidak memeriksa KTP sebelum menyerahkan paket saya ke orang asing."
    ],
    "Refund Tertunda": [
        "Saya membatalkan pesanan {order_id} dua hari lalu, tetapi pengembalian dana belum masuk ke ShopeePay.",
        "Penjual menyetujui pengembalian barang, tetapi saya belum menerima refund kartu kredit saya.",
        "Proses refund saya macet. Statusnya masih 'Refund Sedang Diproses' selama lebih dari seminggu.",
        "Kapan saya mendapatkan refund untuk produk yang dibatalkan? Saya membayar menggunakan Transfer Bank.",
        "Saya sudah mengembalikan barang dan sudah sampai ke penjual, tetapi pengembalian dana belum dimulai."
    ],
    "Pemotongan Ganda": [
        "Saya membayar pesanan {order_id} via ShopeePay, tetapi saldo saya terpotong dua kali.",
        "Transaksi kartu kredit saya tertulis gagal, tetapi ada tagihan ganda di laporan tagihan saya.",
        "Terjadi pemotongan saldo ganda pada ShopeePay saat terjadi error saat checkout.",
        "Membayar dua kali untuk transaksi yang sama. Tolong kembalikan kelebihan pembayarannya.",
        "Aplikasi macet saat pembayaran dan sekarang saldo saya berkurang dua kali lipat dari harga pesanan."
    ],
    "Kendala ShopeePay": [
        "Saya tidak bisa melakukan top up ShopeePay. Muncul pesan error verifikasi.",
        "Akun ShopeePay saya diblokir tanpa alasan. Tolong buka blokirnya.",
        "Tidak dapat menyelesaikan verifikasi menggunakan KTP. Foto selfie selalu ditolak.",
        "Saya lupa PIN ShopeePay saya dan SMS kode reset tidak kunjung masuk.",
        "Error saat menggunakan voucher diskon ShopeePay ketika checkout."
    ],
    "Barang Salah": [
        "Saya memesan gaun warna merah tetapi menerima warna hitam. Saya ingin mengembalikan barang ini.",
        "Penjual mengirimkan model charger yang salah. Saya memesan tipe Type-C tetapi dikirim Micro-USB.",
        "Menerima produk yang sama sekali berbeda dari deskripsi di etalase toko.",
        "Dikirim ukuran XL padahal saya memesan ukuran M. Penjual tidak merespon saat saya protes.",
        "Pesanan {order_id} hanya berisi setengah dari jumlah barang yang saya beli."
    ],
    "Produk Cacat/Rusak": [
        "Layar monitor yang saya pesan retak dan tidak bisa dinyalakan.",
        "Produk sampai dengan kondisi kotak pembungkus rusak dan hancur selama pengiriman.",
        "Sepatu ini solnya lepas. Rusak dan tidak bisa dipakai sama sekali.",
        "Barang elektronik tidak berfungsi setelah diisi daya. Saya minta ganti baru atau refund.",
        "Baju yang dikirim memiliki robekan besar di bagian lengan."
    ],
    "Produk Palsu": [
        "Parfum ini pasti palsu. Kemasannya berbeda dan baunya tidak tahan lama.",
        "Penjual menulis ini sepatu Adidas resmi, tetapi aslinya KW murah. Toko penipu!",
        "Produk tidak memiliki nomor seri dan stiker hologram resmi.",
        "Saya membeli kartu memori SD Card Samsung asli, tetapi ternyata palsu dan kapasitasnya cuma 8GB bukan 128GB.",
        "Produk kosmetik ini palsu dan menyebabkan iritasi kulit setelah dipakai."
    ],
    "Agen Kasar": [
        "Agen CS Budi sangat tidak sopan saat chat dan tidak menjawab pertanyaan saya dengan benar.",
        "Agen CS menutup tiket chat saat saya masih mengetik. Pelayanan sangat buruk!",
        "Perwakilan dukungan pelanggan bersikap merendahkan dan tidak membantu menyelesaikan masalah refund saya.",
        "Agen layanan pelanggan tidak membantu dan hanya menyalin-tempel template jawaban.",
        "Agen menghina saya ketika saya mengeluh tentang keterlambatan pengiriman."
    ],
    "Tidak Ada Respon": [
        "Saya sudah mengantre di live chat selama lebih dari satu jam dan tidak ada yang merespon.",
        "CS membutuhkan waktu 2 hari untuk membalas email saya, dan tetap tidak menyelesaikan masalah.",
        "Fitur live chat dukungan selalu offline saat saya membutuhkannya.",
        "Mengirim banyak pesan ke meja bantuan, tetapi tidak ada balasan sama sekali.",
        "Saya sedang menunggu agen live chat dan aplikasi terus terputus otomatis."
    ]
}

def generate_dataset(num_records=1000):
    np.random.seed(42)
    random.seed(42)
    
    data = []
    
    # Tanggal mulai: 30 hari yang lalu
    start_date = datetime.now() - timedelta(days=30)
    
    for i in range(num_records):
        order_id = f"SPX{random.randint(10000000, 99999999)}"
        city = np.random.choice(CITIES, p=CITY_PROBS)
        product_cat = np.random.choice(PRODUCT_CATEGORIES, p=PRODUCT_PROBS)
        
        # Pemilihan kategori
        category = np.random.choice(list(CATEGORY_PROBS.keys()), p=list(CATEGORY_PROBS.values()))
        sub_cat = random.choice(CATEGORIES[category])
        
        # Keluhan Pembeli
        remark_tmpl = random.choice(COMPLAINT_TEMPLATES[sub_cat])
        remarks = remark_tmpl.format(order_id=order_id)
        
        # Waktu pelaporan keluhan
        reported_days_offset = random.uniform(0, 30)
        reported_time = start_date + timedelta(days=reported_days_offset)
        
        # Waktu penyelesaian oleh agen (Response Time)
        # Menentukan logika CSAT: respon cepat biasanya menghasilkan CSAT yang baik
        if sub_cat in ["Agen Kasar", "Tidak Ada Respon"]:
            # Layanan CS buruk
            response_hours = random.uniform(24, 120) # lambat
            csat_score = random.choice([1, 2, 3])
        elif sub_cat in ["Paket Hilang", "Produk Palsu"]:
            # Isu tingkat tinggi
            response_hours = random.uniform(12, 72)
            csat_score = random.choice([1, 2, 3, 4])
        else:
            # Masalah standar
            response_hours = random.uniform(0.5, 48)
            if response_hours <= 12:
                csat_score = random.choice([4, 5])
            else:
                csat_score = random.choice([3, 4, 5])
                
        resolved_time = reported_time + timedelta(hours=response_hours)
        survey_time = resolved_time + timedelta(hours=random.uniform(1, 24))
        
        # Nilai transaksi
        if product_cat == "Elektronik":
            price = random.uniform(1000000, 15000000)
        elif product_cat in ["Fashion", "Peralatan Rumah Tangga"]:
            price = random.uniform(150000, 1500000)
        else:
            price = random.uniform(20000, 300000)
            
        agent = random.choice(AGENTS)
        
        data.append({
            "Unique id": f"{random.randint(100000, 999999)}-{i}",
            "channel_name": random.choice(["Inbound Chat", "Inbound Call", "Email", "WhatsApp Support"]),
            "Category": category,
            "Sub-category": sub_cat,
            "Customer Remarks": remarks,
            "Order_id": order_id,
            "order_date_time": (reported_time - timedelta(days=random.randint(1, 7))).strftime("%d/%m/%Y %H:%M"),
            "Issue_reported_at": reported_time.strftime("%d/%m/%Y %H:%M"),
            "Issue_resolved_at": resolved_time.strftime("%d/%m/%Y %H:%M"),
            "Survey_response_Date": survey_time.strftime("%d-%b-%y"),
            "Customer_City": city,
            "Product_category": product_cat,
            "Item_price": round(price, 0),
            "connected_handling_time": round(random.uniform(50, 600), 0),
            "Agent_name": agent,
            "CSAT Score": csat_score
        })
        
    df = pd.DataFrame(data)
    df.to_csv("data/shopee_complaints.csv", index=False)
    print("Generated data/shopee_complaints.csv successfully!")
    return df

def generate_pdf_documents():
    """Membuat dokumen panduan PDF kebijakan Shopee dalam Bahasa Indonesia."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    except ImportError:
        print("ReportLab belum terinstal. Menunda pembuatan PDF.")
        return

    # PDF 1: FAQ_Shopee.pdf
    faq_content = [
        ("Tanya Jawab (FAQ) Pusat Bantuan Pelanggan Shopee", "title"),
        ("Pertanyaan yang Sering Diajukan", "heading1"),
        ("Pertanyaan 1: Apa itu Koin Shopee?", "heading2"),
        ("Koin Shopee adalah poin loyalitas resmi di platform Shopee. 1 Koin Shopee setara dengan Rp1. Pengguna dapat memperoleh Koin Shopee dengan melakukan pembelian dari penjual Shopee Mall, berpartisipasi dalam game di aplikasi, melakukan check-in harian di halaman koin, dan menulis ulasan produk dengan foto atau video. Anda dapat menggunakan Koin Shopee untuk mendapatkan diskon hingga 25% dari nilai transaksi Anda saat checkout. Koin Shopee tidak dapat ditukarkan dengan uang tunai dan akan kedaluwarsa dalam 3 bulan terhitung sejak bulan koin tersebut diperoleh.", "body"),
        ("Pertanyaan 2: Bagaimana cara mengaktifkan dan memverifikasi ShopeePay?", "heading2"),
        ("Untuk mengaktifkan ShopeePay, ketuk menu 'ShopeePay' di halaman utama aplikasi Shopee. Setujui Syarat Layanan, masukkan nomor telepon Anda yang terdaftar, buat PIN transaksi 6 digit yang aman, dan verifikasi akun menggunakan kode OTP SMS yang dikirimkan ke ponsel Anda. Akun yang belum terverifikasi memiliki batas saldo maksimum Rp2.000.000. Akun yang sudah terverifikasi (memerlukan unggah foto KTP dan selfie memegang KTP) dapat menikmati batas saldo hingga Rp20.000.000 serta fitur transfer dana ke rekening bank luar.", "body"),
        ("Pertanyaan 3: Bagaimana cara mengamankan akun Shopee saya?", "heading2"),
        ("To secure your account, use a strong password and change it every 3 months. Enable Two-Factor Authentication (2FA) and Biometric Login. Most importantly, never share your One-Time Password (OTP) or ShopeePay PIN with anyone, including individuals claiming to be Shopee Customer Service agents. Shopee staff will never ask for your passwords, OTP, or PIN codes under any circumstance. If you detect suspicious activity, lock your account immediately via Account Settings and contact support. (Terjemahan: Untuk mengamankan akun Anda, buat kata sandi yang kuat dan ubahlah setiap 3 bulan sekali. Aktifkan Autentikasi Dua Faktor (2FA) dan Login Biometrik. Yang terpenting, jangan pernah membagikan One-Time Password (OTP) atau PIN ShopeePay Anda kepada siapa pun, termasuk pihak yang mengaku sebagai agen Layanan Pelanggan Shopee. Staf Shopee tidak akan pernah meminta kata sandi, OTP, atau kode PIN Anda dalam keadaan apa pun. Jika Anda mendeteksi aktivitas mencurigakan, segera kunci akun Anda melalui Pengaturan Akun dan hubungi pusat bantuan.)", "body")
    ]

    # PDF 2: Refund_Policy.pdf
    refund_content = [
        ("Kebijakan Pengembalian Barang dan Dana Shopee", "title"),
        ("Prosedur Operasional Standar (SOP) Pengembalian Barang dan Dana", "heading1"),
        ("1. Batas Waktu Pengajuan Refund", "heading2"),
        ("Pembeli dapat mengajukan pengembalian barang/dana dalam batas waktu tertentu setelah status pesanan berubah menjadi terkirim. Untuk produk Shopee Mall, pembeli memiliki batas waktu retur 7 hari. Untuk produk Non-Mall (Penjual Star dan penjual biasa), pembeli harus mengajukan pengembalian barang/dana dalam waktu 3 hari. Pengajuan setelah batas waktu tersebut akan ditolak otomatis oleh sistem, dan pembeli harus menghubungi penjual secara langsung untuk negosiasi.", "body"),
        ("2. Alasan Pengembalian Barang/Dana yang Diterima", "heading2"),
        ("Sistem menerima pengajuan pengembalian barang/dana karena alasan berikut: (a) Produk tidak diterima, (b) Produk tidak lengkap atau kekurangan aksesori, (c) Produk rusak, cacat, atau tidak berfungsi, (d) Produk palsu atau tidak asli, atau (e) Pembeli menerima produk yang salah. Pengembalian dengan alasan Berubah Pikiran hanya berlaku untuk produk Shopee Mall dengan label yang masih utuh dan kemasan asli tersegel.", "body"),
        ("3. Persyaratan Dokumen Bukti", "heading2"),
        ("Pembeli wajib melampirkan bukti foto yang jelas dan beresolusi tinggi yang menunjukkan: (a) Label pengiriman yang mencantumkan nomor resi, (b) Kondisi kemasan luar saat diterima, dan (c) Foto jarak dekat produk yang rusak atau salah. Video unboxing wajib dilampirkan untuk pengajuan pengembalian barang/dana dengan nilai pesanan di atas Rp500.000, atau untuk laporan kekurangan produk. Tanpa bukti video unboxing yang sah, agen Shopee berhak menolak pengajuan tersebut.", "body"),
        ("4. Batas Waktu Penyelesaian Pengembalian Dana", "heading2"),
        ("Setelah pengajuan pengembalian disetujui oleh penjual atau agen mediasi Shopee, dana akan dikembalikan berdasarkan metode pembayaran awal: (a) ShopeePay: Dana dikembalikan instan (dalam 5 menit). (b) Kartu Kredit: Pengembalian dana diproses dan akan masuk ke tagihan kartu kredit dalam 7 hingga 14 hari kerja, tergantung bank penerbit kartu. (c) Transfer Bank: Pengembalian dana diproses dan dikirim ke rekening bank terdaftar dalam 2 hingga 5 hari kerja.", "body")
    ]

    # PDF 3: Shipping_Policy.pdf
    shipping_content = [
        ("Kebijakan Pengiriman dan Logistik Shopee", "title"),
        ("SLA Logistik dan Panduan Pengiriman", "heading1"),
        ("1. Saluran Pengiriman Resmi", "heading2"),
        ("Mitra kurir resmi Shopee meliputi Shopee Xpress (SPX), J&T Express, JNE Express, GrabExpress, dan GoSend. Penjual diwajibkan mengirimkan pesanan menggunakan kurir yang dipilih oleh pembeli saat checkout. Menyerahkan paket ke kurir yang tidak sesuai pesanan dilarang keras dan akan membatalkan pelacakan pengiriman.", "body"),
        ("2. Batas Waktu Pengiriman (SLA)", "heading2"),
        ("Batas waktu pengiriman dibagi menjadi beberapa kategori: (a) Pengiriman Instan / Sameday: Paket harus diambil oleh kurir dalam waktu 4 jam setelah penjual meminta pickup dan dikirimkan dalam 6 hingga 24 jam. (b) Pengiriman Reguler (SPX Regular, J&T Regular, JNE Reg): Pengiriman membutuhkan waktu 1 hingga 3 hari kerja untuk pengiriman lokal (dalam pulau Jawa), dan 3 hingga 7 hari kerja untuk luar pulau Jawa. (c) Pengiriman Hemat (Kargo/Haluan): Pengiriman membutuhkan waktu 7 hingga 14 hari kerja.", "body"),
        ("3. Perhitungan Ongkos Kirim", "heading2"),
        ("Ongkos kirim dihitung secara otomatis oleh sistem berdasarkan: (a) Berat aktual paket, atau (b) Berat volumetrik (Panjang x Lebar x Tinggi dalam cm / 6000), mana saja yang lebih tinggi. Jika terdapat perbedaan antara berat yang dimasukkan penjual dengan berat yang diukur oleh kurir, penjual bertanggung jawab membayar selisihnya, yang akan dipotong otomatis dari saldo penjual.", "body"),
        ("4. Paket Terlambat atau Hilang", "heading2"),
        ("Pengiriman dikategorikan 'terlambat' jika status pelacakan tidak diperbarui selama 5 hari berturut-turut. Dalam hal ini, Agen Logistik harus menghubungi mitra kurir untuk membuka tiket investigasi. Jika tidak ada pembaruan pelacakan selama 10 hari berturut-turut, paket dinyatakan 'hilang'. Shopee otomatis mengembalikan dana penuh ke pembeli via ShopeePay, dan mengganti rugi penjual hingga Rp1.000.000 atau senilai harga barang penuh jika penjual membeli asuransi pengiriman.", "body")
    ]

    # PDF 4: Seller_Guideline.pdf
    seller_content = [
        ("Panduan Penjual & Standar Kinerja Shopee", "title"),
        ("Panduan Mempertahankan Performa Toko", "heading1"),
        ("1. Sistem Poin Penalti", "heading2"),
        ("Shopee menggunakan Sistem Poin Penalti untuk melacak kepatuhan penjual. Poin penalti dievaluasi setiap minggu. Tingkat Keterlambatan Pengiriman (Late Shipment Rate - LSR) dan Tingkat Pesanan Tidak Terselesaikan (Non-Shipment Rate - NSR) adalah metrik utamanya: (a) Late Shipment Rate (LSR): Persentase pesanan yang terlambat dikirim. Pengiriman terlambat jika penjual gagal menyerahkan barang ke kurir dalam waktu 2 hari kerja. LSR harus di bawah 15%. Jika LSR melebihi 15%, penjual mendapat 1 poin penalti. (b) Non-Shipment Rate (NSR): Persentase pesanan yang dibatalkan oleh penjual atau otomatis oleh sistem karena kelalaian penjual. NSR harus di bawah 10%. Jika NSR melebihi 10%, penjual mendapat 1 poin penalti.", "body"),
        ("2. Produk yang Dilarang dan Barang Palsu", "heading2"),
        ("Penjual dilarang menjual barang tiruan/palsu, obat resep, senjata, kembang api, produk dewasa, atau jasa terlarang. Melanggar aturan produk dilarang akan menyebabkan produk dihapus seketika. Pelanggaran berulang akan dikenakan 5 poin penalti dan pembekuan toko sementara. Penjualan produk palsu akan berakibat pada pencopotan permanen dari program Star Seller Shopee.", "body"),
        ("3. Persentase Chat Dibalas (Chat Response Rate - CRR)", "heading2"),
        ("Penjual wajib membalas chat pembeli via Shopee Chat dalam waktu 12 jam sejak pesan diterima. Sistem menghitung Persentase Chat Dibalas (CRR) berdasarkan respon yang dikirimkan. Penjual wajib mempertahankan nilai CRR minimal 75% untuk tetap memenuhi syarat sebagai Star Seller dan berpartisipasi dalam kampanye promosi Shopee.", "body")
    ]

    documents = {
        "FAQ_Shopee.pdf": faq_content,
        "Refund_Policy.pdf": refund_content,
        "Shipping_Policy.pdf": shipping_content,
        "Seller_Guideline.pdf": seller_content
    }

    styles = getSampleStyleSheet()
    
    # Kustomisasi gaya
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=22,
        leading=26,
        textColor='#EE4D2D', # Oranye Shopee
        spaceAfter=15
    )
    
    h1_style = ParagraphStyle(
        'DocH1',
        parent=styles['Heading2'],
        fontSize=16,
        leading=20,
        textColor='#1e293b',
        spaceAfter=10
    )
    
    h2_style = ParagraphStyle(
        'DocH2',
        parent=styles['Heading3'],
        fontSize=12,
        leading=16,
        textColor='#EE4D2D',
        spaceBefore=10,
        spaceAfter=5
    )
    
    body_style = ParagraphStyle(
        'DocBody',
        parent=styles['BodyText'],
        fontSize=10,
        leading=14,
        textColor='#334155',
        spaceAfter=10
    )

    for filename, content in documents.items():
        filepath = os.path.join("data", filename)
        doc = SimpleDocTemplate(filepath, pagesize=letter)
        story = []
        
        for text, text_type in content:
            if text_type == "title":
                story.append(Paragraph(text, title_style))
                story.append(Spacer(1, 10))
            elif text_type == "heading1":
                story.append(Paragraph(text, h1_style))
                story.append(Spacer(1, 10))
            elif text_type == "heading2":
                story.append(Paragraph(text, h2_style))
            elif text_type == "body":
                story.append(Paragraph(text, body_style))
                story.append(Spacer(1, 5))
                
        doc.build(story)
        print(f"Generated PDF document: {filepath}")

if __name__ == "__main__":
    generate_dataset()
    generate_pdf_documents()
