# Integrated Social Media Content Intelligence System (Instagram & TikTok)

Aplikasi analitik dan intelijen konten media sosial terpadu berbasis **Python, SQLite, Scikit-Learn, NetworkX, dan Streamlit (Dark Obsidian UI)** yang difokuskan pada **Instagram** dan **TikTok**.

## Arsitektur Utama & Workspace

1. **Cross-Platform Hub (Gabungan Instagram & TikTok)**
   - **Executive Bento Overview:** Ringkasan KPI median views, median Engagement Rate, tren mingguan dual-spline, kadensi hari tayang, proporsi format, dan leaderboard lintas platform berbasis standar Z-score intra-platform.
   - **Cross-Platform Clustering (PCA):** Segmentasi konten terstandarisasi (`K-Means` + proyeksi `PCA 2D`) dengan profil empiris tiap klaster.
   - **Unified Hashtag Network:** Topologi jaringan ko-okurensi hashtag lintas platform beserta metrik *degree* dan *betweenness centrality*.
   - **Integrated Report & Export:** Sintesis editorial otomatis serta ekspor CSV terpadu dan laporan eksekutif HTML.

2. **Instagram Studio (Tab Khusus Instagram)**
   - **IG Overview & Reels Analytics:** Analisis performa Reels vs Carousel, kurva jam tayang optimal, dan *sweet spot* durasi Reels.
   - **IG Performance Predictor & Simulator:** Model regresi (`log1p`) dan klasifikasi performa (`Low`/`Medium`/`High`) khusus Instagram dengan fitur pra-publikasi murni serta simulator optimasi interaktif.
   - **IG Audience Sentiment & Validation:** Analisis sentimen leksikon Bahasa Indonesia pada komentar aktual dilengkapi **Validasi Sampel Manual Interaktif (`st.data_editor`)** dan perhitungan *Agreement Rate*.
   - **IG Keywords & NMF Topics:** Ekstraksi kata kunci TF-IDF dan pemodelan topik laten NMF (otomatis nonaktif bila sampel valid `< 15` komentar).

3. **TikTok Studio (Tab Khusus TikTok)**
   - **TT Overview & Viral Velocity:** Analisis kecepatan tayangan FYP, perbandingan Short Video vs Slideshow Carousel, dan pola jam tayang.
   - **TT Performance Predictor & Simulator:** Model regresi & klasifikasi khusus TikTok serta simulator pra-publikasi.
   - **TT Virality & Share Mechanics:** Analisis rasio berbagi (*Share Rate*), kuadran `log10(Views)` vs `log10(Shares)`, dan leaderboard video paling viral dibagikan.
   - **TT Hashtag & Hook Analyzer:** Evaluasi dampak *caption hook* (tanda tanya `?`, angka `0-9`) dan sentralitas hashtag TikTok.

4. **Data, SQLite & API Pipeline**
   - **Database Audit & Model Training:** Audit integritas SQLite (`data/social_intel.db`), pemisahan ketat metrik `views`, `reach`, dan `impressions` (nilai tidak tersedia tetap `NULL`), tombol latih ulang ML, serta kontrol reset/reload dataset bawaan.
   - **Upload & Validasi CSV:** Mendukung ekspor CSV mentah Apify (Instagram & TikTok) maupun templat CSV standar dengan laporan validasi pra-simpan.
   - **Instagram & TikTok API Connector:** Pengelolaan kunci API melalui `st.secrets`, `os.environ`, atau input sesi sementara dengan tombol **Uji Koneksi API** untuk Instagram Graph API, TikTok API, dan Apify Cloud API.

## Cara Menjalankan di Windows

Ekstrak folder ZIP lalu klik dua kali **`run_windows.bat`** (atau jalankan `streamlit run app.py` di terminal).
