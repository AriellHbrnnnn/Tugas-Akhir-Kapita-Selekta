# Sentimen Analisis: Rupiah Tembus Rp 18.000 (Media vs Instagram)

Repositori ini berisi keseluruhan *source code* untuk melakukan analisis kesenjangan narasi antara pemberitaan media massa (Kompas) dengan opini publik di media sosial (Instagram) terkait isu melemahnya nilai tukar Rupiah terhadap Dollar AS.

## Arsitektur Pipeline
1. **Data Scraping**: Mengambil teks artikel komplit dari Kompas dan mengotomatiskan penarikan komentar dari Instagram (via Selenium & BeautifulSoup).
2. **Text Preprocessing**: Normalisasi teks, pembersihan elemen antarmuka (UI Noise), penghapusan *stopword*, dan stemming menggunakan **Sastrawi**.
3. **Sentiment Analysis**: Prediksi sentimen (Positif, Netral, Negatif) pada teks bahasa Indonesia menggunakan model **IndoBERT** (`mdhugol/indonesia-bert-sentiment-classification`) dari Hugging Face Transformers.
4. **Keyword Extraction**: Ekstraksi dan perbandingan kata kunci dominan antara media massa dan publik.
5. **Data Visualization**: Menghasilkan grafik bar (*bar chart*) perbandingan sentimen dan kata kunci menggunakan Matplotlib.

## Prasyarat (Requirements)
Pastikan Anda memiliki Python 3.8+ terinstal di sistem.

Install semua dependensi yang dibutuhkan:
```bash
pip install pandas requests beautifulsoup4 selenium python-dotenv transformers torch Sastrawi lxml matplotlib
```

## Cara Menjalankan (How to Run)
1. **Konfigurasi Lingkungan (Environment)**
   Buat file `.env` di dalam folder ini dan isi dengan kredensial Instagram Anda untuk kebutuhan *scraping* (wajib karena Instagram memblokir akses tanpa login):
   ```env
   IG_USERNAME=username_instagram_anda
   IG_PASSWORD=password_instagram_anda
   ```

2. **Jalankan Script Utama**
   Jalankan file utama melalui terminal:
   ```bash
   python main_analysis.py
   ```

3. **Output yang Dihasilkan**
   Setelah proses selesai, akan terbentuk dua folder:
   - `data/`: Berisi dataset mentah dan dataset final `final_dataset_sentimen.csv` yang bersih dan sudah dilabeli sentimen.
   - `output/`: Berisi dua gambar grafik visualisasi `sentiment_comparison.png` dan `keyword_comparison.png` yang siap digunakan untuk presentasi/PPT.

## Catatan Tambahan
- Script menggunakan Chrome WebDriver secara otomatis via Selenium. Pastikan Anda memiliki *browser* Google Chrome yang terinstal di komputer.
- Jika script mengalami `TimeoutError` pada Instagram, silakan periksa koneksi internet atau sesuaikan batas tunggu (`WebDriverWait`) di dalam kode.