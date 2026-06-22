import os
import re
import time
import pandas as pd
import requests
import matplotlib.pyplot as plt
from bs4 import BeautifulSoup
from collections import Counter
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from dotenv import load_dotenv
from transformers import pipeline
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# Pastikan direktori output tersedia
os.makedirs('data', exist_ok=True)
os.makedirs('output', exist_ok=True)

# ---------------------------------------------------------
# KONFIGURASI
# ---------------------------------------------------------
ARTICLE_URL = "https://money.kompas.com/read/2026/06/04/113502926/dollar-hari-ini-tembus-rp-18000-ini-penyebab-rupiah-terpuruk-ke-level-terendah"
POST_URL = "https://www.instagram.com/p/DZRtrGQmbvK/?utm_source=ig_web_copy_link&igsh=NTc4MTIwNjQ2YQ=="

load_dotenv()
IG_USERNAME = os.environ.get("IG_USERNAME")
IG_PASSWORD = os.environ.get("IG_PASSWORD")

MAX_SCROLL = 150      # Sesuaikan jumlah scroll
SCROLL_PAUSE = 2

HEADERS = {"User-Agent": "Mozilla/5.0"}
UI_NOISE = {
    "like", "likes", "comment", "comments", "share", "save", "follow",
    "following", "followers", "reply", "replies", "view", "views",
    "more", "load more comments", "log in", "sign up", "explore",
    "instagram", "see translation", "hide translation", "liked by",
    "others", "view all", "view replies", "hide replies",
    "balas", "suka", "ikuti", "mengikuti", "lihat semua komentar",
    "lihat balasan", "sembunyikan balasan", "terjemahkan", "sembunyikan terjemahan",
    "dan", "lainnya", "disukai oleh", "lihat semua", "messages", "create", 
    "search", "notifications", "popular", "blog", "english", "meta verified",
    "profile", "reels", "threads"
}

# Inisialisasi Sastrawi Stopwords & Stemmer
factory_stop = StopWordRemoverFactory()
stop_words = set(factory_stop.get_stop_words())

# Tambahkan stopwords informal / gaul / filler words
custom_stops = {
    "yg", "aja", "ga", "gak", "kalo", "kalau", "buat", "kan", "sama",
    "jadi", "apa", "itu", "ini", "ada", "udah", "dari", "ke", "di",
    "dan", "untuk", "dengan", "juga", "yang", "bisa", "lebih", "paling",
    "terus", "dgn", "utk", "sih", "kok", "mah", "lah", "dong", "deh",
    "banyak", "biar", "lagi", "karna", "karena", "kita", "orang", "nya",
    "ya", "tapi", "aja", "gitu", "gak", "nggak", "enggak", "gak", "udah",
    "kalo", "karna", "krn", "klo", "tp", "yg", "aja", "jd", "jgn", "jangan",
    "buat", "bikin", "biar", "aja", "udah", "dr", "dgn", "aja", "kok",
    "sih", "nya", "pas", "emang", "suka", "bgt", "banget", "tuh", "deh",
    "doang", "dong", "kalo", "klo", "lu", "gue", "gw", "gua", "gini", "gitu",
    "gimana", "macam", "kayak", "kyk", "kek", "aja", "kali", "cuma", "pd",
    "pada", "tu", "mah", "yaudah", "nah", "terus", "trs", "aja", "lah", "aja",
    # Tambahan baru berdasarkan analisis grafik:
    "per", "bukan", "mau", "semua", "bang", "hari", "kaya", "nya"
}
stop_words.update(custom_stops)

factory_stem = StemmerFactory()
stemmer = factory_stem.create_stemmer()


# =========================================================
# BAGIAN 1: SCRAPING BERITA KOMPAS
# =========================================================
def scrape_kompas(url):
    print("\n[1] Memulai scraping berita Kompas...")
    
    # Tambahkan parameter agar Kompas menampilkan semua halaman artikel dalam satu page
    if "?page=all" not in url:
        fetch_url = url + "?page=all"
    else:
        fetch_url = url

    req = requests.get(fetch_url, headers=HEADERS)
    soup = BeautifulSoup(req.text, 'lxml')

    judul_tag = soup.find('h1', class_='read__title')
    judul = judul_tag.get_text(strip=True) if judul_tag else "Judul tidak ditemukan"

    tanggal_tag = soup.find('div', class_='read__time')
    tanggal = tanggal_tag.get_text(strip=True) if tanggal_tag else "Tanggal tidak ditemukan"

    # Ambil konten artikel utama (menghindari teks dari footer/sidebar)
    content_div = soup.find('div', class_='read__content')
    if content_div:
        paragraf_tags = content_div.find_all('p')
    else:
        paragraf_tags = soup.find_all('p')

    kumpulan_paragraf = []
    for p in paragraf_tags:
        teks = p.get_text(strip=True)
        # Filter paragraf pendek atau tautan "Baca juga"
        if len(teks.split()) > 5 and not teks.lower().startswith("baca juga"):
            kumpulan_paragraf.append(teks)

    # Simpan setiap paragraf sebagai baris data (row) terpisah
    data_berita = []
    for paragraf in kumpulan_paragraf:
        data_berita.append({
            'sumber': 'media',
            'judul': judul,
            'tanggal': tanggal,
            'url': url,
            'teks_asli': paragraf
        })
        
    df_berita = pd.DataFrame(data_berita)
    df_berita.to_csv('data/news_article.csv', index=False, encoding='utf-8-sig')
    print(f"✅ Berita discrape: {judul} ({len(df_berita)} paragraf)")
    return df_berita


# =========================================================
# BAGIAN 2: SCRAPING KOMENTAR INSTAGRAM
# =========================================================
def clean_instagram_comments(raw):
    seen = set()
    cleaned = []
    has_letters = re.compile(r"[a-zA-Z\u00C0-\u024F\u1E00-\u1EFF]{3,}", re.UNICODE)

    for text in raw:
        text = text.strip()
        text_check = re.sub(r"^@\w+\s*", "", text).strip()

        # Lewati teks yang terlalu pendek atau hanya satu kata (biasanya username atau spam)
        if len(text_check) < 4 or len(text_check.split()) < 2: continue
        
        # Lewati teks yang tidak memiliki setidaknya 1 huruf
        if not has_letters.search(text_check): continue
        
        # Lewati kata-kata UI Instagram
        if text_check.lower() in UI_NOISE: continue
        
        # Lewati pola khusus seperti "22 likes", "View all 3 replies", "1w · Edited"
        if re.search(r'^\d+\s+(likes?|suka)$', text_check, re.IGNORECASE): continue
        if re.search(r'^view all \d+ replies$', text_check, re.IGNORECASE): continue
        if re.search(r'^lihat semua \d+ balasan$', text_check, re.IGNORECASE): continue
        if re.search(r'^\d+[smhdw](\s*·\s*edited)?$', text_check, re.IGNORECASE): continue
        
        alpha_count = sum(1 for c in text_check if c.isalpha())
        if alpha_count / len(text_check) < 0.40: continue

        key = text_check.lower()
        if key in seen: continue
        seen.add(key)
        cleaned.append(text_check)
    return cleaned

def create_driver():
    options = webdriver.ChromeOptions()
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option("useAutomationExtension", False)
    options.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
    driver = webdriver.Chrome(options=options)
    driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
    return driver

def scrape_instagram(url):
    print(f"\n[2] Memulai scraping Instagram: {url}")
    driver = create_driver()
    wait = WebDriverWait(driver, 15)
    
    try:
        driver.get("https://www.instagram.com/accounts/login/")
        time.sleep(3)

        try:
            login_link = WebDriverWait(driver, 8).until(
                EC.element_to_be_clickable((By.XPATH, "//span[text()='Log in']"))
            )
            login_link.click()
            time.sleep(3)
        except Exception:
            pass

        try:
            username_input = wait.until(EC.presence_of_element_located((By.NAME, "email")))
            password_input = driver.find_element(By.NAME, "pass")
        except Exception:
            try:
                username_input = wait.until(EC.presence_of_element_located((By.NAME, "username")))
                password_input = driver.find_element(By.NAME, "password")
            except Exception:
                username_input = wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "input[aria-label='Phone number, username, or email']")))
                password_input = driver.find_element(By.CSS_SELECTOR, "input[aria-label='Password']")

        username_input.clear()
        username_input.send_keys(IG_USERNAME)
        time.sleep(0.5)
        password_input.clear()
        password_input.send_keys(IG_PASSWORD)
        time.sleep(0.5)
        password_input.send_keys(Keys.RETURN)
        time.sleep(6)
        
        try:
            not_now = WebDriverWait(driver, 6).until(
                EC.element_to_be_clickable((By.XPATH, "//button[contains(text(),'Not Now') or contains(text(),'Nanti')]"))
            )
            not_now.click()
            time.sleep(2)
        except Exception:
            pass

        print("✅ Login IG berhasil (atau dilewati).")
        driver.get(url)
        time.sleep(5)

        try:
            comment_btn = driver.find_element(By.XPATH, "//*[@aria-label='Comment' or @aria-label='Komentar' or @aria-label='Comments']")
            driver.execute_script("arguments[0].click();", comment_btn)
            time.sleep(3)
        except: pass

        scroll_attempts = 0
        no_change_count = 0
        max_no_change   = 5
        
        last_height = 0
        raw_texts_set = set()

        while scroll_attempts < MAX_SCROLL:
            # Ekstrak teks sebelum elemen dihapus dari layar oleh Virtual DOM Instagram
            soup = BeautifulSoup(driver.page_source, "html.parser")
            comment_spans = soup.select("ul span[dir='auto']")
            if not comment_spans:
                comment_spans = soup.find_all("span", dir="auto")
            if not comment_spans:
                comment_spans = soup.find_all("span")

            for span in comment_spans:
                text = span.get_text(separator=" ").strip()
                if text:
                    raw_texts_set.add(text)

            # Lakukan scroll dinamis via JavaScript setiap iterasi
            new_height = driver.execute_script("""
                let divs = document.querySelectorAll('div');
                let scrolled = false;
                let height = document.body.scrollHeight;
                for (let d of divs) {
                    if (d.getBoundingClientRect().height > 200) {
                        let style = window.getComputedStyle(d);
                        if ((style.overflowY === 'scroll' || style.overflowY === 'auto' || style.overflowY === 'overlay') && d.scrollHeight > d.clientHeight) {
                            d.scrollTop = d.scrollHeight;
                            height = d.scrollHeight;
                            scrolled = true;
                            break;
                        }
                    }
                }
                if (!scrolled) {
                    window.scrollTo(0, document.body.scrollHeight);
                }
                return height;
            """)
            time.sleep(SCROLL_PAUSE)

            # Klik tombol muat lebih banyak jika ada
            try:
                # Mencari SVG circle loading (yang kadang muncul) atau text 'Load more'
                load_more = driver.find_elements(By.XPATH, "//*[contains(text(),'Load more') or contains(text(),'Muat lebih') or contains(text(),'View')]")
                for btn in load_more:
                    if btn.is_displayed():
                        driver.execute_script("arguments[0].click();", btn)
                        time.sleep(1)
            except Exception:
                pass

            if new_height == last_height:
                no_change_count += 1
                if no_change_count >= max_no_change:
                    break
            else:
                no_change_count = 0

            last_height = new_height
            scroll_attempts += 1
            print(f"  Scroll {scroll_attempts}/{MAX_SCROLL}: terkumpul {len(raw_texts_set)} komentar mentah sementara...")

        raw_comments = list(raw_texts_set)
        cleaned = clean_instagram_comments(raw_comments)
        df_ig = pd.DataFrame({'sumber': 'instagram', 'post_url': url, 'teks_asli': cleaned})
        df_ig.to_csv('data/ig_comments_raw.csv', index=False, encoding='utf-8-sig')
        print(f"✅ Selesai scraping IG! {len(cleaned)} komentar bersih disimpan.")
        return df_ig
    finally:
        driver.quit()


# =========================================================
# BAGIAN 3: PREPROCESSING
# =========================================================
def clean_text_nlp(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    
    # 1. Stopword Removal & Basic Tokenization
    words = [w for w in text.split() if w not in stop_words]
    text_no_stop = ' '.join(words)
    
    # 2. Normalization / Stemming (mengubah ke kata dasar)
    text_stemmed = stemmer.stem(text_no_stop)
    return text_stemmed

def preprocess_data(df_news, df_ig):
    print("\n[3] Memulai preprocessing teks...")
    df_all = pd.concat([df_news[['sumber', 'teks_asli']], df_ig[['sumber', 'teks_asli']]], ignore_index=True)
    df_all['teks_bersih'] = df_all['teks_asli'].apply(clean_text_nlp)
    df_all = df_all[df_all['teks_bersih'].str.len() > 2].reset_index(drop=True)
    return df_all


# =========================================================
# BAGIAN 4: ANALISIS SENTIMEN (IndoBERT)
# =========================================================
def run_sentiment_analysis(df):
    print("\n[4] Menjalankan Analisis Sentimen dengan IndoBERT...")
    sentiment_pipeline = pipeline("text-classification", model="mdhugol/indonesia-bert-sentiment-classification")
    label_map = {'LABEL_0': 'Positif', 'LABEL_1': 'Netral', 'LABEL_2': 'Negatif'}

    def get_sentiment(text):
        try:
            result = sentiment_pipeline(text[:512])[0]
            return label_map.get(result['label'], result['label']), round(result['score'], 4)
        except:
            return 'Error', 0.0

    hasil = df['teks_bersih'].apply(get_sentiment)
    df['sentiment_label'] = hasil.apply(lambda x: x[0])
    df['sentiment_score'] = hasil.apply(lambda x: x[1])
    
    # Save final dataset
    df.to_csv('data/final_dataset_sentimen.csv', index=False, encoding='utf-8-sig')
    print("✅ Dataset final dengan sentimen disimpan di: data/final_dataset_sentimen.csv")

    # Plot Sentiment (Jumlah Asli / Counts)
    summary = df.groupby(['sumber', 'sentiment_label']).size().unstack(fill_value=0)
    
    # Pastikan kolom Negatif, Netral, Positif selalu ada agar urutan warna (Merah, Abu, Hijau) tidak salah
    for col in ['Negatif', 'Netral', 'Positif']:
        if col not in summary.columns:
            summary[col] = 0
    summary = summary[['Negatif', 'Netral', 'Positif']]
    
    # Menggunakan ax untuk menambahkan label angka pada grafik
    ax = summary.plot(kind='bar', figsize=(8, 6), color=['#e74c3c', '#95a5a6', '#2ecc71'])
    plt.title('Perbandingan Sentimen: Media vs Instagram (Jumlah Komentar/Teks)')
    plt.ylabel('Jumlah Teks (Count)')
    plt.xlabel('Sumber')
    plt.xticks(rotation=0)
    plt.legend(title='Sentimen')
    
    # Menambahkan anotasi (angka) di atas tiap bar grafik
    for container in ax.containers:
        ax.bar_label(container, padding=3)

    plt.tight_layout()
    plt.savefig('output/sentiment_comparison.png')
    plt.close()
    print("✅ Grafik sentimen disimpan: output/sentiment_comparison.png")
    return df


# =========================================================
# BAGIAN 5: ANALISIS KATA KUNCI & KESENJANGAN
# =========================================================
def analyze_keywords(df):
    print("\n[5] Menganalisis Kata Kunci (Keywords)...")
    def top_keywords(texts, n=15):
        words = ' '.join(texts.astype(str)).split()
        words = [w for w in words if len(w) > 2]
        return pd.DataFrame(Counter(words).most_common(n), columns=['word', 'frequency'])

    media_kw = top_keywords(df[df['sumber'] == 'media']['teks_bersih'])
    ig_kw = top_keywords(df[df['sumber'] == 'instagram']['teks_bersih'])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].barh(media_kw['word'][::-1], media_kw['frequency'][::-1], color='steelblue')
    axes[0].set_title('Top Kata Kunci - Media Berita')
    axes[0].set_xlabel('Frekuensi')

    axes[1].barh(ig_kw['word'][::-1], ig_kw['frequency'][::-1], color='orange')
    axes[1].set_title('Top Kata Kunci - Komentar Instagram')
    axes[1].set_xlabel('Frekuensi')

    plt.suptitle('Perbandingan Kata Kunci: Media vs Publik')
    plt.tight_layout()
    plt.savefig('output/keyword_comparison.png')
    plt.close()
    print("✅ Grafik kata kunci disimpan: output/keyword_comparison.png")
    print("\n=== PROSES SELESAI ===")

# =========================================================
# FUNGSI UTAMA (MAIN)
# =========================================================
if __name__ == "__main__":
    print("=== MEMULAI PIPELINE ANALISIS DATA ===")
    df_news = scrape_kompas(ARTICLE_URL)
    df_ig = scrape_instagram(POST_URL)
    df_clean = preprocess_data(df_news, df_ig)
    df_final = run_sentiment_analysis(df_clean)
    analyze_keywords(df_final)
    print("\nSilakan periksa folder 'data' untuk CSV dan 'output' untuk gambar grafik presentasi.")
