import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(note, src):
    cells.append(nbf.v4.new_markdown_cell(f"**Ne yapıyor / Neden?** {note.strip()}"))
    cells.append(nbf.v4.new_code_cell(src.strip()))


# ==============================================================================
# TITLE & CONFIG
# ==============================================================================
md("""
# BSM 429 Veri Madenciliği · Defter 02: Konu Modelleme ve Konu Kayması (Adım 5, g1)
**Proje:** g · Trend analizi ve konu modelleme | **Varyant:** g1 — *Konu kayması*  
**Girdi Kaynağı:** Defter `01_veri_hazirlik_adim1-3.ipynb` tarafından üretilen `data_processed/` dosyaları *(yalnızca okur, üretmez)*  
**Ortam:** Google Colab / Python 3 · `SEED = 42` · `RUN_FULL_GRID = False` (önbellekli hızlı çalışma)

> **Kapsam:** Bu defter şu ana kadar onaylanan **Adım 5** taramalarını ve ön-denetimleri içerir: 36 modelli `LDA/NMF` taraması, adil kararlılık kontrolleri (`1a/1b/1c`), konu bazında `3×%80` kararlılık (`NMF k=20` vs `k=30`), boş belge envanteri (`213k`), dondurulmuş konu payı tanımı ve olay eşleştirme kriteri, bağımsız olay terimi izleme (`5.7`) ve `followfriday` PDT pozitif kontrolü (`5.8`).  
> **Durma Noktası:** Final model seçimi ve bağımsız isimlendirme (`İsim A / İsim B`) tamamlanana kadar `konu × zaman` serisi üretilmez ve Adım 4 (OLAP) başlatılmaz.  
> **Gizlilik:** Defter çıktı hücrelerinde ham/temsilî tweet metni ve kullanıcı adı **gösterilmez.** İsimlendirme tabloları yalnızca teslim ve git dışındaki `yerel_kullanim/` klasörüne yazılır.
""")

code(
    "Bağımsız yapılandırma hücresi: Google Colab/Drive seçeneği, rastgelelik tohumu (SEED=42), kütüphane sürümlerinin yazdırılması ve sonuclar/ klasörünün hazırlanması.",
    """
import os
import sys
import re
import html
import time
import warnings
import numpy as np
import pandas as pd
import scipy
import sklearn
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore', category=FutureWarning)

# --- COLAB / YEREL YOL YAPILANDIRMASI ---
# Google Colab'da Drive kullanacaksanız aşağıdaki iki satırın yorumunu kaldırın:
# from google.colab import drive
# drive.mount('/content/drive')

BASE_DIR = '.'  # Örn. Colab Drive için: '/content/drive/MyDrive/BSM429_Proje'
OUT_DIR = os.path.join(BASE_DIR, 'sonuclar')
PROC_DIR = os.path.join(BASE_DIR, 'data_processed')
LOCAL_DIR = os.path.join(BASE_DIR, 'yerel_kullanim')

SEED = 42
RANDOM_STATE = SEED
np.random.seed(SEED)

# Önbellek bayrağı: False iken sonuclar/ önbelleğinden yükler, True iken 36 modeli baştan koşar
RUN_FULL_GRID = False

pd.set_option('display.max_columns', 20)
pd.set_option('display.width', 140)
plt.rcParams['figure.dpi'] = 120
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOCAL_DIR, exist_ok=True)

print('Ortam hazır | BASE_DIR =', os.path.abspath(BASE_DIR), '| SEED =', SEED, '| RUN_FULL_GRID =', RUN_FULL_GRID)
print(
    f'Sürümler -> Python: {sys.version.split()[0]} | '
    f'pandas: {pd.__version__} | numpy: {np.__version__} | '
    f'scikit-learn: {sklearn.__version__} | scipy: {scipy.__version__} | matplotlib: {matplotlib.__version__}'
)
"""
)

# ==============================================================================
# VERIFICATION GUARD FOR OUTPUTS OF NOTEBOOK 01
# ==============================================================================
md("""
---
## Ön Denetim · Defter 01 Çıktılarının Varlığı ve Sağlama Tablosu
Bu defter `data_processed/` dosyalarını **üretmez, yalnızca okur.** Devam etmeden önce `01_veri_hazirlik_adim1-3.ipynb` çıktılarının eksiksiz olduğunu ve satır sayılarının beklenen sağlama tablosuyla birebir uyuştuğunu doğrularız; uyuşmazlık varsa yürütme durdurulur.

> *(Not: `user_gid` alfabetik sıralı deterministik eşlemeye (`sorted`) düzeltildikten sonra `ana eğitim+CV` ve `test kasası` satır sayıları sırasıyla **`130.848`** ve **`32.751`** olmuştur; toplam yine `163.599`'dur ve kullanıcı çakışması `0`'dır.)*
""")

code(
    "Defter 01 çıktı dosyalarının varlığını, beklenen satır sayılarını ve eğitim/test kullanıcı çakışmamasını doğrular; uyuşmazlıkta açık uyarı verip durur.",
    """
beklenen_dosyalar = [
    ('master_200k.csv', 'Ana alt küme', 213998),
    ('topic_50k.csv', 'Konu taraması alt örneği', 49993),
    ('cluster_15k.csv', 'Kümeleme alt örneği', 14981),
    ('prep_all_200k.csv', 'Temiz ana küme', 213496),
    ('clf_main_6apr_15jun.csv', '6 Nis–15 Haz ana sınıflandırma', 163599),
    ('shift_jun16.csv', 'Kayma testi A (16 Haz)', 4989),
    ('shift_jun17_25.csv', 'Kayma testi B (17–25 Haz)', 44908),
]

eksik_dosyalar = [os.path.join(PROC_DIR, fn) for fn, _, _ in beklenen_dosyalar if not os.path.exists(os.path.join(PROC_DIR, fn))]
if eksik_dosyalar:
    print('HATA: Defter 01 çıktıları eksik! Önce 01_veri_hazirlik_adim1-3.ipynb çalıştırılmalı:')
    for p in eksik_dosyalar:
        print('  EKSIK ->', p)
    raise FileNotFoundError(f'Eksik veri dosyaları: {eksik_dosyalar}')

dogrulama_satirlari = []
hatalar = []
loaded_meta = {}
for fn, tanim, beklenen in beklenen_dosyalar:
    fpath = os.path.join(PROC_DIR, fn)
    df_chk = pd.read_csv(fpath, keep_default_na=False)
    gercek = len(df_chk)
    uyum = (gercek == beklenen)
    dogrulama_satirlari.append({'Dosya': fn, 'Tanım': tanim, 'Beklenen': beklenen, 'Gerçek': gercek, 'Durum': 'TAMAM' if uyum else 'UYUŞMAZLIK'})
    if not uyum:
        hatalar.append(f'{fn}: beklenen={beklenen:,}, gercek={gercek:,}')
    if fn in {'clf_main_6apr_15jun.csv', 'topic_50k.csv', 'prep_all_200k.csv'}:
        loaded_meta[fn] = df_chk

df_clf_chk = loaded_meta['clf_main_6apr_15jun.csv']
n_train_val = int((df_clf_chk['split_user'] == 'train_val').sum())
n_test_kasa = int((df_clf_chk['split_user'] == 'test').sum())
n_time_tr = int((df_clf_chk['split_time'] == 'time_train').sum())
n_time_te = int((df_clf_chk['split_time'] == 'time_test').sum())
overlap_u = len(
    set(df_clf_chk.loc[df_clf_chk['split_user'] == 'train_val', 'user_gid'])
    & set(df_clf_chk.loc[df_clf_chk['split_user'] == 'test', 'user_gid'])
)

alt_kontroller = [
    ('Ana eğitim+CV (%80 gruplu)', 130848, n_train_val),
    ('Ana test kasası (%20 gruplu)', 32751, n_test_kasa),
    ('Zaman deneyi eğitim (6 Nis–31 May)', 118716, n_time_tr),
    ('Zaman deneyi test (1–15 Haz)', 44883, n_time_te),
    ('Eğitim/Test kullanıcı çakışması', 0, overlap_u),
]
for ad, bkl, grc in alt_kontroller:
    uyum = (grc == bkl)
    dogrulama_satirlari.append({'Dosya': 'clf_main_6apr_15jun.csv', 'Tanım': ad, 'Beklenen': bkl, 'Gerçek': grc, 'Durum': 'TAMAM' if uyum else 'UYUŞMAZLIK'})
    if not uyum:
        hatalar.append(f'{ad}: beklenen={bkl:,}, gercek={grc:,}')

print('=== DEFTER 01 ÇIKTI SAĞLAMA TABLOSU ===')
print(pd.DataFrame(dogrulama_satirlari).to_string(index=False))

if hatalar:
    raise RuntimeError('SAĞLAMA HATASI! Sayılar uyuşmuyor, çalıştırma durduruldu: ' + ' | '.join(hatalar))

df_topic_50k = loaded_meta['topic_50k.csv']
df_prep = loaded_meta['prep_all_200k.csv']
del loaded_meta, df_clf_chk
print('\\nTüm sağlama kontrolleri TAMAM. Defter 02 salt okunur veri ile devam ediyor.')
"""
)

# ==============================================================================
# STEP 5: TOPIC MODELING & TOPIC DRIFT (g1 - MANDATORY)
# ==============================================================================
md("""
---
## Adım 5 · Konu Modelleme ve Konu Kayması Taraması (g1 — Zorunlu)

Bu adımda `topic_50k` alt örneği (`49.862` temiz `text_topic` satırı → `39.889` eğitim / `9.973` held-out) üzerinde şu tam taramayı yürütüyoruz:
- **6 konu sayısı:** `k = 5, 8, 10, 15, 20, 30`
- **2 algoritma:** `LDA` (`CountVectorizer`, `learning_method='batch'`, `max_iter=20`) ve `NMF` (`TfidfVectorizer`, `init='nndsvda'`)
- **3 durak kelime listesi:** `Minimum`, `Standart (ENGLISH_STOP_WORDS)` ve `Genişletilmiş Twitter`
- **Önbellek bayrağı (`RUN_FULL_GRID`):** `False` iken sonuçları `sonuclar/` önbelleğinden saniyeler içinde yükler; `True` iken 36 modelli ızgarayı baştan çalıştırır.

### 5.1. Ölçütlerin Tanımı (Held-out NPMI, Çeşitlilik ve Perplexity)
- **Coherence (Held-out NPMI, üst 10 kelime):** `gensim` kullanmadan, modelin hiç görmediği **held-out belgelerde (`9.973` tweet)** her konunun ilk 10 kelimesindeki 45 kelime çiftinin belge-eş-oluşumundan hesaplanır ($\in [-1, +1]$).
- **Konu Çeşitliliği:** Tüm konulardaki $k \\times 10$ üst kelimenin benzersizlik oranı ($\in (0, 1]$).
- **Held-out Perplexity (Yalnızca LDA):** Ayrılmış `t50_ho` kümesinde hesaplanır. **Yalnızca aynı durak listesi içinde `k` değerleri arasında** yorumlanır.
""")

code(
    "Üç durak kelime listesini hedef (target) bilgisine hiç bakmadan donduruyor, min_df=10 ve max_df=0.50 ile sözlük boyutlarını tabloluyoruz.",
    """
GRID_CACHE_CSV = os.path.join(OUT_DIR, 'adim5_grid_sonuclari.csv')
TOPWORDS_CACHE_CSV = os.path.join(OUT_DIR, 'adim5_top_words.csv')

df_t50 = df_topic_50k.copy()
df_t50['text_topic'] = (
    df_t50['text'].astype(str)
    .map(html.unescape)
    .str.replace(r'https?://\\S+|www\\.\\S+', ' ', regex=True)
    .str.replace(r'@\\w+', ' ', regex=True)
    .str.lower()
    .str.replace(r'[^a-z\\s]', ' ', regex=True)
    .str.replace(r'\\s+', ' ', regex=True)
    .str.strip()
)
df_t50 = df_t50[df_t50['text_topic'] != ''].reset_index(drop=True)

t50_tr, t50_ho = train_test_split(
    df_t50, test_size=0.20, random_state=RANDOM_STATE, stratify=df_t50['day']
)

# 1) MİNİMUM DURAK LİSTESİ (temel bağlaç/zamir/yardımcı fiiller)
STOP_MIN = sorted([
    'a', 'an', 'and', 'are', 'at', 'be', 'but', 'by', 'for', 'from',
    'had', 'has', 'have', 'he', 'i', 'if', 'in', 'is', 'it', 'my',
    'of', 'on', 'or', 'she', 'that', 'the', 'they', 'this', 'to',
    'was', 'were', 'with', 'you', 'your'
])

# 2) STANDART DURAK LİSTESİ (sklearn ENGLISH_STOP_WORDS aynen)
STOP_STD = sorted(list(ENGLISH_STOP_WORDS))

# 3) GENİŞLETİLMİŞ TWITTER LİSTESİ: Standart - {bill, fire, system, cry, show} + Twitter dolguları (target'sız)
KURTARILAN_ICERIK = {'bill', 'fire', 'system', 'cry', 'show'}
TWITTER_DOLGULARI = sorted([
    'ain', 'aint', 'aren', 'arent', 'cant', 'couldn', 'couldnt', 'did', 'didn', 'didnt',
    'doesn', 'doesnt', 'don', 'dont', 'em', 'hasn', 'hasnt', 'haven', 'havent',
    'hes', 'id', 'ill', 'im', 'isn', 'isnt', 'ive', 'll', 'shes', 'shouldn', 'shouldnt',
    'thats', 'theyre', 've', 'wasn', 'wasnt', 'weren', 'werent', 'whats', 'won', 'wont',
    'wouldn', 'wouldnt', 'youre',
    'ah', 'amp', 'btw', 'come', 'doing', 'getting', 'going', 'gonna', 'got', 'gotta',
    'gt', 'haha', 'hahaha', 'having', 'hey', 'hi', 'idk', 'just', 'know', 'let', 'like',
    'little', 'lol', 'looking', 'lt', 'make', 'man', 'nah', 'oh', 'ok', 'okay', 'omg',
    'pls', 'plz', 'quot', 'really', 'right', 'rt', 'say', 'smh', 'tbh', 'thing', 'things',
    'think', 'thx', 'tweet', 'tweets', 'twitter', 'uh', 'um', 'ur', 'wanna', 'want',
    'way', 'ya', 'yeah', 'yep', 'yes', 'yo'
])
STOP_TWITTER = sorted((set(ENGLISH_STOP_WORDS) - KURTARILAN_ICERIK) | set(TWITTER_DOLGULARI))

stop_listeleri = {
    'Minimum': STOP_MIN,
    'Standart': STOP_STD,
    'Genişletilmiş Twitter': STOP_TWITTER
}

print('=== DURAK LİSTELERİ ÖZETİ (DONDURULMUŞ) ===')
print(f'Minimum ({len(STOP_MIN)} kelime):', ', '.join(STOP_MIN))
print(f'Standart: sklearn ENGLISH_STOP_WORDS ({len(STOP_STD)} kelime)')
print(f'Genişletilmiş Twitter ({len(STOP_TWITTER)} kelime): Standart - {sorted(KURTARILAN_ICERIK)} + {len(TWITTER_DOLGULARI)} Twitter dolgusu')
print('Twitter dolguları:', ', '.join(TWITTER_DOLGULARI))

vocab_ozet = []
for ad, slist in stop_listeleri.items():
    cv_tmp = CountVectorizer(stop_words=slist, min_df=10, max_df=0.50)
    X_tmp = cv_tmp.fit_transform(t50_tr['text_topic'])
    vocab_ozet.append({
        'Durak Listesi': ad,
        'Durak Kelime Sayısı': len(slist),
        'Eğitim Belgesi': X_tmp.shape[0],
        'Sözlük Boyutu (min_df=10, max_df=0.50)': X_tmp.shape[1],
        'Boş Kalan Eğitim Tweeti': int((X_tmp.sum(axis=1).A1 == 0).sum())
    })
print('\\n' + pd.DataFrame(vocab_ozet).to_string(index=False))
"""
)

md("""
> **`min_df=10` ve `max_df=0.50` Gerekçesi:** `39.889` eğitim tweet'i içinde `min_df=10` eşiği belgelerin `%0,025`'inden azında geçen yazım hatalarını ve tekil gürültüyü eler; `max_df=0.50` ise tweet'lerin yarısından fazlasında geçen sözcükleri dışlar.
""")

code(
    "36 modelli tam taramayı (6 k x 2 yöntem x 3 durak listesi) çalıştırıyor veya RUN_FULL_GRID=False iken sonuclar/ önbelleğinden yüklüyoruz.",
    """
def hesapla_heldout_npmi(topic_word_indices, cooc_matrix, doc_freq, n_docs):
    topic_scores = []
    for word_idxs in topic_word_indices:
        pair_scores = []
        m = len(word_idxs)
        for a in range(m):
            i = word_idxs[a]
            p_i = (doc_freq[i] + 1.0) / n_docs
            for b in range(a + 1, m):
                j = word_idxs[b]
                p_j = (doc_freq[j] + 1.0) / n_docs
                p_ij = (cooc_matrix[i, j] + 1.0) / n_docs
                pmi = np.log(p_ij / (p_i * p_j))
                npmi = pmi / (-np.log(p_ij))
                pair_scores.append(npmi)
        topic_scores.append(np.mean(pair_scores))
    return float(np.mean(topic_scores))

def hesapla_cesitlilik(topic_word_indices, k):
    tum = [w for tw in topic_word_indices for w in tw]
    return len(set(tum)) / float(k * 10)

k_degerleri = [5, 8, 10, 15, 20, 30]

if (not RUN_FULL_GRID) and os.path.exists(GRID_CACHE_CSV) and os.path.exists(TOPWORDS_CACHE_CSV):
    df_grid = pd.read_csv(GRID_CACHE_CSV)
    df_topwords = pd.read_csv(TOPWORDS_CACHE_CSV)
    print(f'Önbellekten yüklendi: {len(df_grid)} model ({GRID_CACHE_CSV}). Baştan koşmak için RUN_FULL_GRID=True yapın.')
else:
    print('Tam 36 modelli ızgara başlatılıyor...', flush=True)
    grid_rows = []
    topword_rows = []
    t_grid_start = time.perf_counter()
    sayac = 0

    for stop_ad, slist in stop_listeleri.items():
        cv = CountVectorizer(stop_words=slist, min_df=10, max_df=0.50)
        X_tr_cv = cv.fit_transform(t50_tr['text_topic'])
        X_ho_cv = cv.transform(t50_ho['text_topic'])
        vocab = cv.get_feature_names_out()

        tf = TfidfVectorizer(stop_words=slist, min_df=10, max_df=0.50)
        X_tr_tf = tf.fit_transform(t50_tr['text_topic'])

        B_ho = (X_ho_cv > 0).astype(np.int32)
        cooc_ho = (B_ho.T @ B_ho).toarray()
        dfreq_ho = np.diag(cooc_ho).astype(np.float64)
        n_ho = float(X_ho_cv.shape[0])

        for k in k_degerleri:
            sayac += 1
            t0 = time.perf_counter()
            nmf = NMF(n_components=k, init='nndsvda', max_iter=300, random_state=RANDOM_STATE)
            nmf.fit(X_tr_tf)
            sure_nmf = time.perf_counter() - t0

            top10_nmf = [np.argsort(comp)[::-1][:10] for comp in nmf.components_]
            top15_nmf = [np.argsort(comp)[::-1][:15] for comp in nmf.components_]
            npmi_nmf = hesapla_heldout_npmi(top10_nmf, cooc_ho, dfreq_ho, n_ho)
            div_nmf = hesapla_cesitlilik(top10_nmf, k)

            grid_rows.append({
                'durak_listesi': stop_ad, 'yontem': 'NMF', 'k': k,
                'sozluk_boyutu': len(vocab), 'npmi_coherence': round(npmi_nmf, 4),
                'konu_cesitliligi': round(div_nmf, 4), 'heldout_perplexity': np.nan,
                'sure_sn': round(sure_nmf, 2)
            })
            for t_i, idxs in enumerate(top15_nmf):
                topword_rows.append({
                    'durak_listesi': stop_ad, 'yontem': 'NMF', 'k': k,
                    'konu_no': t_i, 'ust_15_kelime': ', '.join(vocab[idxs])
                })

            sayac += 1
            t0 = time.perf_counter()
            lda = LatentDirichletAllocation(
                n_components=k, max_iter=20, learning_method='batch', random_state=RANDOM_STATE, n_jobs=1
            )
            lda.fit(X_tr_cv)
            perp_lda = lda.perplexity(X_ho_cv)
            sure_lda = time.perf_counter() - t0

            top10_lda = [np.argsort(comp)[::-1][:10] for comp in lda.components_]
            top15_lda = [np.argsort(comp)[::-1][:15] for comp in lda.components_]
            npmi_lda = hesapla_heldout_npmi(top10_lda, cooc_ho, dfreq_ho, n_ho)
            div_lda = hesapla_cesitlilik(top10_lda, k)

            grid_rows.append({
                'durak_listesi': stop_ad, 'yontem': 'LDA', 'k': k,
                'sozluk_boyutu': len(vocab), 'npmi_coherence': round(npmi_lda, 4),
                'konu_cesitliligi': round(div_lda, 4), 'heldout_perplexity': round(float(perp_lda), 1),
                'sure_sn': round(sure_lda, 2)
            })
            for t_i, idxs in enumerate(top15_lda):
                topword_rows.append({
                    'durak_listesi': stop_ad, 'yontem': 'LDA', 'k': k,
                    'konu_no': t_i, 'ust_15_kelime': ', '.join(vocab[idxs])
                })

            pd.DataFrame(grid_rows).to_csv(GRID_CACHE_CSV, index=False)
            if time.perf_counter() - t_grid_start > 2700:
                raise RuntimeError('45 dk güvenlik sınırı aşıldı.')

    df_grid = pd.DataFrame(grid_rows)
    df_topwords = pd.DataFrame(topword_rows)
    df_grid.to_csv(GRID_CACHE_CSV, index=False)
    df_topwords.to_csv(TOPWORDS_CACHE_CSV, index=False)

print('\\n=== 36 MODELLİ TARAMA SONUÇ TABLOSU ===')
cols_tbl = ['k', 'yontem', 'durak_listesi', 'npmi_coherence', 'konu_cesitliligi', 'heldout_perplexity', 'sozluk_boyutu', 'sure_sn']
print(df_grid.sort_values(['durak_listesi', 'yontem', 'k'])[cols_tbl].to_string(index=False))
print('\\nNOT: Sözlük boyutları farklı olduğu için NPMI ve Perplexity yalnızca aynı durak listesi içinde yorumlanır.')

print('\\n=== ÖNE ÇIKAN: NMF · Genişletilmiş Twitter (k = 10, 15, 20, 30) ===')
nmf_tw_sub = df_grid[(df_grid['durak_listesi'] == 'Genişletilmiş Twitter') & (df_grid['yontem'] == 'NMF') & (df_grid['k'].isin([10, 15, 20, 30]))].sort_values('k')
print(nmf_tw_sub[cols_tbl].to_string(index=False))
"""
)

code(
    "36 modelin Held-out NPMI Coherence, Konu Çeşitliliği ve LDA Held-out Perplexity eğrilerini sonuclar/adim5_grid_karsilastirma.png olarak kaydediyoruz.",
    """
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
renkler = {'Minimum': '#d62728', 'Standart': '#1f77b4', 'Genişletilmiş Twitter': '#2ca02c'}

ax = axes[0]
for s_ad, renk in renkler.items():
    sub_n = df_grid[(df_grid['durak_listesi'] == s_ad) & (df_grid['yontem'] == 'NMF')].sort_values('k')
    sub_l = df_grid[(df_grid['durak_listesi'] == s_ad) & (df_grid['yontem'] == 'LDA')].sort_values('k')
    ax.plot(sub_n['k'], sub_n['npmi_coherence'], 'o-', color=renk, label=f'{s_ad} (NMF)')
    ax.plot(sub_l['k'], sub_l['npmi_coherence'], 's--', color=renk, alpha=0.7, label=f'{s_ad} (LDA)')
ax.set_title('Held-out NPMI Coherence (Yüksek = Daha Tutarlı)')
ax.set_xlabel('Konu Sayısı (k)')
ax.set_ylabel('Ortalama NPMI (Üst 10 Kelime)')
ax.set_xticks(k_degerleri)
ax.legend(fontsize=7.5, loc='best')

ax = axes[1]
for s_ad, renk in renkler.items():
    sub_n = df_grid[(df_grid['durak_listesi'] == s_ad) & (df_grid['yontem'] == 'NMF')].sort_values('k')
    sub_l = df_grid[(df_grid['durak_listesi'] == s_ad) & (df_grid['yontem'] == 'LDA')].sort_values('k')
    ax.plot(sub_n['k'], sub_n['konu_cesitliligi'], 'o-', color=renk, label=f'{s_ad} (NMF)')
    ax.plot(sub_l['k'], sub_l['konu_cesitliligi'], 's--', color=renk, alpha=0.7, label=f'{s_ad} (LDA)')
ax.set_title('Konu Çeşitliliği (Benzersiz Üst 10 Kelime Oranı)')
ax.set_xlabel('Konu Sayısı (k)')
ax.set_ylabel('Çeşitlilik Oranı')
ax.set_ylim(0, 1.05)
ax.set_xticks(k_degerleri)
ax.legend(fontsize=7.5, loc='best')

ax = axes[2]
for s_ad, renk in renkler.items():
    sub_l = df_grid[(df_grid['durak_listesi'] == s_ad) & (df_grid['yontem'] == 'LDA')].sort_values('k')
    ax.plot(sub_l['k'], sub_l['heldout_perplexity'], 's--', color=renk, label=f'{s_ad} (LDA)')
ax.set_title('LDA Held-out Perplexity\\n(Yalnız Aynı Liste İçinde k Kıyaslanır)')
ax.set_xlabel('Konu Sayısı (k)')
ax.set_ylabel('Held-out Perplexity')
ax.set_xticks(k_degerleri)
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'adim5_grid_karsilastirma.png'), dpi=150)
plt.show()
"""
)

md("""
### 5.2. Aday Modellerin Seçim Kuralı ve Adil Kararlılık Kontrolleri
- **`LDA · Genişletilmiş Twitter · k=20`**: En yüksek çeşitlilik (`0.9800`) ve yüksek `NPMI` (`0.1485`).
- **`LDA · Genişletilmiş Twitter · k=30`**: En yüksek `NPMI` (`0.1802`) ve `0.9733` çeşitlilik.
- **`NMF · Genişletilmiş Twitter · k=20`**: `k=20`'de LDA ile doğrudan yöntem kıyaslaması (`NPMI=0.1341`, çeşitlilik `0.6100`).

#### Adil Kararlılık Kontrolleri (`k=20`, `Genişletilmiş Twitter`)
`sklearn 1.7.2` kaynak kodu (`_initialize_nmf`) incelemesine göre `init='nndsvda'` başlatmasında `random_state` yalnızca `_randomized_svd` adımını etkiler, sıfır doldurma ve `solver='cd'` (`shuffle=False`) deterministiktir. Bu nedenle üç adil kontrol yürütülür:
1. **`1a`:** `NMF init='nndsvda'` vs `init='random'` (3 tohum: `42, 123, 999`).
2. **`1b`:** Aynı tam eğitim sözlüğü (`2.980` terim) üzerinde `3×%80` veri alt örneklemesi (`NMF` vs `LDA`).
3. **`1c`:** `LDA` yakınsama kontrolü (`max_iter=20` vs `60`).
""")

code(
    "Aday kararlılığını (adim5_stability.csv) ve k=20 adil kararlılık kontrollerini (adim5_stability_adil.csv) sonuclar/ önbelleğinden yükler veya RUN_FULL_GRID=True iken baştan hesaplar.",
    """
STAB_CACHE_CSV = os.path.join(OUT_DIR, 'adim5_stability.csv')
ADIL_STAB_CSV = os.path.join(OUT_DIR, 'adim5_stability_adil.csv')

adaylar = [
    ('Genişletilmiş Twitter', 'LDA', 20),
    ('Genişletilmiş Twitter', 'LDA', 30),
    ('Genişletilmiş Twitter', 'NMF', 20),
]
tohumlar = [42, 123, 999]

def jaccard_eslesme(sets_a, sets_b):
    k = len(sets_a)
    mat = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            inter = len(sets_a[i] & sets_b[j])
            union = len(sets_a[i] | sets_b[j])
            mat[i, j] = inter / union if union > 0 else 0.0
    r_ind, c_ind = linear_sum_assignment(-mat)
    return float(mat[r_ind, c_ind].mean())

slist_tw = stop_listeleri['Genişletilmiş Twitter']
cv_tw = CountVectorizer(stop_words=slist_tw, min_df=10, max_df=0.50)
X_tr_tw_cv = cv_tw.fit_transform(t50_tr['text_topic'])
X_ho_tw_cv = cv_tw.transform(t50_ho['text_topic'])
vocab_tw = cv_tw.get_feature_names_out()

tf_tw = TfidfVectorizer(stop_words=slist_tw, min_df=10, max_df=0.50)
X_tr_tw_tf = tf_tw.fit_transform(t50_tr['text_topic'])

B_ho_tw = (X_ho_tw_cv > 0).astype(np.int32)
cooc_ho_tw = (B_ho_tw.T @ B_ho_tw).toarray()
dfreq_ho_tw = np.diag(cooc_ho_tw).astype(np.float64)
n_ho_tw = float(X_ho_tw_cv.shape[0])

if (not RUN_FULL_GRID) and os.path.exists(STAB_CACHE_CSV):
    df_stab = pd.read_csv(STAB_CACHE_CSV)
else:
    stab_rows = []
    for stop_ad, yontem, k in adaylar:
        seed_topic_sets = {}
        t_s0 = time.perf_counter()
        for sd in tohumlar:
            if yontem == 'LDA':
                mdl = LatentDirichletAllocation(n_components=k, max_iter=20, learning_method='batch', random_state=sd, n_jobs=1).fit(X_tr_tw_cv)
            else:
                mdl = NMF(n_components=k, init='nndsvda', max_iter=300, random_state=sd).fit(X_tr_tw_tf)
            seed_topic_sets[sd] = [set(vocab_tw[np.argsort(comp)[::-1][:15]]) for comp in mdl.components_]
        skorlar = [jaccard_eslesme(seed_topic_sets[a], seed_topic_sets[b]) for a, b in [(42, 123), (42, 999), (123, 999)]]
        stab_rows.append({
            'aday_model': f'{yontem} ({stop_ad}, k={k})', 'yontem': yontem, 'k': k,
            'j_42_123': round(skorlar[0], 4), 'j_42_999': round(skorlar[1], 4), 'j_123_999': round(skorlar[2], 4),
            'kararlilik_ort': round(float(np.mean(skorlar)), 4), 'kararlilik_std': round(float(np.std(skorlar, ddof=1)), 4),
            'sure_sn': round(time.perf_counter() - t_s0, 1)
        })
    df_stab = pd.DataFrame(stab_rows)
    df_stab.to_csv(STAB_CACHE_CSV, index=False)

if (not RUN_FULL_GRID) and os.path.exists(ADIL_STAB_CSV):
    df_adil = pd.read_csv(ADIL_STAB_CSV)
    print(f'Adil kararlılık kontrolleri önbellekten yüklendi: {ADIL_STAB_CSV}')
else:
    adil_rows = []
    for init_m in ['nndsvda', 'random']:
        t0 = time.perf_counter()
        sets_by_seed = {}
        npmi_s42, div_s42 = np.nan, np.nan
        for sd in tohumlar:
            mdl = NMF(n_components=20, init=init_m, max_iter=300, random_state=sd).fit(X_tr_tw_tf)
            sets_by_seed[sd] = [set(vocab_tw[np.argsort(comp)[::-1][:15]]) for comp in mdl.components_]
            if sd == 42:
                top10 = [np.argsort(comp)[::-1][:10] for comp in mdl.components_]
                npmi_s42 = hesapla_heldout_npmi(top10, cooc_ho_tw, dfreq_ho_tw, n_ho_tw)
                div_s42 = hesapla_cesitlilik(top10, 20)
        j_list = [jaccard_eslesme(sets_by_seed[a], sets_by_seed[b]) for a, b in [(42, 123), (42, 999), (123, 999)]]
        adil_rows.append({
            'kontrol': '1a_tohum_duyarliligi', 'model': f'NMF (init={init_m}, k=20)',
            'eslesme_1': round(j_list[0], 4), 'eslesme_2': round(j_list[1], 4), 'eslesme_3': round(j_list[2], 4),
            'jaccard_ort': round(float(np.mean(j_list)), 4), 'jaccard_std': round(float(np.std(j_list, ddof=1)), 4),
            'heldout_npmi': round(npmi_s42, 4), 'cesitlilik': round(div_s42, 4), 'heldout_perplexity': np.nan,
            'sure_sn': round(time.perf_counter() - t0, 1)
        })

    rng_sub = np.random.RandomState(RANDOM_STATE)
    n_tr = X_tr_tw_cv.shape[0]
    sub_size = int(round(0.80 * n_tr))
    sub_indices = [rng_sub.choice(n_tr, size=sub_size, replace=False) for _ in range(3)]
    for yontem in ['NMF', 'LDA']:
        t0 = time.perf_counter()
        sets_sub = []
        for idx_sub in sub_indices:
            if yontem == 'NMF':
                mdl = NMF(n_components=20, init='nndsvda', max_iter=300, random_state=RANDOM_STATE).fit(X_tr_tw_tf[idx_sub])
            else:
                mdl = LatentDirichletAllocation(n_components=20, max_iter=20, learning_method='batch', random_state=RANDOM_STATE, n_jobs=1).fit(X_tr_tw_cv[idx_sub])
            sets_sub.append([set(vocab_tw[np.argsort(comp)[::-1][:15]]) for comp in mdl.components_])
        j_sub = [jaccard_eslesme(sets_sub[a], sets_sub[b]) for a, b in [(0, 1), (0, 2), (1, 2)]]
        adil_rows.append({
            'kontrol': '1b_veri_alt_ornek_80pct', 'model': f'{yontem} (k=20, 3x%80)',
            'eslesme_1': round(j_sub[0], 4), 'eslesme_2': round(j_sub[1], 4), 'eslesme_3': round(j_sub[2], 4),
            'jaccard_ort': round(float(np.mean(j_sub)), 4), 'jaccard_std': round(float(np.std(j_sub, ddof=1)), 4),
            'heldout_npmi': np.nan, 'cesitlilik': np.nan, 'heldout_perplexity': np.nan,
            'sure_sn': round(time.perf_counter() - t0, 1)
        })

    lda_20_s42 = LatentDirichletAllocation(n_components=20, max_iter=20, learning_method='batch', random_state=42, n_jobs=1).fit(X_tr_tw_cv)
    lda_20_s123 = LatentDirichletAllocation(n_components=20, max_iter=20, learning_method='batch', random_state=123, n_jobs=1).fit(X_tr_tw_cv)
    t10_20 = [np.argsort(c)[::-1][:10] for c in lda_20_s42.components_]
    j_20_2seed = jaccard_eslesme(
        [set(vocab_tw[np.argsort(c)[::-1][:15]]) for c in lda_20_s42.components_],
        [set(vocab_tw[np.argsort(c)[::-1][:15]]) for c in lda_20_s123.components_]
    )
    adil_rows.append({
        'kontrol': '1c_lda_yakinsama', 'model': 'LDA (k=20, max_iter=20)',
        'eslesme_1': round(j_20_2seed, 4), 'eslesme_2': np.nan, 'eslesme_3': np.nan,
        'jaccard_ort': round(j_20_2seed, 4), 'jaccard_std': np.nan,
        'heldout_npmi': round(hesapla_heldout_npmi(t10_20, cooc_ho_tw, dfreq_ho_tw, n_ho_tw), 4),
        'cesitlilik': round(hesapla_cesitlilik(t10_20, 20), 4),
        'heldout_perplexity': round(float(lda_20_s42.perplexity(X_ho_tw_cv)), 1),
        'sure_sn': np.nan
    })

    t0 = time.perf_counter()
    lda_60_s42 = LatentDirichletAllocation(n_components=20, max_iter=60, learning_method='batch', random_state=42, n_jobs=1).fit(X_tr_tw_cv)
    lda_60_s123 = LatentDirichletAllocation(n_components=20, max_iter=60, learning_method='batch', random_state=123, n_jobs=1).fit(X_tr_tw_cv)
    t10_60 = [np.argsort(c)[::-1][:10] for c in lda_60_s42.components_]
    j_60_2seed = jaccard_eslesme(
        [set(vocab_tw[np.argsort(c)[::-1][:15]]) for c in lda_60_s42.components_],
        [set(vocab_tw[np.argsort(c)[::-1][:15]]) for c in lda_60_s123.components_]
    )
    adil_rows.append({
        'kontrol': '1c_lda_yakinsama', 'model': 'LDA (k=20, max_iter=60)',
        'eslesme_1': round(j_60_2seed, 4), 'eslesme_2': np.nan, 'eslesme_3': np.nan,
        'jaccard_ort': round(j_60_2seed, 4), 'jaccard_std': np.nan,
        'heldout_npmi': round(hesapla_heldout_npmi(t10_60, cooc_ho_tw, dfreq_ho_tw, n_ho_tw), 4),
        'cesitlilik': round(hesapla_cesitlilik(t10_60, 20), 4),
        'heldout_perplexity': round(float(lda_60_s42.perplexity(X_ho_tw_cv)), 1),
        'sure_sn': round(time.perf_counter() - t0, 1)
    })

    df_adil = pd.DataFrame(adil_rows)
    df_adil.to_csv(ADIL_STAB_CSV, index=False)

print('\\n=== ADAY MODELLERİN ÖZETİ (İlk Tohum Kontrolü) ===')
aday_grid = df_grid[df_grid['durak_listesi'] == 'Genişletilmiş Twitter'].copy()
aday_ozet = pd.merge(df_stab, aday_grid[['yontem', 'k', 'npmi_coherence', 'konu_cesitliligi', 'heldout_perplexity']], on=['yontem', 'k'], how='left')
print(aday_ozet[['aday_model', 'npmi_coherence', 'konu_cesitliligi', 'heldout_perplexity', 'kararlilik_ort', 'kararlilik_std']].to_string(index=False))

print('\\n=== ADİL KARARLILIK KONTROLLERİ (k=20, Genişletilmiş Twitter) ===')
print(df_adil[['kontrol', 'model', 'jaccard_ort', 'jaccard_std', 'heldout_npmi', 'cesitlilik', 'heldout_perplexity']].to_string(index=False))
"""
)

md("""
### 5.2b. Konu Bazında Kararlılık Analizi (`NMF k=20` vs `NMF k=30`, `3×%80` Alt Örnekleme)
Veri örneklemesine duyarlılık (`1b`) kapsamında, ortak tam eğitim sözlüğü (`2.980` terim) üzerinde 3 farklı rastgele **%80 alt örnek** alınır ve `NMF (init='nndsvda', random_state=42)` kurulur.
- **Tablodaki `Alt1 / Alt2 / Alt3` sütunlarının tanımı:** Bu üç sütun alt örneklerin kendi arasındaki ikili eşleştirmeyi değil, **tam eğitim kümesindeki referans modelin her bir konusu (`konu_no = 0..k-1`) ile 3 alt örnek modelinin her biri arasında** Macar algoritması (`linear_sum_assignment`) üzerinden yapılan **birebir üst-15 kelime Jaccard benzerliklerini** gösterir. *(Alt örneklerin kendi aralarındaki ikili ortalama özet tablodaki `1b_ikili_jaccard_ort` sütunundadır.)*
- Ortalama Jaccard **`>= 0.50`** olan konular **`kararlı (>=0.5)`**, altında kalanlar **`kararsız`** etiketlenir.
""")

code(
    "NMF k=20 ve k=30 için konu bazında 3x%80 kararlılık tablolarını sonuclar/ önbelleğinden yükler veya hesaplar.",
    """
KONU_KAR_K20_CSV = os.path.join(OUT_DIR, 'adim5_konu_kararlilik_k20.csv')
KONU_KAR_K30_CSV = os.path.join(OUT_DIR, 'adim5_konu_kararlilik_k30.csv')
K20_K30_OZET_CSV = os.path.join(OUT_DIR, 'adim5_k20_k30_ozet.csv')

def jaccard_matrix(sets_a, sets_b):
    ka, kb = len(sets_a), len(sets_b)
    mat = np.zeros((ka, kb))
    for i in range(ka):
        for j in range(kb):
            inter = len(sets_a[i] & sets_b[j])
            union = len(sets_a[i] | sets_b[j])
            mat[i, j] = inter / union if union > 0 else 0.0
    return mat

def konu_bazli_kararlilik(k_val, sub_indices_in):
    ref_mdl = NMF(n_components=k_val, init='nndsvda', max_iter=300, random_state=RANDOM_STATE).fit(X_tr_tw_tf)
    ref_top15_list = [vocab_tw[np.argsort(comp)[::-1][:15]] for comp in ref_mdl.components_]
    ref_sets = [set(w) for w in ref_top15_list]

    ref_top10 = [np.argsort(comp)[::-1][:10] for comp in ref_mdl.components_]
    npmi_val = hesapla_heldout_npmi(ref_top10, cooc_ho_tw, dfreq_ho_tw, n_ho_tw)
    div_val = hesapla_cesitlilik(ref_top10, k_val)

    sub_sets_all = []
    for idx_sub in sub_indices_in:
        sub_mdl = NMF(n_components=k_val, init='nndsvda', max_iter=300, random_state=RANDOM_STATE).fit(X_tr_tw_tf[idx_sub])
        sub_sets_all.append([set(vocab_tw[np.argsort(comp)[::-1][:15]]) for comp in sub_mdl.components_])

    j_pairs = [jaccard_eslesme(sub_sets_all[a], sub_sets_all[b]) for a, b in [(0, 1), (0, 2), (1, 2)]]
    per_topic_scores = np.zeros((k_val, len(sub_sets_all)))
    for s_idx, s_sets in enumerate(sub_sets_all):
        jmat = jaccard_matrix(ref_sets, s_sets)
        r_ind, c_ind = linear_sum_assignment(-jmat)
        for r, c in zip(r_ind, c_ind):
            per_topic_scores[r, s_idx] = jmat[r, c]

    rows = []
    for t_i in range(k_val):
        mean_j = float(per_topic_scores[t_i].mean())
        rows.append({
            'k': k_val, 'konu_no': t_i,
            'j_alt1': round(float(per_topic_scores[t_i, 0]), 4),
            'j_alt2': round(float(per_topic_scores[t_i, 1]), 4),
            'j_alt3': round(float(per_topic_scores[t_i, 2]), 4),
            'ort_jaccard': round(mean_j, 4),
            'etiket': 'kararlı (>=0.5)' if mean_j >= 0.50 else 'kararsız',
            'ust_15_kelime': ', '.join(ref_top15_list[t_i])
        })
    df_per_topic = pd.DataFrame(rows)
    kararli_n = int((df_per_topic['etiket'] == 'kararlı (>=0.5)').sum())
    ozet = {
        'model': f'NMF (Genişletilmiş Twitter, k={k_val})', 'k': k_val,
        'heldout_npmi': round(npmi_val, 4), 'konu_cesitliligi': round(div_val, 4),
        '1b_ikili_jaccard_ort': round(float(np.mean(j_pairs)), 4),
        '1b_ikili_jaccard_std': round(float(np.std(j_pairs, ddof=1)), 4),
        'konu_ort_jaccard': round(float(df_per_topic['ort_jaccard'].mean()), 4),
        'kararli_konu_sayisi': kararli_n,
        'kararli_oran_pct': round(100.0 * kararli_n / k_val, 1)
    }
    return df_per_topic, ozet

if (not RUN_FULL_GRID) and os.path.exists(KONU_KAR_K20_CSV) and os.path.exists(KONU_KAR_K30_CSV) and os.path.exists(K20_K30_OZET_CSV):
    df_k20_kar = pd.read_csv(KONU_KAR_K20_CSV)
    df_k30_kar = pd.read_csv(KONU_KAR_K30_CSV)
    df_k20_k30 = pd.read_csv(K20_K30_OZET_CSV)
    print('Konu bazlı k=20 ve k=30 kararlılık tabloları önbellekten yüklendi.')
else:
    rng_sub_k = np.random.RandomState(RANDOM_STATE)
    n_tr_k = X_tr_tw_tf.shape[0]
    sub_size_k = int(round(0.80 * n_tr_k))
    sub_idx_list = [rng_sub_k.choice(n_tr_k, size=sub_size_k, replace=False) for _ in range(3)]
    df_k20_kar, ozet_20 = konu_bazli_kararlilik(20, sub_idx_list)
    df_k30_kar, ozet_30 = konu_bazli_kararlilik(30, sub_idx_list)
    df_k20_k30 = pd.DataFrame([ozet_20, ozet_30])
    df_k20_kar.to_csv(KONU_KAR_K20_CSV, index=False)
    df_k30_kar.to_csv(KONU_KAR_K30_CSV, index=False)
    df_k20_k30.to_csv(K20_K30_OZET_CSV, index=False)

print('\\n=== NMF k=20 vs NMF k=30 (1b: 3x%80 Alt Örnekleme) ===')
print(df_k20_k30.to_string(index=False))

print('\\n=== NMF k=20 KONU BAZINDA KARARLILIK ===')
print(df_k20_kar[['konu_no', 'j_alt1', 'j_alt2', 'j_alt3', 'ort_jaccard', 'etiket', 'ust_15_kelime']].to_string(index=False))

print('\\n=== NMF k=30 KONU BAZINDA KARARLILIK ===')
print(df_k30_kar[['konu_no', 'j_alt1', 'j_alt2', 'j_alt3', 'ort_jaccard', 'etiket', 'ust_15_kelime']].to_string(index=False))
"""
)

md("""
### 5.3. Konu İsimlendirme Tabloları (Üst 15 Kelime · Tweet Örnekleri Yalnızca `yerel_kullanim/` Klasöründe)
> **Gizlilik Kuralı:** Defter çıktı hücrelerinde tweet metni **gösterilmez** (yalnızca üst 15 kelime yazdırılır). Temsilî 10 temiz tweet içeren isimlendirme CSV'leri yalnızca git dışındaki `yerel_kullanim/` klasörüne yazılır.
""")

code(
    "Aday modellerin üst 15 kelimesini defterde yazdırır; yerel_kullanim/ isimlendirme CSV'leri eksikse oluşturur (defterde tweet metni gösterilmez).",
    """
NAMING_CACHE_CSV = os.path.join(LOCAL_DIR, 'adim5_isimlendirme_adaylar.csv')
NMF_K30_CSV = os.path.join(LOCAL_DIR, 'isimlendirme_NMF_k30.csv')

adaylar_isim = [
    ('Genişletilmiş Twitter', 'LDA', 20),
    ('Genişletilmiş Twitter', 'LDA', 30),
    ('Genişletilmiş Twitter', 'NMF', 20),
    ('Genişletilmiş Twitter', 'NMF', 30),
]

df_t50['text_clean_base'] = (
    df_t50['text'].astype(str)
    .map(html.unescape)
    .str.replace(r'https?://\\S+|www\\.\\S+|(?:bit\\.ly|tinyurl\\.com|twitpic\\.com)/\\S+', ' ', regex=True)
    .str.replace(r'@\\s*\\w+', ' ', regex=True)
    .str.replace(r'\\s+', ' ', regex=True)
    .str.strip()
)

def kisalt_tweet(s, limit=135):
    return s if len(s) <= limit else s[:limit-3] + '...'

if (not RUN_FULL_GRID) and os.path.exists(NAMING_CACHE_CSV) and os.path.exists(NMF_K30_CSV):
    df_naming = pd.read_csv(NAMING_CACHE_CSV, keep_default_na=False)
    print(f'İsimlendirme tablosu yerel önbellekten yüklendi: {NAMING_CACHE_CSV} ({len(df_naming)} satır)')
else:
    X_all_tw_cv = cv_tw.transform(df_t50['text_topic'])
    X_all_tw_tf = tf_tw.transform(df_t50['text_topic'])
    naming_rows = []
    for stop_ad, yontem, k in adaylar_isim:
        if yontem == 'LDA':
            mdl = LatentDirichletAllocation(
                n_components=k, max_iter=20, learning_method='batch', random_state=RANDOM_STATE, n_jobs=1
            ).fit(X_tr_tw_cv)
            W_all = mdl.transform(X_all_tw_cv)
            non_empty = (X_all_tw_cv.sum(axis=1).A1 > 0)
        else:
            mdl = NMF(
                n_components=k, init='nndsvda', max_iter=300, random_state=RANDOM_STATE
            ).fit(X_tr_tw_tf)
            W_all = mdl.transform(X_all_tw_tf)
            non_empty = (X_all_tw_tf.sum(axis=1).A1 > 0)

        dom_topics = np.where(non_empty, np.argmax(W_all, axis=1), -1)
        per_model_rows = []
        for t_i in range(k):
            ust15 = ', '.join(vocab_tw[np.argsort(mdl.components_[t_i])[::-1][:15]])
            baskin_n = int((dom_topics == t_i).sum())
            baskin_pay = round(100.0 * baskin_n / max(1, int(non_empty.sum())), 2)

            order = np.argsort(W_all[:, t_i])[::-1]
            ornekler = []
            gorulen = set()
            for idx_row in order:
                if not non_empty[idx_row]:
                    continue
                tw_clean = kisalt_tweet(df_t50.iloc[idx_row]['text_clean_base'])
                if tw_clean and tw_clean.lower() not in gorulen:
                    gorulen.add(tw_clean.lower())
                    ornekler.append(f'({len(ornekler)+1}) {tw_clean}')
                if len(ornekler) == 10:
                    break

            row = {
                'aday_model': f'{yontem}_k{k}', 'konu_no': t_i,
                'baskin_tweet': baskin_n, 'baskin_pay_pct': baskin_pay,
                'ust_15_kelime': ust15, 'İsim A': '', 'İsim B': '',
                'en_temsili_10_tweet': ' || '.join(ornekler)
            }
            naming_rows.append(row)
            per_model_rows.append(row)

        pd.DataFrame(per_model_rows).to_csv(os.path.join(LOCAL_DIR, f'isimlendirme_{yontem}_k{k}.csv'), index=False)

    df_naming = pd.DataFrame(naming_rows)
    df_naming.to_csv(NAMING_CACHE_CSV, index=False)
    print(f'İsimlendirme tabloları yerel_kullanim/ klasörüne kaydedildi: {NAMING_CACHE_CSV}')

for mdl_name, grp in df_naming.groupby('aday_model', sort=False):
    print(f'\\n=== {mdl_name} (Üst 15 Kelime) ===')
    print(grp[['konu_no', 'baskin_pay_pct', 'ust_15_kelime', 'İsim A', 'İsim B']].to_string(index=False))
"""
)

md("""
### 5.3b. Konu Ağırlık Dağılımı (`NMF k=20`, Satır-Normalize En Yüksek Ağırlık)
Sert `argmax` atamasının ne kadar belirgin olduğunu görmek için `NMF (k=20, Genişletilmiş Twitter)` modelinde konu atanmış (`satır toplamı > 0`) her tweet'in $w_{\\max}$ dağılımını ve $w_{\\max} \\ge 0,50$ oranını inceliyoruz.
""")

code(
    "NMF k=20 modelinde topic_50k içindeki konu atanmış tweet'lerin satır-normalize w_max dağılımını hesaplayıp sonuclar/adim5_nmf_k20_agirlik_dagilimi.png olarak kaydediyoruz.",
    """
nmf_k20_w = NMF(n_components=20, init='nndsvda', max_iter=300, random_state=RANDOM_STATE).fit(X_tr_tw_tf)
X_all_tw_tf_w = tf_tw.transform(df_t50['text_topic'])
W_k20 = nmf_k20_w.transform(X_all_tw_tf_w)

row_sums = W_k20.sum(axis=1)
atanmis_mask = row_sums > 0
W_norm = W_k20[atanmis_mask] / row_sums[atanmis_mask, None]
w_max = W_norm.max(axis=1)

belirgin_n = int((w_max >= 0.50).sum())
print(f'Toplam topic_50k temiz tweet : {len(df_t50):,}')
print(f'Konu atanmış (toplam > 0)    : {atanmis_mask.sum():,} | Boş: {(~atanmis_mask).sum():,}')
print(f'Satır-normalize w_max istatistikleri:')
print(f'  Min   : {w_max.min():.4f}')
print(f'  %25   : {np.percentile(w_max, 25):.4f}')
print(f'  Medyan: {np.median(w_max):.4f}')
print(f'  %75   : {np.percentile(w_max, 75):.4f}')
print(f'  %90   : {np.percentile(w_max, 90):.4f}')
print(f'  Maks  : {w_max.max():.4f}')
print(f'  Ort   : {w_max.mean():.4f}')
print(f'Sert argmax belirgin (w_max >= 0.50): {belirgin_n:,} / {atanmis_mask.sum():,} ({100*belirgin_n/atanmis_mask.sum():.2f}% atanmış | {100*belirgin_n/len(df_t50):.2f}% toplam)')

plt.figure(figsize=(8.5, 4.5))
plt.hist(w_max, bins=40, color='#1f77b4', alpha=0.82, edgecolor='white')
plt.axvline(0.50, color='#d62728', linestyle='--', linewidth=1.6, label=f'w_max = 0.50 ({100*belirgin_n/atanmis_mask.sum():.1f}% üzerinde)')
plt.axvline(np.median(w_max), color='#2ca02c', linestyle=':', linewidth=1.6, label=f'Medyan = {np.median(w_max):.3f}')
plt.title('NMF k=20 · Satır-Normalize En Yüksek Konu Ağırlığı (w_max) Dağılımı')
plt.xlabel('Satır-Normalize En Yüksek Konu Ağırlığı (w_max)')
plt.ylabel('Tweet Sayısı')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'adim5_nmf_k20_agirlik_dagilimi.png'), dpi=150)
plt.show()
"""
)

md("""
### 5.4. Genişletilmiş Durak Listesiyle Boş Kalan Belgelerin Analizi (`213k` Temiz Küme)
`Genişletilmiş Twitter` durak listesi + `min_df=10, max_df=0.50` sözlüğünü **213.496 satırlık temiz ana küme (`df_prep`)** üzerinde uygulayarak boş kalan belgelerin toplamını, gün bazlı dağılımını ve sınıf dağılımını ölçüyoruz.
""")

code(
    "213.496 satırlık temiz ana kümede (prep_all_200k.csv) Genişletilmiş Twitter sözlüğüyle boş kalan belgelerin envanterini çıkarıyoruz.",
    """
X_213k_cv = cv_tw.transform(df_prep['text_topic'].astype(str))
bos_213k = (X_213k_cv.sum(axis=1).A1 == 0)
df_prep['bos_konu_belgesi'] = bos_213k

print(f'(i) 213.496 temiz tweet içinde boş belge sayısı: {bos_213k.sum():,} ({bos_213k.mean():.3%})')
print(f'    (Adım 3 başında text_clf boş 502 satır zaten elenmişti; 213.998 ham örneklem bazında toplam {502 + bos_213k.sum():,} / 213.998.)')

gun_bos = df_prep.groupby('day').agg(toplam=('bos_konu_belgesi', 'size'), bos=('bos_konu_belgesi', 'sum')).reset_index()
gun_bos['bos_oran_pct'] = 100.0 * gun_bos['bos'] / gun_bos['toplam']
kucuk_gun_bos = gun_bos[gun_bos['toplam'] < 1000]
jun17_bos = df_prep[pd.to_datetime(df_prep['day']) >= pd.Timestamp('2009-06-17')]['bos_konu_belgesi']
jun1_15_bos = df_prep[pd.to_datetime(df_prep['day']) <= pd.Timestamp('2009-06-15')]['bos_konu_belgesi']

print(f'\\n(ii) Gün bazlı boş belge oranı (48 gün):')
print(f'     Min: {gun_bos["bos_oran_pct"].min():.2f}% | Medyan: {gun_bos["bos_oran_pct"].median():.2f}% | Maks: {gun_bos["bos_oran_pct"].max():.2f}%')
print(f'     <1000 tweet günler: {kucuk_gun_bos["bos"].sum()}/{kucuk_gun_bos["toplam"].sum()} ({100*kucuk_gun_bos["bos"].sum()/kucuk_gun_bos["toplam"].sum():.2f}%)')
print(f'     6 Nis–15 Haz: {jun1_15_bos.mean():.2%} | 17–25 Haz: {jun17_bos.mean():.2%}')

sinif_bos = df_prep.groupby('y')['bos_konu_belgesi'].agg(toplam='size', bos='sum')
sinif_bos['bos_oran_pct'] = (100.0 * sinif_bos['bos'] / sinif_bos['toplam']).round(3)
sinif_bos.index = ['Olumsuz (y=0)', 'Olumlu (y=1)']
print('\\n(iii) Sınıfa göre boş belge oranı (yalnız bilgi için):')
print(sinif_bos.to_string())
"""
)

md("""
### 5.5. Gün Bazlı Konu Payı Tanımı (Karar Kesinleşti)
- **Zaman Serisinde Birincil Ölçü — (a) Yumuşak Pay:** Konu atanmış (`topic_id != -1`) her tweet için satır-normalize ağırlıkların günlük ortalaması. `topic_id = -1` oranı sınıf kırılımıyla birlikte ayrı seri olarak raporlanır.
- **OLAP `fact_tweet` — (b) Sert / Argmax Atama + Sabit Belirgin Bayrağı:** `topic_id` (`argmax`, boşsa `-1`), sayısal `w_max` ve sabit eşikli **`belirgin = (w_max >= 0.50)`**.

---

### 5.6. Dondurulmuş Olay Eşleştirme Kriteri *(Son Hâli)*
- **a) Çift Koşul & Beklenen Konu:** İstatistiksel koşul + olayla anlamsal ilişki (iki grup üyesi onayı). Diğer konular **"keşif"** olarak ayrılır.
- **b) Bootstrap Koşulu + Tanım Duyarlılığı:** Olay günü gün içi %95 GA alt sınırı > komşu günlerin gün bazında %95 GA üst sınırı ($B=2.000$); oran raporlanır. Temiz **"eşleşti"** için **hem yumuşak pay hem sert argmax payı** sağlanmalıdır; yalnızca birindeyse **`"tanıma duyarlı"`** etiketlenir.
- **c) Komşu Penceresi:** $\\pm 7$ gün (olay günü hariç, $\\ge 1.000$ tweet'li günler; `<5` komşu → `"güvenilmez"`). **Babalar Günü (`21 Haziran`)** komşuları yalnızca `17–25 Haziran` bloğundan.
- **d) Çoklu Karşılaştırma:** Toplam karşılaştırma sayısı yazılır, keşiflerde **Holm düzeltmesi** uygulanır.
- **e) Dondurulmuş Olay Listesi:** Anneler Günü (`10 May`), BGT Finali (`30 May`), İran Seçimi (`14 Haz+`), NBA Finalleri (`4–7`, `14 Haz`), Babalar Günü (`21 Haz`); Memorial Day *"test edilemedi"*.
- **f) Duygu Karışımı Tutarlılık Kontrolü:** Olumlu (`y=1`) ve olumsuz (`y=0`) ayrı kontrol edilir.

---

### 5.7. Olay Terimi İzleme *(Konu Modelinden Bağımsız · Final Model Seçimine Girdi DEĞİL)*
- **Tokenizasyon Kuralı:** `df_prep['text_clean_base']` küçük harfe çevrilip **`re.findall(r"[a-z]+", s.lower())`** ile harf token kümelerine (`set`) ayrılır.
- **Payda:** Günün tüm temiz tweet'leri (`df_prep`, `213.496`). Gün başına `< 10 tweet` olanlar düşük hacim uyarısıyla işaretlenir.
""")

code(
    "Dondurulmuş 5 olay terim kümesinin 213.496 temiz tweet üzerindeki günlük paylarını ve 5.6(b-d) bootstrap testlerini hesaplayıp sonuclar/ altına kaydediyoruz.",
    """
OLAY_TERIMLERI = {
    'Anneler Günü': {'kelimeler': {'mother', 'mothers', 'mom', 'moms', 'mommy', 'mothersday'}, 'gunler': ['2009-05-10'], 'sadece_17_25': False},
    'Babalar Günü': {'kelimeler': {'father', 'fathers', 'dad', 'dads', 'daddy', 'fathersday'}, 'gunler': ['2009-06-21'], 'sadece_17_25': True},
    'BGT Finali':   {'kelimeler': {'bgt', 'boyle', 'diversity', 'britains'}, 'gunler': ['2009-05-30'], 'sadece_17_25': False},
    'İran Seçimi':  {'kelimeler': {'iran', 'iranelection', 'tehran', 'mousavi', 'ahmadinejad'}, 'gunler': ['2009-06-14', '2009-06-15', '2009-06-16', '2009-06-17'], 'sadece_17_25': False},
    'NBA Finalleri':{'kelimeler': {'lakers', 'nba', 'kobe'}, 'gunler': ['2009-06-04', '2009-06-05', '2009-06-06', '2009-06-07', '2009-06-14'], 'sadece_17_25': False},
}

token_sets = df_prep['text_clean_base'].astype(str).str.lower().map(lambda s: set(re.findall(r'[a-z]+', s)))
df_prep['day_str'] = df_prep['day'].astype(str)
gun_hacim = df_prep.groupby('day_str').size().to_dict()

gun_serileri = pd.DataFrame({'day_str': sorted(gun_hacim.keys())})
gun_serileri['day_dt'] = pd.to_datetime(gun_serileri['day_str'])
gun_serileri['toplam_tweet'] = gun_serileri['day_str'].map(gun_hacim)
gun_serileri['kucuk_gun_lt1000'] = gun_serileri['toplam_tweet'] < 1000
gun_serileri['blok_17_25_haz'] = gun_serileri['day_dt'] >= pd.Timestamp('2009-06-17')

for olay_ad, cfg in OLAY_TERIMLERI.items():
    kset = cfg['kelimeler']
    col_ind = f'ind_{olay_ad}'
    df_prep[col_ind] = token_sets.map(lambda ts: int(not ts.isdisjoint(kset)))
    agg_d = df_prep.groupby('day_str')[col_ind].agg(adet='sum', pay='mean')
    gun_serileri[f'{olay_ad}_adet'] = gun_serileri['day_str'].map(agg_d['adet'])
    gun_serileri[f'{olay_ad}_pay'] = gun_serileri['day_str'].map(agg_d['pay'])

def bootstrap_mean_ci(vals, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(vals)
    arr = np.asarray(vals, dtype=float)
    if n == 0:
        return np.nan, np.nan
    idx = rng.randint(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def perm_pvalue(olay_vals, komsu_day_shares, n_perm=2000, seed=42):
    rng = np.random.RandomState(seed)
    n_o, n_k = len(olay_vals), len(komsu_day_shares)
    if n_o == 0 or n_k == 0:
        return 1.0
    boot_o = np.asarray(olay_vals, dtype=float)[rng.randint(0, n_o, size=(n_perm, n_o))].mean(axis=1)
    boot_k = np.asarray(komsu_day_shares, dtype=float)[rng.randint(0, n_k, size=(n_perm, n_k))].mean(axis=1)
    return max(float(np.mean(boot_o <= boot_k)), 1.0 / (n_perm + 1))

test_rows = []
for olay_ad, cfg in OLAY_TERIMLERI.items():
    col_ind = f'ind_{olay_ad}'
    for g_str in cfg['gunler']:
        g_dt = pd.Timestamp(g_str)
        olay_sub = df_prep[df_prep['day_str'] == g_str][col_ind].values
        olay_adet = int(olay_sub.sum())
        olay_n = len(olay_sub)
        olay_pay = float(olay_sub.mean())
        o_ci_alt, o_ci_ust = bootstrap_mean_ci(olay_sub, n_boot=2000, seed=RANDOM_STATE)

        if cfg['sadece_17_25']:
            komsu_mask = (
                (gun_serileri['day_dt'] >= pd.Timestamp('2009-06-17')) &
                (gun_serileri['day_dt'] <= pd.Timestamp('2009-06-25')) &
                (gun_serileri['day_str'] != g_str) & (~gun_serileri['kucuk_gun_lt1000'])
            )
        else:
            komsu_mask = (
                (gun_serileri['day_dt'] >= g_dt - pd.Timedelta(days=7)) &
                (gun_serileri['day_dt'] <= g_dt + pd.Timedelta(days=7)) &
                (gun_serileri['day_str'] != g_str) & (~gun_serileri['kucuk_gun_lt1000'])
            )

        komsu_shares = gun_serileri.loc[komsu_mask, f'{olay_ad}_pay'].values
        n_komsu = len(komsu_shares)
        komsu_ort = float(np.mean(komsu_shares)) if n_komsu > 0 else np.nan
        _, k_ci_ust = bootstrap_mean_ci(komsu_shares, n_boot=2000, seed=RANDOM_STATE)
        oran = (olay_pay / komsu_ort) if (komsu_ort and komsu_ort > 0) else np.inf
        eslesti_ham = bool(o_ci_alt > k_ci_ust) if not np.isnan(k_ci_ust) else False
        p_raw = perm_pvalue(olay_sub, komsu_shares, n_perm=2000, seed=RANDOM_STATE)

        notlar = []
        if n_komsu < 5:
            notlar.append('güvenilmez (<5 komşu)')
        if olay_adet < 10:
            notlar.append('düşük hacim (<10 tweet)')
        if g_dt >= pd.Timestamp('2009-06-17'):
            notlar.append('%100 olumsuz blok')

        test_rows.append({
            'olay': olay_ad, 'test_gunu': g_str, 'gun_tweet': olay_n, 'terim_tweet': olay_adet,
            'olay_pay_pct': round(100 * olay_pay, 3), 'olay_ci95_alt': round(100 * o_ci_alt, 3),
            'olay_ci95_ust': round(100 * o_ci_ust, 3), 'n_komsu': n_komsu,
            'komsu_ort_pct': round(100 * komsu_ort, 3) if not np.isnan(komsu_ort) else np.nan,
            'komsu_ci95_ust': round(100 * k_ci_ust, 3) if not np.isnan(k_ci_ust) else np.nan,
            'oran': round(oran, 2) if np.isfinite(oran) else np.inf,
            'ci_kosulu_saglandi': eslesti_ham, 'p_raw': round(p_raw, 4),
            'uyari': '; '.join(notlar) if notlar else '-'
        })

df_terim_test = pd.DataFrame(test_rows)
m_comp = len(df_terim_test)
order_p = np.argsort(df_terim_test['p_raw'].values)
holm_adj = np.empty(m_comp)
running_max = 0.0
for rank, idx_p in enumerate(order_p):
    val = (m_comp - rank) * df_terim_test.loc[idx_p, 'p_raw']
    running_max = max(running_max, val)
    holm_adj[idx_p] = min(1.0, running_max)
df_terim_test['p_holm'] = np.round(holm_adj, 4)

gun_serileri.to_csv(os.path.join(OUT_DIR, 'adim5_olay_terim_serisi.csv'), index=False)
df_terim_test.to_csv(os.path.join(OUT_DIR, 'adim5_olay_terim_testleri.csv'), index=False)

print(f'Toplam terim x gün karşılaştırması: {m_comp} (alpha=0.05 düzeyinde tesadüfen ~{0.05*m_comp:.2f} eşleşme beklenir).')
print('=== OLAY TERİMİ İZLEME TEST SONUÇLARI (B=2000 taban p_raw >= 0.0005) ===')
print(df_terim_test.to_string(index=False))

print('\\n=== TERİM KÜMELERİNİN GÜNLÜK HACİM ÖZETİ (48 Gün) ===')
for olay_ad in OLAY_TERIMLERI:
    adets = gun_serileri[f'{olay_ad}_adet']
    print(f"{olay_ad:14s}: medyan={adets.median():.1f} | maks={adets.max():,} ({gun_serileri.loc[adets.idxmax(), 'day_str']}) | <10 tweet={(adets < 10).sum()}/48")

fig, axes = plt.subplots(3, 2, figsize=(15, 11), sharex=True)
axes = axes.flatten()
for i, (olay_ad, cfg) in enumerate(OLAY_TERIMLERI.items()):
    ax = axes[i]
    ax.plot(gun_serileri['day_dt'], gun_serileri[f'{olay_ad}_pay'] * 100, marker='o', markersize=3.5, lw=1.3, label=olay_ad)
    for _, r in gun_serileri[gun_serileri['kucuk_gun_lt1000']].iterrows():
        ax.axvline(r['day_dt'], color='gray', linestyle=':', alpha=0.6)
    ax.axvspan(pd.Timestamp('2009-06-17'), pd.Timestamp('2009-06-25'), color='red', alpha=0.10, label='17–25 Haz (%100 olumsuz)')
    for g_str in cfg['gunler']:
        ax.axvline(pd.Timestamp(g_str), color='#d62728', linestyle='--', alpha=0.65, lw=1.1)
    ax.set_title(f'Terim Kümesi: {olay_ad}')
    ax.set_ylabel('Günlük Tweet Payı (%)')
    ax.legend(fontsize=7.5)
axes[5].axis('off')
for ax in axes[3:5]:
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    ax.tick_params(axis='x', rotation=30)
plt.suptitle('Adım 5.7 · Olay Terimi İzleme (Konu Modelinden Bağımsız, 213k Temiz Küme)', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'adim5_olay_terim_izleme.png'), dpi=150)
plt.show()
"""
)

md("""
---

### 5.8. Pozitif Kontrol: `"followfriday"` Haftanın Gününe Göre (PDT Yerel Saati)
Tarih ayrıştırmamızın ve PDT saat diliminin doğruluğunu sınamak için haftanın günlerine göre `followfriday` token payını ölçüyoruz.
""")

code(
    "213.496 temiz tweet üzerinde PDT yerel tarihine göre haftanın günleri bazında 'followfriday' token payını hesaplar ve sonuclar/adim5_pozitif_kontrol_followfriday.png olarak kaydeder.",
    """
dt_clean = pd.to_datetime(df_prep['dt'])
df_prep['dow_num'] = dt_clean.dt.dayofweek
dow_names_tr = {0: 'Pazartesi', 1: 'Salı', 2: 'Çarşamba', 3: 'Perşembe', 4: 'Cuma', 5: 'Cumartesi', 6: 'Pazar'}
df_prep['dow_tr'] = df_prep['dow_num'].map(dow_names_tr)
df_prep['has_followfriday'] = token_sets.map(lambda ts: int('followfriday' in ts))

dow_ozet = df_prep.groupby(['dow_num', 'dow_tr']).agg(
    aktif_gun=('day_str', 'nunique'),
    toplam_tweet=('has_followfriday', 'size'),
    ff_tweet=('has_followfriday', 'sum')
).reset_index().sort_values('dow_num')
dow_ozet['ff_pay_pct'] = (100.0 * dow_ozet['ff_tweet'] / dow_ozet['toplam_tweet']).round(4)

print('=== POZİTİF KONTROL: HAFTANIN GÜNÜNE GÖRE "followfriday" PAYI (PDT) ===')
print(dow_ozet[['dow_tr', 'aktif_gun', 'toplam_tweet', 'ff_tweet', 'ff_pay_pct']].to_string(index=False))

ff_gunluk = df_prep.groupby('day_str').agg(
    dow_tr=('dow_tr', 'first'),
    toplam_tweet=('has_followfriday', 'size'),
    ff_tweet=('has_followfriday', 'sum')
).reset_index()
ff_gunluk['ff_pay_pct'] = (100.0 * ff_gunluk['ff_tweet'] / ff_gunluk['toplam_tweet']).round(4)

print('\\nEn yüksek "followfriday" payına sahip 10 aktif gün:')
print(ff_gunluk.sort_values('ff_pay_pct', ascending=False).head(10).to_string(index=False))

print('\\n<1000 tweet olan günlerde followfriday:')
print(ff_gunluk[ff_gunluk['toplam_tweet'] < 1000].to_string(index=False))

aktif_gun_dt = pd.to_datetime(df_prep['day']).dt.date
tum_takvim_02 = pd.date_range(min(aktif_gun_dt), max(aktif_gun_dt), freq='D')
eksik_gunler_02 = sorted(set(tum_takvim_02.date) - set(aktif_gun_dt))
eksik_cumalar = [str(d) for d in eksik_gunler_02 if pd.Timestamp(d).dayofweek == 4]
print(f'\\nEksik {len(eksik_gunler_02)} gün içindeki Cuma günleri ({len(eksik_cumalar)} adet): {eksik_cumalar}')
print(f'Sıfır followfriday olan gün sayısı: {(ff_gunluk["ff_tweet"] == 0).sum()} / {len(ff_gunluk)}')

plt.figure(figsize=(8.5, 4.2))
colors_ff = ['#2ca02c' if d == 4 else '#1f77b4' for d in dow_ozet['dow_num']]
bars = plt.bar(dow_ozet['dow_tr'], dow_ozet['ff_pay_pct'], color=colors_ff)
for b in bars:
    h = b.get_height()
    plt.text(b.get_x() + b.get_width()/2, h + 0.01, f'{h:.3f}%', ha='center', va='bottom', fontsize=8.5)
plt.title('Pozitif Kontrol · Haftanın Gününe Göre "followfriday" Tweet Payı (PDT)')
plt.ylabel('Tweet Payı (%)')
plt.ylim(0, dow_ozet['ff_pay_pct'].max() * 1.18)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'adim5_pozitif_kontrol_followfriday.png'), dpi=150)
plt.show()
"""
)

md("""
---
## 5.9. Final Model Seçimi, Doğrulaması ve `213k` Dönüşümü (`NMF k=20`, Genişletilmiş Twitter)
Grup kararı gereği final konu modeli olarak **`NMF (k=20, init='nndsvda', Genişletilmiş Twitter durak listesi)`** seçilmiştir (`k=30` isimlendirilmeyecektir).
- **Kullanılan Modelin Kesin Tanımı:** `topic_50k` eğitim bölümü (`t50_tr`, `39.889` tweet, `stratify=day`, `random_state=42`) üzerinde eğitilen **`tf_tw = TfidfVectorizer(stop_words=STOP_TWITTER, min_df=10, max_df=0.50)`** (`2.980` terim) ve **`nmf_final = NMF(n_components=20, init='nndsvda', max_iter=300, random_state=42)`** nesneleri **yeniden eğitilmeden** aynen kullanılır.
- `213.496` temiz tweet (`df_prep['text_topic']`) üzerine **yalnızca `.transform(...)` uygulanır.** Aşağıdaki hücre konu `0..19` üst-15 kelimelerinin isimlendirme/kararlılık tablosundakilerle **birebir aynı olduğunu** doğrular.
""")

code(
    "Final NMF k=20 modelinin (t50_tr üzerinde eğitilmiş) üst-15 kelimelerini isimlendirme ve kararlılık tablolarıyla birebir doğrular, ardından 213.496 temiz tweet'e yalnızca transform uygular.",
    """
nmf_final = NMF(n_components=20, init='nndsvda', max_iter=300, random_state=RANDOM_STATE).fit(X_tr_tw_tf)
final_top15 = [', '.join(vocab_tw[np.argsort(comp)[::-1][:15]]) for comp in nmf_final.components_]

# Doğrulama 1: adim5_konu_kararlilik_k20.csv ile 20/20 birebir eşleşme
kar_map = df_k20_kar.set_index('konu_no')
for t_i in range(20):
    assert final_top15[t_i] == kar_map.loc[t_i, 'ust_15_kelime'], f'Konu {t_i} üst-15 kelime uyuşmazlığı (kararlılık tablosu)!'

# Doğrulama 2: yerel_kullanim/isimlendirme_NMF_k20.csv mevcutsa 20/20 birebir eşleşme
isim_k20_path = os.path.join(LOCAL_DIR, 'isimlendirme_NMF_k20.csv')
if os.path.exists(isim_k20_path):
    df_isim_k20 = pd.read_csv(isim_k20_path, keep_default_na=False).set_index('konu_no')
    for t_i in range(20):
        assert final_top15[t_i] == df_isim_k20.loc[t_i, 'ust_15_kelime'], f'Konu {t_i} üst-15 kelime uyuşmazlığı (isimlendirme_NMF_k20)!'
    print('Doğrulama: Konu 0..19 üst-15 kelimeleri yerel_kullanim/isimlendirme_NMF_k20.csv ve adim5_konu_kararlilik_k20.csv ile 20/20 birebir AYNI.')
else:
    print('Doğrulama: Konu 0..19 üst-15 kelimeleri adim5_konu_kararlilik_k20.csv ile 20/20 birebir AYNI.')

# 213k temiz kümeye YALNIZCA transform uygula (yeniden fit YOK)
X_213k_tf = tf_tw.transform(df_prep['text_topic'].astype(str))
W_213k = nmf_final.transform(X_213k_tf)

row_sums_213k = W_213k.sum(axis=1)
atanmis_213k = row_sums_213k > 0
W_norm_213k = np.zeros_like(W_213k, dtype=np.float64)
W_norm_213k[atanmis_213k] = W_213k[atanmis_213k] / row_sums_213k[atanmis_213k, None]

df_prep['topic_id'] = np.where(atanmis_213k, np.argmax(W_213k, axis=1), -1)
df_prep['w_max'] = np.where(atanmis_213k, W_norm_213k.max(axis=1), 0.0)
df_prep['belirgin'] = df_prep['w_max'] >= 0.50

print(f'213k temiz küme: {len(df_prep):,} | Konu atanmış (topic_id != -1): {atanmis_213k.sum():,} | Konu atanamadı (-1): {(~atanmis_213k).sum():,} ({100*(~atanmis_213k).mean():.3f}%)')
print(f'Belirgin atama (w_max >= 0.50, atanmışlar içinde): {int(df_prep.loc[atanmis_213k, "belirgin"].sum()):,} / {atanmis_213k.sum():,} ({100*df_prep.loc[atanmis_213k, "belirgin"].mean():.2f}%)')

# Konu bazlı genel özet (taban payları + kararlılık etiketi)
taban_ozet = []
n_atanmis_tot = int(atanmis_213k.sum())
for t_i in range(20):
    cnt_i = int((df_prep['topic_id'] == t_i).sum())
    taban_ozet.append({
        'konu_no': t_i,
        'kararlilik': kar_map.loc[t_i, 'etiket'],
        'ort_jaccard': kar_map.loc[t_i, 'ort_jaccard'],
        'argmax_tweet': cnt_i,
        'taban_argmax_pct': round(100.0 * cnt_i / n_atanmis_tot, 2),
        'taban_yumusak_pct': round(100.0 * float(W_norm_213k[atanmis_213k, t_i].mean()), 2),
        'ust_15_kelime': final_top15[t_i]
    })
print('\\n=== FİNAL NMF k=20 KONULARI (Doğrulanmış Üst-15 Kelime ve 213k Taban Payları) ===')
print(pd.DataFrame(taban_ozet)[['konu_no', 'kararlilik', 'ort_jaccard', 'taban_argmax_pct', 'taban_yumusak_pct', 'ust_15_kelime']].to_string(index=False))
"""
)

md("""
---
## 5.3c İsimlendirme · Bağımsız Uyum ve Uzlaşılan Konular
Bu bölüm `sonuclar/isimlendirme_uzlasma.csv` ve `sonuclar/adim5_konu_kararlilik_k20.csv` özet tablolarını okuyarak (tweet metni **içermeden**) kodlayıcılar arası uyum ölçülerini, kategori dağılımlarını, isimlendirilebilir konu oranlarını, uzlaşılan konu–kararlılık eşlemesini ve *isimlendirilmiş ama kararsız* konuları raporlar.
""")

code(
    "Bağımsız isimlendirme uyumunu (4 kategorili, 3 gruplu ve Cohen kappa), Excel I/J ve özet karşılaştırmasını, kategori dağılımını, isimlendirilebilir oranları ve uzlaşılan konu × kararlılık tablosunu üretir (tweet metni gösterilmez).",
    """
def _cohen_kappa(y1, y2):
    labels = sorted(set(y1) | set(y2))
    n = len(y1)
    po = sum(a == b for a, b in zip(y1, y2)) / float(n)
    pe = sum((sum(a == lb for a in y1) / float(n)) * (sum(b == lb for b in y2) / float(n)) for lb in labels)
    return (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0

uz_path = os.path.join(OUT_DIR, 'isimlendirme_uzlasma.csv')
kar_path = os.path.join(OUT_DIR, 'adim5_konu_kararlilik_k20.csv')
df_uz = pd.read_csv(uz_path, keep_default_na=False)
df_kar20 = pd.read_csv(kar_path, keep_default_na=False)

# 1) Uyum hesabı (kategori_A ve kategori_B sütunlarından)
map_3lu = lambda c: 'İsimlendirilebilir (İsimli + Ruh hali-rutin)' if c in ('İsimli konu', 'Ruh hali-rutin') else c
kat3_A = df_uz['kategori_A'].map(map_3lu)
kat3_B = df_uz['kategori_B'].map(map_3lu)

calc_4lu = (df_uz['kategori_A'] == df_uz['kategori_B']).astype(int)
calc_3lu = (kat3_A == kat3_B).astype(int)

fark_I = int((calc_4lu != df_uz['kategori_uyumu_4lu'].astype(int)).sum())
fark_J = int((calc_3lu != df_uz['kategori_uyumu_3lu'].astype(int)).sum())

uyum_4_pct = float(calc_4lu.mean())
uyum_3_pct = float(calc_3lu.mean())
kappa_4 = _cohen_kappa(df_uz['kategori_A'].tolist(), df_uz['kategori_B'].tolist())
kappa_3 = _cohen_kappa(kat3_A.tolist(), kat3_B.tolist())

xlsx_ozet_4 = 0.1
xlsx_ozet_3 = 0.5
uyum_ozet_df = pd.DataFrame([
    {'Olcut': '4 kategorili uyum oranı', 'Hesaplanan': f'{uyum_4_pct:.4f} ({int(calc_4lu.sum())}/20, %{uyum_4_pct*100:.1f})', 'Dosya_Sutun_Ozet': f'I sütunu toplam/20={df_uz["kategori_uyumu_4lu"].astype(int).mean():.4f} | Özet={xlsx_ozet_4}', 'Fark': f'satır farkı={fark_I}, özet farkı={abs(uyum_4_pct - xlsx_ozet_4):.6f}'},
    {'Olcut': '4 kategorili Cohen kappa', 'Hesaplanan': f'{kappa_4:.4f}', 'Dosya_Sutun_Ozet': '(dosyada yok)', 'Fark': '-'},
    {'Olcut': '3 gruplu uyum oranı (İsimli + Ruh hali birleşik)', 'Hesaplanan': f'{uyum_3_pct:.4f} ({int(calc_3lu.sum())}/20, %{uyum_3_pct*100:.1f})', 'Dosya_Sutun_Ozet': f'J sütunu toplam/20={df_uz["kategori_uyumu_3lu"].astype(int).mean():.4f} | Özet={xlsx_ozet_3}', 'Fark': f'satır farkı={fark_J}, özet farkı={abs(uyum_3_pct - xlsx_ozet_3):.6f}'},
    {'Olcut': '3 gruplu Cohen kappa', 'Hesaplanan': f'{kappa_3:.4f}', 'Dosya_Sutun_Ozet': '(dosyada yok)', 'Fark': '-'},
])
print('=== KATEGORİ UYUM HESABI VE DOSYA KARŞILAŞTIRMASI ===')
print(uyum_ozet_df.to_string(index=False))

# isim_uyumu sayıları doğrudan dosyadan alınır
isim_uyum_sirasi = ['tam', 'kısmi', 'uymuyor', 'karşılaştırılamaz']
vc_iu = df_uz['isim_uyumu'].value_counts()
isim_uyum_df = pd.DataFrame([{'isim_uyumu': k, 'sayi': int(vc_iu.get(k, 0))} for k in isim_uyum_sirasi])
print('\\n=== İSİM UYUMU SAYILARI (Dosyadan) ===')
print(isim_uyum_df.to_string(index=False))

# 2) Kategori dağılımı (A, B, uzlaşılan) ve isimlendirilebilir konu oranı
kategoriler = ['Ruh hali-rutin', 'İsimli konu', 'Bulgu değildir', 'Tekrar-birleştirilebilir']
kat_dag_df = pd.DataFrame([{
    'Kategori': k,
    'A': int((df_uz['kategori_A'] == k).sum()),
    'B': int((df_uz['kategori_B'] == k).sum()),
    'Uzlasilan': int((df_uz['uzlasilan_kategori'] == k).sum()),
} for k in kategoriler])
print('\\n=== KATEGORİ DAĞILIMI (A, B, UZLAŞILAN) ===')
print(kat_dag_df.to_string(index=False))

isim_oran_df = pd.DataFrame([
    {'Kodlayici': col_ad, 'Isimlendirilebilir_Sayi': int(df_uz[col].isin(['İsimli konu', 'Ruh hali-rutin']).sum()), 'Oran_Pct': round(100.0 * df_uz[col].isin(['İsimli konu', 'Ruh hali-rutin']).mean(), 1)}
    for col_ad, col in [('A', 'kategori_A'), ('B', 'kategori_B'), ('Uzlasilan', 'uzlasilan_kategori')]
])
print('\\n=== İSİMLENDİRİLEBİLİR KONU ORANI (İsimli konu + Ruh hali-rutin) ===')
print(isim_oran_df.to_string(index=False))

# 3) Her konu için uzlaşılan kategori, isim ve kararlılık etiketi
df_uz_kar = df_uz.merge(df_kar20[['konu_no', 'ort_jaccard', 'etiket']], on='konu_no', how='left')
print('\\n=== UZLAŞILAN KATEGORİ, İSİM VE KARARLILIK TABLOSU (Konu 0..19) ===')
print(df_uz_kar[['konu_no', 'uzlasilan_kategori', 'uzlasilan_isim', 'etiket', 'ort_jaccard']].to_string(index=False))

# 4) İsimlendirilmiş ama kararsız konular
isimli_kararsiz = df_uz_kar[df_uz_kar['uzlasilan_kategori'].isin(['İsimli konu', 'Ruh hali-rutin']) & (df_uz_kar['etiket'] == 'kararsız')]
print('\\n=== İSİMLENDİRİLMİŞ AMA KARARSIZ KONULAR ===')
print(isimli_kararsiz[['konu_no', 'uzlasilan_kategori', 'uzlasilan_isim', 'etiket', 'ort_jaccard']].to_string(index=False))
"""
)

md("""
---
## 5.10. Tanı Analizi *(Zaman Boyutu Olmadan — Konu 3 ve Konu 15)*
- **(a) Kesinlik:** `213k` temiz kümede (`topic_id != -1`) `argmax` ataması **Konu 3** ve **Konu 15** olan tweet'lerin yüzde kaçının **Anneler Günü** terim kümesini, yüzde kaçının **Babalar Günü** terim kümesini içerdiği ölçülür.
- **(b) Örneklem:** Bu iki konunun `argmax` tweet'lerinden sabit tohum (`SEED=42`) ile rastgele `10`'ar adet temiz örnek yalnızca `yerel_kullanim/tani_nmf_k20_konu3_15_ornekler.csv` dosyasına kaydedilir *(defterde gösterilmez)*.
""")

code(
    "Konu 3 ve Konu 15 argmax tweet'lerinde Anneler Günü ve Babalar Günü terim kesinliklerini zaman kullanmadan hesaplar; 10'ar rastgele örneği yerel_kullanim/ içine yazar.",
    """
tani_rows = []
for t_i in [3, 15]:
    mask_t = (df_prep['topic_id'] == t_i).values
    n_t = int(mask_t.sum())
    n_anne = int((mask_t & (df_prep['ind_Anneler Günü'].values == 1)).sum())
    n_baba = int((mask_t & (df_prep['ind_Babalar Günü'].values == 1)).sum())
    tani_rows.append({
        'konu_no': t_i,
        'kararlilik': kar_map.loc[t_i, 'etiket'],
        'argmax_tweet_sayisi': n_t,
        'anneler_terimli_tweet': n_anne,
        'anneler_kesinlik_pct': round(100.0 * n_anne / n_t, 2),
        'babalar_terimli_tweet': n_baba,
        'babalar_kesinlik_pct': round(100.0 * n_baba / n_t, 2),
    })
df_tani = pd.DataFrame(tani_rows)
df_tani.to_csv(os.path.join(OUT_DIR, 'adim5_tani_konu3_15_kesinlik.csv'), index=False)
print('=== TANI (a): KONU 3 ve KONU 15 ARGMAX TWEETLERİNDE TERİM KESİNLİĞİ ===')
print(df_tani.to_string(index=False))

# (b) Sabit tohumla rastgele 10'ar argmax örneği -> yerel_kullanim/ (defterde gösterilmez)
def temizle_yerel_ornek(s, limit=135):
    txt = re.sub(r'https?://\\S+|www\\.\\S+|(?:bit\\.ly|tinyurl\\.com|twitpic\\.com)/\\S+', ' ', str(s))
    txt = re.sub(r'@\\s*\\w+', ' ', txt)
    txt = re.sub(r'\\s+', ' ', txt).strip()
    return txt if len(txt) <= limit else txt[:limit-3] + '...'

ornek_kayitlar = []
for t_i in [3, 15]:
    sub_t = df_prep[df_prep['topic_id'] == t_i]
    samp_t = sub_t.sample(n=10, random_state=RANDOM_STATE)
    for sira_i, (_, row_s) in enumerate(samp_t.iterrows(), start=1):
        ornek_kayitlar.append({
            'konu_no': t_i,
            'ornek_no': sira_i,
            'w_max': round(float(row_s['w_max']), 4),
            'anneler_terimi': int(row_s['ind_Anneler Günü']),
            'babalar_terimi': int(row_s['ind_Babalar Günü']),
            'temiz_tweet': temizle_yerel_ornek(row_s['text_clean_base'])
        })

tani_ornek_path = os.path.join(LOCAL_DIR, 'tani_nmf_k20_konu3_15_ornekler.csv')
pd.DataFrame(ornek_kayitlar).to_csv(tani_ornek_path, index=False)
print(f'\\nTANI (b): Sabit tohumla (SEED={RANDOM_STATE}) seçilen 10+10={len(ornek_kayitlar)} örnek yerel klasöre kaydedildi: {tani_ornek_path} (defterde metin gösterilmez).')
"""
)

md("""
---
### Değişiklik Kaydı — `5.6(a)` Anlamsal Koşul Tanımı *(Tarih: 2026-12-01, Zaman Serisi Görülmeden Önce)*
- **Önceki Kural (`5.6a`):** İstatistiksel koşula ek olarak *"konunun adının olayla anlamsal ilişkisi (iki grup üyesi onayı)"*.
- **Güncel Kural (`5.6a`):** Bir konu–olay çiftinin anlamsal koşulu sağlaması için şu iki nesnel ölçütün **birlikte** sağlanması gerekir:
  1. Konunun **üst-15 kelime listesinde** olay terim kümesinden **en az bir kelimenin bulunması**, **VE**
  2. Zaman boyutu kullanılmadan hesaplanan **içerik temelli zenginleşme kuralının** (`olay terimli tweet'lerde argmax payı >= %20 VE zenginleşme >= 3`) sağlanması.
- **İsimlendirme Uyumu Notu:** İki grup üyesi arasındaki bağımsız isimlendirme uyumu ayrıca rapora yazılacak olup eşleşme koşulu olarak **aranmayacaktır.**
- **Gerekçe (`2026-12-01`):** Zaman serisine bakılmadan önce anlamsal eşleşmeyi öznel yorum yerine doğrulanabilir sözlük/terim yoğunlaşması ölçütüne sabitlemek ve yalnızca içerik temelli eşiği geçen çiftleri (`3–Anneler`, `15–Anneler`, `3–Babalar`) beklenen çift olarak dondurmak (`BGT`, `İran` ve `NBA` için bu koşulu sağlayan konu çıkmadığından yalnızca terim izlemesiyle raporlanırlar).
""")

code(
    "Zaman boyutu kullanılmadan NMF k=20 ve k=30 modellerinde olay terimli tweet'lerde içerik temelli zenginleşme tablolarını (ilk 3 konu, argmax payı, zenginleşme, kural sonucu) yükler/hesaplar ve k=30 Konu 15 (%19,88) sonucunu gösterir.",
    """
ZENG_CSV = os.path.join(OUT_DIR, 'adim5_icerik_temelli_zenginlesme_k20_k30.csv')
if (not RUN_FULL_GRID) and os.path.exists(ZENG_CSV):
    df_zeng = pd.read_csv(ZENG_CSV)
else:
    token_sets_z = df_prep['text_clean_base'].astype(str).str.lower().map(lambda s: set(re.findall(r'[a-z]+', s)))
    z_rows = []
    for k_z in [20, 30]:
        nmf_z = NMF(n_components=k_z, init='nndsvda', max_iter=300, random_state=RANDOM_STATE).fit(X_tr_tw_tf)
        W_z = nmf_z.transform(X_213k_tf)
        rs_z = W_z.sum(axis=1)
        val_z = rs_z > 0
        W_zn = np.zeros_like(W_z, dtype=np.float64)
        W_zn[val_z] = W_z[val_z] / rs_z[val_z, None]
        tid_z = np.where(val_z, np.argmax(W_z, axis=1), -1)
        base_z = {ti: float((tid_z[val_z] == ti).mean()) for ti in range(k_z)}
        for o_ad, cfg in OLAY_TERIMLERI.items():
            m_t = token_sets_z.map(lambda ts, ks=cfg['kelimeler']: not ts.isdisjoint(ks)).values
            m_ev = val_z & m_t
            cand = []
            for ti in range(k_z):
                arg_ev = float((tid_z[m_ev] == ti).mean())
                soft_ev = float(W_zn[m_ev, ti].mean())
                b_arg = base_z[ti]
                zg = (arg_ev / b_arg) if b_arg > 0 else 0.0
                gc = (arg_ev * 100.0 >= 20.0) and (zg >= 3.0)
                cand.append((arg_ev, soft_ev, ti, b_arg, zg, gc))
            cand.sort(key=lambda x: (x[0], x[1]), reverse=True)
            any_p = any(x[5] for x in cand)
            for r_i, (arg_ev, soft_ev, ti, b_arg, zg, gc) in enumerate(cand[:3], start=1):
                ilk3_z = ', '.join(vocab_tw[np.argsort(nmf_z.components_[ti])[::-1][:3]])
                z_rows.append({
                    'model': f'NMF_k{k_z}', 'k': k_z, 'olay': o_ad,
                    'terimli_tweet_toplam': int(m_t.sum()), 'terimli_tweet_atanmis': int(m_ev.sum()),
                    'sira': r_i, 'konu_no': ti, 'ilk3_kelime': ilk3_z,
                    'yumusak_pay_pct': round(100.0 * soft_ev, 2),
                    'argmax_pay_pct': round(100.0 * arg_ev, 2),
                    'taban_argmax_pct': round(100.0 * b_arg, 2),
                    'zenginlesme_oran': round(zg, 2),
                    'kural_saglandi': bool(gc),
                    'kural_sonucu': 'içerik temelli beklenen konu' if gc else ('konu düzeyinde eşleşme yok' if not any_p else 'eşik altı'),
                    'olay_kural_ozeti': 'içerik temelli beklenen konu var' if any_p else 'konu düzeyinde eşleşme yok',
                })
    df_zeng = pd.DataFrame(z_rows)
    df_zeng.to_csv(ZENG_CSV, index=False, encoding='utf-8')

cols_zeng = ['olay', 'terimli_tweet_atanmis', 'sira', 'konu_no', 'ilk3_kelime', 'yumusak_pay_pct', 'argmax_pay_pct', 'taban_argmax_pct', 'zenginlesme_oran', 'kural_sonucu']
print('=== İÇERİK TEMELLİ ZENGİNLEŞTİRME · NMF k=20 (Zaman Boyutu Olmadan, İlk 3 Konu) ===')
print(df_zeng[df_zeng['k'] == 20][cols_zeng].to_string(index=False))
print('\\n=== İÇERİK TEMELLİ ZENGİNLEŞTİRME · NMF k=30 (Zaman Boyutu Olmadan, İlk 3 Konu) ===')
print(df_zeng[df_zeng['k'] == 30][cols_zeng].to_string(index=False))
k30_c15 = df_zeng[(df_zeng['k'] == 30) & (df_zeng['olay'] == 'Anneler Günü') & (df_zeng['konu_no'] == 15)].iloc[0]
print(f"\\nk=30 Anneler Günü Konu 15: argmax_pay_pct = %{k30_c15['argmax_pay_pct']:.2f} (eşik >= %20,00 altında; fark = -{20.0 - k30_c15['argmax_pay_pct']:.2f} puan), zenginleşme = {k30_c15['zenginlesme_oran']:.2f}x -> {k30_c15['kural_sonucu']}")
"""
)

md("""
---
## 5.11. `NMF k=20` Konu × Zaman Serisi, Beklenen Olay Eşleştirmesi ve Keşif Tablosu
""")

code(
    "5.6(a) anlamsal koşul kontrolünü doğrular, topic_id != -1 üzerinde günlük yumuşak ve argmax konu payı serileriyle topic_id=-1 oranını hesaplar; beklenen çiftlere (3-Anneler, 15-Anneler, 3-Babalar) ve açıklayıcı 3+15 satırına 5.6 kurallarını + duygu karışımı kontrolünü uygular; diğer 237 çift için Holm düzeltmeli keşif tablosunu çıkarır.",
    """
# 1) 5.6(a) Anlamsal Koşul Kontrolü (Beklenen çiftler için üst-15 kelime kesişimi)
beklenen_ciftler = [
    ('Anneler Günü', 3, '2009-05-10', False, 'beklenen'),
    ('Anneler Günü', 15, '2009-05-10', False, 'beklenen'),
    ('Babalar Günü', 3, '2009-06-21', True, 'beklenen'),
]
print('=== 5.6(a) ANLAMSAL KOŞUL DOĞRULAMASI (Üst-15 Kelime Kesişimi) ===')
for olay_ad, k_no, _, _, _ in beklenen_ciftler:
    ust15_set = set(w.strip() for w in final_top15[k_no].split(','))
    kesisim = sorted(ust15_set & OLAY_TERIMLERI[olay_ad]['kelimeler'])
    print(f'  Konu {k_no:2d} x {olay_ad:12s} | üst-15 kesişen terimler: {kesisim} | koşul={len(kesisim) > 0}')

# 2) Günlük topic_id == -1 ("Konu Atanamadı") serisi (sınıf kırılımıyla)
df_prep['konu_atanamadi'] = (~atanmis_213k).astype(int)
bos_gun_serisi = df_prep.groupby('day_str').agg(
    toplam_tweet=('konu_atanamadi', 'size'),
    atanmis_tweet=('topic_id', lambda s: int((s != -1).sum())),
    atanamadi_tweet=('konu_atanamadi', 'sum'),
    atanamadi_pct=('konu_atanamadi', lambda s: round(100.0 * s.mean(), 3))
).reset_index().sort_values('day_str')

bos_sinif_ozet = df_prep.groupby('y')['konu_atanamadi'].agg(toplam='size', atanamadi='sum')
bos_sinif_ozet['atanamadi_pct'] = (100.0 * bos_sinif_ozet['atanamadi'] / bos_sinif_ozet['toplam']).round(3)
bos_sinif_ozet.index = ['Olumsuz (y=0)', 'Olumlu (y=1)']
print('\\n=== topic_id = -1 ("Konu Atanamadı") GENEL VE SINIF ÖZETİ ===')
print(f"Günlük atanamadı oranı (48 gün): min={bos_gun_serisi['atanamadi_pct'].min():.2f}% | medyan={bos_gun_serisi['atanamadi_pct'].median():.2f}% | maks={bos_gun_serisi['atanamadi_pct'].max():.2f}%")
print(bos_sinif_ozet.to_string())

# 3) topic_id != -1 tweet'ler üzerinden günlük yumuşak pay ve argmax payı serisi
df_atanmis = df_prep[atanmis_213k].copy().reset_index(drop=True)
W_at_norm = W_norm_213k[atanmis_213k]
am_at = df_atanmis['topic_id'].values

gun_sirali = sorted(gun_serileri['day_str'].tolist())
gun_day_dt = {r['day_str']: r['day_dt'] for _, r in gun_serileri.iterrows()}
gun_kucuk = {r['day_str']: bool(r['kucuk_gun_lt1000']) for _, r in gun_serileri.iterrows()}
gun_blok17 = {r['day_str']: bool(r['blok_17_25_haz']) for _, r in gun_serileri.iterrows()}

gun_indeksleri = {g: np.where(df_atanmis['day_str'].values == g)[0] for g in gun_sirali}

soft_gun_df = pd.DataFrame({'day_str': gun_sirali})
soft_gun_df['day_dt'] = [gun_day_dt[g] for g in gun_sirali]
soft_gun_df['toplam_tweet'] = [int((df_prep['day_str'].values == g).sum()) for g in gun_sirali]
soft_gun_df['atanmis_tweet'] = [len(gun_indeksleri[g]) for g in gun_sirali]
soft_gun_df['atanamadi_pct'] = soft_gun_df['day_str'].map(bos_gun_serisi.set_index('day_str')['atanamadi_pct'])
soft_gun_df['kucuk_gun_lt1000'] = [gun_kucuk[g] for g in gun_sirali]
soft_gun_df['blok_17_25_haz'] = [gun_blok17[g] for g in gun_sirali]

argmax_gun_df = soft_gun_df[['day_str', 'day_dt', 'toplam_tweet', 'atanmis_tweet', 'kucuk_gun_lt1000', 'blok_17_25_haz']].copy()

for t_i in range(20):
    soft_gun_df[f'soft_k{t_i}'] = [float(W_at_norm[gun_indeksleri[g], t_i].mean()) for g in gun_sirali]
    argmax_gun_df[f'argmax_k{t_i}'] = [float((am_at[gun_indeksleri[g]] == t_i).mean()) for g in gun_sirali]

soft_gun_df['soft_k3_15'] = soft_gun_df['soft_k3'] + soft_gun_df['soft_k15']
argmax_gun_df['argmax_k3_15'] = argmax_gun_df['argmax_k3'] + argmax_gun_df['argmax_k15']
soft_gun_df.to_csv(os.path.join(OUT_DIR, 'adim5_nmf_k20_gunluk_konu_serisi.csv'), index=False)

# 4) Ortak 5.6(b-d) test yardımcısı (hem yumuşak hem argmax için)
def cift_bootstrap_testi(olay_vals, komsu_day_shares, n_boot=2000, seed=RANDOM_STATE):
    o_mean = float(np.mean(olay_vals))
    o_ci_alt, o_ci_ust = bootstrap_mean_ci(olay_vals, n_boot=n_boot, seed=seed)
    n_k = len(komsu_day_shares)
    k_mean = float(np.mean(komsu_day_shares)) if n_k > 0 else np.nan
    _, k_ci_ust = bootstrap_mean_ci(komsu_day_shares, n_boot=n_boot, seed=seed)
    oran = (o_mean / k_mean) if (k_mean and k_mean > 0) else np.inf
    ci_ok = bool(o_ci_alt > k_ci_ust) if not np.isnan(k_ci_ust) else False
    p_val = perm_pvalue(olay_vals, komsu_day_shares, n_perm=n_boot, seed=seed)
    return {
        'olay_pay_pct': round(100.0 * o_mean, 3),
        'olay_ci95_alt': round(100.0 * o_ci_alt, 3),
        'olay_ci95_ust': round(100.0 * o_ci_ust, 3),
        'komsu_ort_pct': round(100.0 * k_mean, 3) if not np.isnan(k_mean) else np.nan,
        'komsu_ci95_ust': round(100.0 * k_ci_ust, 3) if not np.isnan(k_ci_ust) else np.nan,
        'oran': round(float(oran), 2) if np.isfinite(oran) else np.inf,
        'ci_ok': ci_ok,
        'p_raw': round(float(p_val), 4)
    }

def komsu_mask_al(g_str, sadece_17_25=False):
    g_dt = pd.Timestamp(g_str)
    if sadece_17_25:
        return (
            (soft_gun_df['day_dt'] >= pd.Timestamp('2009-06-17')) &
            (soft_gun_df['day_dt'] <= pd.Timestamp('2009-06-25')) &
            (soft_gun_df['day_str'] != g_str) & (~soft_gun_df['kucuk_gun_lt1000'])
        )
    return (
        (soft_gun_df['day_dt'] >= g_dt - pd.Timedelta(days=7)) &
        (soft_gun_df['day_dt'] <= g_dt + pd.Timedelta(days=7)) &
        (soft_gun_df['day_str'] != g_str) & (~soft_gun_df['kucuk_gun_lt1000'])
    )

def eslestirme_degerlendir(olay_ad, konu_spec, g_str, sadece_17_25, rol_etiket):
    kmask = komsu_mask_al(g_str, sadece_17_25)
    n_k = int(kmask.sum())
    idx_o = gun_indeksleri[g_str]
    if isinstance(konu_spec, int):
        s_vals = W_at_norm[idx_o, konu_spec]
        a_vals = (am_at[idx_o] == konu_spec).astype(float)
        s_komsu = soft_gun_df.loc[kmask, f'soft_k{konu_spec}'].values
        a_komsu = argmax_gun_df.loc[kmask, f'argmax_k{konu_spec}'].values
        kar_et = kar_map.loc[konu_spec, 'etiket']
        kar_j = kar_map.loc[konu_spec, 'ort_jaccard']
        konu_ad = f'Konu {konu_spec}'
    else:
        s_vals = W_at_norm[idx_o, 3] + W_at_norm[idx_o, 15]
        a_vals = np.isin(am_at[idx_o], [3, 15]).astype(float)
        s_komsu = soft_gun_df.loc[kmask, 'soft_k3_15'].values
        a_komsu = argmax_gun_df.loc[kmask, 'argmax_k3_15'].values
        kar_et = 'kararlı (>=0.5) [3 & 15]'
        kar_j = round(float((kar_map.loc[3, 'ort_jaccard'] + kar_map.loc[15, 'ort_jaccard']) / 2), 4)
        konu_ad = 'Konu 3+15'

    res_s = cift_bootstrap_testi(s_vals, s_komsu, n_boot=2000, seed=RANDOM_STATE)
    res_a = cift_bootstrap_testi(a_vals, a_komsu, n_boot=2000, seed=RANDOM_STATE)

    if res_s['ci_ok'] and res_a['ci_ok']:
        tanim_durum = 'eşleşti (yumuşak + argmax)'
    elif res_s['ci_ok'] ^ res_a['ci_ok']:
        tanim_durum = 'tanıma duyarlı'
    else:
        tanim_durum = 'eşleşmedi'

    notlar = []
    if n_k < 5:
        notlar.append('güvenilmez (<5 komşu)')
    if pd.Timestamp(g_str) >= pd.Timestamp('2009-06-17'):
        notlar.append('%100 olumsuz blok')
    # Komşu penceresindeki <1000 tweet günleri bilgisi
    g_dt = pd.Timestamp(g_str)
    lt1000_komsu = soft_gun_df.loc[
        (soft_gun_df['day_dt'] >= g_dt - pd.Timedelta(days=7)) &
        (soft_gun_df['day_dt'] <= g_dt + pd.Timedelta(days=7)) &
        (soft_gun_df['kucuk_gun_lt1000']), 'day_str'
    ].tolist()
    if lt1000_komsu:
        notlar.append(f"<1000 hariç: {','.join(lt1000_komsu)}")

    return {
        'rol': rol_etiket,
        'olay': olay_ad,
        'test_gunu': g_str,
        'konu': konu_ad,
        'kararlilik': kar_et,
        'ort_jaccard': kar_j,
        'atanmis_gun_tweet': len(idx_o),
        'n_komsu': n_k,
        'yumusak_olay_pct': res_s['olay_pay_pct'],
        'yumusak_ci95': f"[{res_s['olay_ci95_alt']}, {res_s['olay_ci95_ust']}]",
        'yumusak_komsu_pct': res_s['komsu_ort_pct'],
        'yumusak_komsu_ust': res_s['komsu_ci95_ust'],
        'yumusak_oran': res_s['oran'],
        'yumusak_ci_ok': res_s['ci_ok'],
        'yumusak_p_raw': res_s['p_raw'],
        'argmax_olay_pct': res_a['olay_pay_pct'],
        'argmax_ci95': f"[{res_a['olay_ci95_alt']}, {res_a['olay_ci95_ust']}]",
        'argmax_komsu_pct': res_a['komsu_ort_pct'],
        'argmax_komsu_ust': res_a['komsu_ci95_ust'],
        'argmax_oran': res_a['oran'],
        'argmax_ci_ok': res_a['ci_ok'],
        'argmax_p_raw': res_a['p_raw'],
        'sonuc_etiket': tanim_durum,
        'uyari': '; '.join(notlar) if notlar else '-'
    }

beklenen_satirlar = [
    eslestirme_degerlendir(olay_ad, k_no, g_str, s17, rol)
    for olay_ad, k_no, g_str, s17, rol in beklenen_ciftler + [('Anneler Günü', '3+15', '2009-05-10', False, 'önceden kaydedilmemiş, açıklayıcı')]
]
df_beklenen_es = pd.DataFrame(beklenen_satirlar)
df_beklenen_es.to_csv(os.path.join(OUT_DIR, 'adim5_nmf_k20_beklenen_eslestirme.csv'), index=False)

print('\\n=== 5.11a. BEKLENEN KONU–OLAY ÇİFTLERİ VE AÇIKLAYICI 3+15 SONUCU (Yumuşak + Argmax) ===')
cols_bkl = ['rol', 'olay', 'test_gunu', 'konu', 'kararlilik', 'n_komsu',
            'yumusak_olay_pct', 'yumusak_komsu_pct', 'yumusak_komsu_ust', 'yumusak_oran', 'yumusak_ci_ok', 'yumusak_p_raw',
            'argmax_olay_pct', 'argmax_komsu_pct', 'argmax_komsu_ust', 'argmax_oran', 'argmax_ci_ok', 'argmax_p_raw',
            'sonuc_etiket', 'uyari']
print(df_beklenen_es[cols_bkl].to_string(index=False))

# 5) 5.6(f) Duygu Karışımı Tutarlılık Kontrolü (y=1 olumlu vs y=0 olumsuz ayrı)
duygu_rows = []
for olay_ad, k_spec, g_str, s17, rol in beklenen_ciftler + [('Anneler Günü', '3+15', '2009-05-10', False, 'önceden kaydedilmemiş, açıklayıcı')]:
    kmask = komsu_mask_al(g_str, s17)
    komsu_gun_list = soft_gun_df.loc[kmask, 'day_str'].tolist()
    for y_val, y_ad in [(1, 'Olumlu (y=1)'), (0, 'Olumsuz (y=0)')]:
        sub_o_mask = (df_atanmis['day_str'].values == g_str) & (df_atanmis['y'].values == y_val)
        n_o_y = int(sub_o_mask.sum())
        if n_o_y == 0:
            duygu_rows.append({
                'rol': rol, 'olay': olay_ad, 'test_gunu': g_str,
                'konu': f'Konu {k_spec}' if isinstance(k_spec, int) else 'Konu 3+15',
                'duygu': y_ad, 'olay_tweet': 0,
                'yumusak_olay_pct': np.nan, 'yumusak_komsu_pct': np.nan, 'yumusak_oran': np.nan,
                'argmax_olay_pct': np.nan, 'argmax_komsu_pct': np.nan, 'argmax_oran': np.nan,
                'not': 'tek sınıflı (%100 olumsuz dönem)'
            })
            continue

        if isinstance(k_spec, int):
            s_o = float(W_at_norm[sub_o_mask, k_spec].mean())
            a_o = float((am_at[sub_o_mask] == k_spec).mean())
            s_k_vals, a_k_vals = [], []
            for kg in komsu_gun_list:
                km = (df_atanmis['day_str'].values == kg) & (df_atanmis['y'].values == y_val)
                if km.sum() > 0:
                    s_k_vals.append(float(W_at_norm[km, k_spec].mean()))
                    a_k_vals.append(float((am_at[km] == k_spec).mean()))
        else:
            s_o = float((W_at_norm[sub_o_mask, 3] + W_at_norm[sub_o_mask, 15]).mean())
            a_o = float(np.isin(am_at[sub_o_mask], [3, 15]).mean())
            s_k_vals, a_k_vals = [], []
            for kg in komsu_gun_list:
                km = (df_atanmis['day_str'].values == kg) & (df_atanmis['y'].values == y_val)
                if km.sum() > 0:
                    s_k_vals.append(float((W_at_norm[km, 3] + W_at_norm[km, 15]).mean()))
                    a_k_vals.append(float(np.isin(am_at[km], [3, 15]).mean()))

        s_k = float(np.mean(s_k_vals)) if s_k_vals else np.nan
        a_k = float(np.mean(a_k_vals)) if a_k_vals else np.nan
        duygu_rows.append({
            'rol': rol, 'olay': olay_ad, 'test_gunu': g_str,
            'konu': f'Konu {k_spec}' if isinstance(k_spec, int) else 'Konu 3+15',
            'duygu': y_ad, 'olay_tweet': n_o_y,
            'yumusak_olay_pct': round(100 * s_o, 2), 'yumusak_komsu_pct': round(100 * s_k, 2),
            'yumusak_oran': round(s_o / s_k, 2) if (s_k and s_k > 0) else np.inf,
            'argmax_olay_pct': round(100 * a_o, 2), 'argmax_komsu_pct': round(100 * a_k, 2),
            'argmax_oran': round(a_o / a_k, 2) if (a_k and a_k > 0) else np.inf,
            'not': '%100 olumsuz blok' if pd.Timestamp(g_str) >= pd.Timestamp('2009-06-17') else '-'
        })

df_duygu_k = pd.DataFrame(duygu_rows)
df_duygu_k.to_csv(os.path.join(OUT_DIR, 'adim5_nmf_k20_duygu_kontrol.csv'), index=False)
print('\\n=== 5.6(f) DUYGU KARIŞIMI TUTARLILIK KONTROLÜ ===')
print(df_duygu_k.to_string(index=False))

# 6) Keşif Tablosu (B = 20.000, benzersiz (test_gunu, konu) bazında etkin 217 test)
KESIF_CACHE_CSV = os.path.join(OUT_DIR, 'adim5_nmf_k20_kesif_tablosu.csv')

beklenen_anahtar_gd = {(g, k) for _, k, g, _, _ in beklenen_ciftler}
gun_olay_harita = {}
for olay_ad, cfg in OLAY_TERIMLERI.items():
    for g_str in cfg['gunler']:
        if g_str not in gun_olay_harita:
            gun_olay_harita[g_str] = {'olaylar': [olay_ad], 'sadece_17_25': cfg['sadece_17_25']}
        else:
            gun_olay_harita[g_str]['olaylar'].append(olay_ad)
            gun_olay_harita[g_str]['sadece_17_25'] = gun_olay_harita[g_str]['sadece_17_25'] or cfg['sadece_17_25']

def gun_vektor_bootstrap_ozet(mat_day, komsu_day_mat, n_boot=20000, chunk=2000, seed=RANDOM_STATE):
    # Tek bir olay gününde tüm konular için eşzamanlı B=20.000 bootstrap dağılımı (bellek dostu parçalı)
    n_o, n_topics = mat_day.shape
    n_k = komsu_day_mat.shape[0]
    rng = np.random.RandomState(seed)
    boot_o = np.empty((n_boot, n_topics), dtype=np.float64)
    for start in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - start)
        idx_b = rng.randint(0, n_o, size=(sz, n_o))
        # Her konu için günlük ortalama (döngü ile bellek sınırı < 80 MB kalır)
        for ti in range(n_topics):
            boot_o[start:start + sz, ti] = mat_day[:, ti][idx_b].mean(axis=1)

    idx_k = rng.randint(0, n_k, size=(n_boot, n_k))
    boot_k = np.empty((n_boot, n_topics), dtype=np.float64)
    for ti in range(n_topics):
        boot_k[:, ti] = komsu_day_mat[:, ti][idx_k].mean(axis=1)

    o_mean = mat_day.mean(axis=0)
    o_alt = np.percentile(boot_o, 2.5, axis=0)
    o_ust = np.percentile(boot_o, 97.5, axis=0)
    k_mean = komsu_day_mat.mean(axis=0)
    k_ust = np.percentile(boot_k, 97.5, axis=0)
    p_raw = np.maximum(np.mean(boot_o <= boot_k, axis=0), 1.0 / (n_boot + 1))
    return o_mean, o_alt, o_ust, k_mean, k_ust, p_raw

if (not RUN_FULL_GRID) and os.path.exists(KESIF_CACHE_CSV):
    df_kesif = pd.read_csv(KESIF_CACHE_CSV)
    if 'n_boot' not in df_kesif.columns or int(df_kesif['n_boot'].iloc[0]) != 20000 or len(df_kesif) != 217:
        RUN_KESIF_NOW = True
    else:
        RUN_KESIF_NOW = False
else:
    RUN_KESIF_NOW = True

if RUN_KESIF_NOW:
    print('Keşif tablosu B = 20.000 ile hesaplanıyor (11 benzersiz olay günü, 217 etkin test)...', flush=True)
    kesif_rows = []
    soft_cols = [f'soft_k{i}' for i in range(20)]
    argmax_cols = [f'argmax_k{i}' for i in range(20)]

    for g_str in sorted(gun_olay_harita.keys()):
        info = gun_olay_harita[g_str]
        olay_etiket = ' / '.join(info['olaylar']) + (' (çift olay penceresi)' if len(info['olaylar']) > 1 else '')
        s17 = info['sadece_17_25']
        kmask = komsu_mask_al(g_str, s17)
        n_k = int(kmask.sum())
        idx_o = gun_indeksleri[g_str]

        mat_o_s = W_at_norm[idx_o, :]
        mat_o_a = (am_at[idx_o, None] == np.arange(20)[None, :]).astype(np.float64)
        kmat_s = soft_gun_df.loc[kmask, soft_cols].values
        kmat_a = argmax_gun_df.loc[kmask, argmax_cols].values

        os_m, os_alt, os_ust, ks_m, ks_ust, ps_raw = gun_vektor_bootstrap_ozet(mat_o_s, kmat_s, n_boot=20000, seed=RANDOM_STATE)
        oa_m, oa_alt, oa_ust, ka_m, ka_ust, pa_raw = gun_vektor_bootstrap_ozet(mat_o_a, kmat_a, n_boot=20000, seed=RANDOM_STATE)

        g_dt = pd.Timestamp(g_str)
        lt1000_komsu = soft_gun_df.loc[
            (soft_gun_df['day_dt'] >= g_dt - pd.Timedelta(days=7)) &
            (soft_gun_df['day_dt'] <= g_dt + pd.Timedelta(days=7)) &
            (soft_gun_df['kucuk_gun_lt1000']), 'day_str'
        ].tolist()
        notlar = []
        if n_k < 5:
            notlar.append('güvenilmez (<5 komşu)')
        if g_dt >= pd.Timestamp('2009-06-17'):
            notlar.append('%100 olumsuz blok')
        if lt1000_komsu:
            notlar.append(f"<1000 hariç: {','.join(lt1000_komsu)}")
        uyari_str = '; '.join(notlar) if notlar else '-'

        for t_i in range(20):
            if (g_str, t_i) in beklenen_anahtar_gd:
                continue
            s_oran = (os_m[t_i] / ks_m[t_i]) if ks_m[t_i] > 0 else np.inf
            a_oran = (oa_m[t_i] / ka_m[t_i]) if ka_m[t_i] > 0 else np.inf
            ci_s = bool(os_alt[t_i] > ks_ust[t_i])
            ci_a = bool(oa_alt[t_i] > ka_ust[t_i])
            kesif_rows.append({
                'rol': 'keşif · önceden kaydedilmemiş',
                'olay': olay_etiket,
                'test_gunu': g_str,
                'konu': f'Konu {t_i}',
                'kararlilik': kar_map.loc[t_i, 'etiket'],
                'ort_jaccard': kar_map.loc[t_i, 'ort_jaccard'],
                'atanmis_gun_tweet': len(idx_o),
                'n_komsu': n_k,
                'n_boot': 20000,
                'yumusak_olay_pct': round(100.0 * os_m[t_i], 3),
                'yumusak_ci95': f"[{round(100.0 * os_alt[t_i], 3)}, {round(100.0 * os_ust[t_i], 3)}]",
                'yumusak_komsu_pct': round(100.0 * ks_m[t_i], 3),
                'yumusak_komsu_ust': round(100.0 * ks_ust[t_i], 3),
                'yumusak_oran': round(float(s_oran), 2),
                'yumusak_ci_ok': ci_s,
                'yumusak_p_raw': round(float(ps_raw[t_i]), 5),
                'argmax_olay_pct': round(100.0 * oa_m[t_i], 3),
                'argmax_ci95': f"[{round(100.0 * oa_alt[t_i], 3)}, {round(100.0 * oa_ust[t_i], 3)}]",
                'argmax_komsu_pct': round(100.0 * ka_m[t_i], 3),
                'argmax_komsu_ust': round(100.0 * ka_ust[t_i], 3),
                'argmax_oran': round(float(a_oran), 2),
                'argmax_ci_ok': ci_a,
                'argmax_p_raw': round(float(pa_raw[t_i]), 5),
                'uyari': uyari_str
            })

    df_kesif = pd.DataFrame(kesif_rows)
    m_kesif = len(df_kesif)
    for col_p, col_h in [('yumusak_p_raw', 'yumusak_p_holm'), ('argmax_p_raw', 'argmax_p_holm')]:
        ord_p = np.argsort(df_kesif[col_p].values)
        h_adj = np.empty(m_kesif)
        rmax = 0.0
        for rnk, idx_k in enumerate(ord_p):
            v = (m_kesif - rnk) * df_kesif.loc[idx_k, col_p]
            rmax = max(rmax, v)
            h_adj[idx_k] = min(1.0, rmax)
        df_kesif[col_h] = np.round(h_adj, 5)

    def etiketle_kesif(row):
        cs, ca = bool(row['yumusak_ci_ok']), bool(row['argmax_ci_ok'])
        hs, ha = (row['yumusak_p_holm'] < 0.05), (row['argmax_p_holm'] < 0.05)
        if cs and ca and hs and ha:
            base_et = 'keşif · Holm geçti (yumuşak + argmax)'
        elif cs and ca:
            base_et = 'ham koşul geçti, Holm geçmedi'
        elif cs ^ ca:
            base_et = 'tanıma duyarlı (Holm geçti)' if (hs or ha) else 'tanıma duyarlı (Holm geçmedi)'
        else:
            base_et = 'eşleşmedi'
        if row['test_gunu'] in {'2009-06-04', '2009-06-14'} and (cs or ca or hs or ha):
            return base_et + ' — saat kapsamı kısıtlı, yorumlanamaz'
        return base_et

    df_kesif['sonuc_etiket'] = df_kesif.apply(etiketle_kesif, axis=1)
    df_kesif.to_csv(KESIF_CACHE_CSV, index=False)
else:
    # Önbellekten yüklense dahi saat kapsamı kısıtlı gün etiketini güncelle
    def guncelle_etiket_saat(row):
        et = str(row['sonuc_etiket'])
        if row['test_gunu'] in {'2009-06-04', '2009-06-14'} and (bool(row['yumusak_ci_ok']) or bool(row['argmax_ci_ok']) or row['yumusak_p_holm'] < 0.05 or row['argmax_p_holm'] < 0.05):
            if 'saat kapsamı kısıtlı' not in et:
                return et + ' — saat kapsamı kısıtlı, yorumlanamaz'
        return et
    df_kesif['sonuc_etiket'] = df_kesif.apply(guncelle_etiket_saat, axis=1)
    df_kesif.to_csv(KESIF_CACHE_CSV, index=False)

m_kesif = len(df_kesif)
print(f'\\n=== 5.11b. KEŞİF TABLOSU (B = 20.000 · Tekrarsız {len(gun_olay_harita)} Gün, Etkin {m_kesif} Test) ===')
print(f'Etkin keşif karşılaştırması: {m_kesif} (14 Haz çift olay penceresi tekilleştirildi; alpha=0.05 düzeyinde tesadüfen ~{0.05*m_kesif:.2f} eşleşme beklenir).')
kesif_holm_y = int((df_kesif['yumusak_p_holm'] < 0.05).sum())
kesif_holm_a = int((df_kesif['argmax_p_holm'] < 0.05).sum())
kesif_holm_herikisi = int(((df_kesif['yumusak_p_holm'] < 0.05) & (df_kesif['argmax_p_holm'] < 0.05)).sum())
print(f'Holm (p_holm < 0.05) geçen: yumuşak={kesif_holm_y}/{m_kesif} | argmax={kesif_holm_a}/{m_kesif} | her iki tanım={kesif_holm_herikisi}/{m_kesif}')

kesif_onemli = df_kesif[
    df_kesif['yumusak_ci_ok'] | df_kesif['argmax_ci_ok'] |
    (df_kesif['yumusak_p_holm'] < 0.05) | (df_kesif['argmax_p_holm'] < 0.05)
].sort_values(['test_gunu', 'argmax_oran'], ascending=[True, False])
print(f'En az bir tanımda ham CI koşulunu veya p_holm < 0.05 sağlayan satırlar ({len(kesif_onemli)} / {m_kesif}):')
cols_ksf = ['rol', 'test_gunu', 'olay', 'konu', 'kararlilik', 'n_komsu',
            'yumusak_olay_pct', 'yumusak_komsu_pct', 'yumusak_oran', 'yumusak_ci_ok', 'yumusak_p_raw', 'yumusak_p_holm',
            'argmax_olay_pct', 'argmax_komsu_pct', 'argmax_oran', 'argmax_ci_ok', 'argmax_p_raw', 'argmax_p_holm',
            'sonuc_etiket', 'uyari']
print(kesif_onemli[cols_ksf].to_string(index=False))

# 7) Beklenen olay konuları ve topic_id=-1 zaman serisi grafiği
fig, axes = plt.subplots(2, 2, figsize=(15, 9), sharex=True)
ser_dt = soft_gun_df['day_dt']

def susle_ax(ax, title, ylabel):
    for _, rr in soft_gun_df[soft_gun_df['kucuk_gun_lt1000']].iterrows():
        ax.axvline(rr['day_dt'], color='gray', linestyle=':', alpha=0.65, lw=1.0)
    ax.axvspan(pd.Timestamp('2009-06-17'), pd.Timestamp('2009-06-25'), color='red', alpha=0.10, label='17–25 Haz (%100 olumsuz)')
    ax.axvline(pd.Timestamp('2009-05-10'), color='#d62728', linestyle='--', alpha=0.75, lw=1.1, label='Anneler Günü (10 May)')
    ax.axvline(pd.Timestamp('2009-06-21'), color='#8c564b', linestyle='--', alpha=0.75, lw=1.1, label='Babalar Günü (21 Haz)')
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7.5)

ax = axes[0, 0]
ax.plot(ser_dt, soft_gun_df['soft_k3'] * 100, 'o-', lw=1.4, ms=3.5, label='Yumuşak Pay (%)')
ax.plot(ser_dt, argmax_gun_df['argmax_k3'] * 100, 's--', lw=1.2, ms=3.0, alpha=0.8, label='Argmax Payı (%)')
susle_ax(ax, 'Konu 3 (kararlı · 0.707) — Anneler & Babalar Beklenen', 'Konu Payı (%)')

ax = axes[0, 1]
ax.plot(ser_dt, soft_gun_df['soft_k15'] * 100, 'o-', lw=1.4, ms=3.5, label='Yumuşak Pay (%)')
ax.plot(ser_dt, argmax_gun_df['argmax_k15'] * 100, 's--', lw=1.2, ms=3.0, alpha=0.8, label='Argmax Payı (%)')
susle_ax(ax, 'Konu 15 (kararlı · 0.667) — Anneler Beklenen', 'Konu Payı (%)')

ax = axes[1, 0]
ax.plot(ser_dt, soft_gun_df['soft_k3_15'] * 100, 'o-', lw=1.4, ms=3.5, label='Yumuşak Pay (%)')
ax.plot(ser_dt, argmax_gun_df['argmax_k3_15'] * 100, 's--', lw=1.2, ms=3.0, alpha=0.8, label='Argmax Payı (%)')
susle_ax(ax, 'Konu 3+15 Toplamı (Önceden Kaydedilmemiş, Açıklayıcı)', 'Konu Payı (%)')

ax = axes[1, 1]
ax.plot(ser_dt, soft_gun_df['atanamadi_pct'], 'o-', color='#9467bd', lw=1.4, ms=3.5, label='topic_id = -1 (%)')
susle_ax(ax, 'Konu Atanamadı (topic_id = -1) Günlük Oranı (%)', 'Boş Belge Oranı (%)')

for ax in axes[1, :]:
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    ax.tick_params(axis='x', rotation=30)

plt.suptitle('NMF k=20 (Genişletilmiş Twitter) · Beklenen Konu Payları ve topic_id = -1 Zaman Serisi', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'adim5_nmf_k20_olay_zaman_serisi.png'), dpi=150)
plt.show()
"""
)

md("""
---
## 5.12. Yöntem Ekleri *(Önceden Kaydedilmemiş — Beklenen Çift Sonuçlarını Değiştirmez)*

Bu bölümdeki ek duyarlılık analizleri dondurulmuş `5.6` eşleştirme kararını **değiştirmez**, yalnızca **`önceden kaydedilmemiş, yöntem eki`** etiketiyle raporlanır:
1. **Haftanın Günü (Pazar) Kontrolü:** `10 Mayıs` ve `21 Haziran` Pazar günleridir. `6 Nisan–15 Haziran` (`>=1000` tweet, `10 Mayıs` hariç) Pazar vs hafta içi farkı, `±14` gün yalnızca Pazar komşu kontrolü ve `17–25 Haziran` bloğu için Pazar düzeltmesi hesaplanır.
2. **Terimsiz Duyarlılık:** İlgili olay terim kümesini içeren tweet'ler hem pay hem paydadan çıkarılarak `Konu 3` ve `Konu 15` yeniden ölçülür *(yorumsuz)*.
3. **PDT Saat Kapsamı (`0–23`) ve Yeniden Ağırlıklandırma:** Olay günlerinin PDT saat dağılımları komşularla kıyaslanır; ham hacmi düşük günler (`4 Haz: 7.842`, `14 Haz: 8.272`) işaretlenir ve komşu saat dağılımına göre yeniden ağırlıklandırılmış paylar yan yana sunulur.
4. **Katalog Şartı Özeti:** Yumuşak ve sert `argmax` tanımları yan yana raporlanır.
""")

code(
    "Yöntem Eki 2–5: Haftanın günü (Pazar) kontrolü + Babalar Günü düzeltmesi, terimsiz duyarlılık (yorumsuz), PDT saat kapsamı + yeniden ağırlıklandırma ve katalog şartı tablosunu üretip sonuclar/ altına kaydeder.",
    """
soft_gun_df['dow_num'] = soft_gun_df['day_dt'].dt.dayofweek
argmax_gun_df['dow_num'] = soft_gun_df['day_dt'].dt.dayofweek

# ------------------------------------------------------------------
# YÖNTEM EKİ 2: HAFTANIN GÜNÜ (PAZAR) KONTROLÜ
# ------------------------------------------------------------------
mask_6nis_15haz_pzr_haric = (
    (soft_gun_df['day_dt'] <= pd.Timestamp('2009-06-15')) &
    (~soft_gun_df['kucuk_gun_lt1000']) &
    (soft_gun_df['day_str'] != '2009-05-10')
)
df_ref_s = soft_gun_df.loc[mask_6nis_15haz_pzr_haric].copy()
df_ref_a = argmax_gun_df.loc[mask_6nis_15haz_pzr_haric].copy()

print('=== 5.12a. YÖNTEM EKİ: HAFTANIN GÜNÜ (PAZAR) KONTROLÜ [önceden kaydedilmemiş, yöntem eki] ===')
pzr_2a_rows = []
pzr_fark_harita = {}
for k_no in [3, 15]:
    for tanim, df_src, col_p in [('Yumuşak', df_ref_s, f'soft_k{k_no}'), ('Argmax', df_ref_a, f'argmax_k{k_no}')]:
        pazar_vals = df_src.loc[df_src['dow_num'] == 6, col_p].values
        haftaici_vals = df_src.loc[df_src['dow_num'] <= 4, col_p].values
        pazardisi_vals = df_src.loc[df_src['dow_num'] != 6, col_p].values
        mu_pzr = float(np.mean(pazar_vals))
        mu_hi = float(np.mean(haftaici_vals))
        mu_pd = float(np.mean(pazardisi_vals))
        pzr_fark_harita[(k_no, tanim)] = {
            'delta_hi': mu_pzr - mu_hi,
            'oran_hi': mu_pzr / mu_hi,
            'delta_pd': mu_pzr - mu_pd,
            'oran_pd': mu_pzr / mu_pd,
        }
        pzr_2a_rows.append({
            'rol': 'önceden kaydedilmemiş, yöntem eki',
            'konu': f'Konu {k_no}', 'tanim': tanim,
            'n_pazar': len(pazar_vals), 'n_haftaici': len(haftaici_vals), 'n_pazardisi_pzt_cmt': len(pazardisi_vals),
            'pazar_ort_pct': round(100 * mu_pzr, 3),
            'haftaici_ort_pct': round(100 * mu_hi, 3),
            'pazar_eksi_haftaici_puan': round(100 * (mu_pzr - mu_hi), 3),
            'pazar_bolu_haftaici': round(mu_pzr / mu_hi, 3),
            'pazardisi_ort_pct': round(100 * mu_pd, 3),
            'pazar_eksi_pazardisi_puan': round(100 * (mu_pzr - mu_pd), 3),
            'pazar_bolu_pazardisi': round(mu_pzr / mu_pd, 3),
        })
df_pzr_2a = pd.DataFrame(pzr_2a_rows)
df_pzr_2a.to_csv(os.path.join(OUT_DIR, 'adim5_yontem_eki_pazar_etkisi.csv'), index=False)
print('(a) 6 Nis–15 Haz (>=1000 tweet, 10 May hariç) Pazar vs Hafta içi:')
print(df_pzr_2a.to_string(index=False))

# (b) +-14 gün yalnızca Pazar komşularla kıyas (Pazar < 3 -> güvenilmez)
pzr_2b_rows = []
for olay_ad, k_no, g_str, s17, _ in beklenen_ciftler:
    g_dt = pd.Timestamp(g_str)
    if s17:
        kmask_pzr = (
            (soft_gun_df['day_dt'] >= pd.Timestamp('2009-06-17')) &
            (soft_gun_df['day_dt'] <= pd.Timestamp('2009-06-25')) &
            (soft_gun_df['day_str'] != g_str) & (~soft_gun_df['kucuk_gun_lt1000']) &
            (soft_gun_df['dow_num'] == 6)
        )
        pencere_not = '17–25 Haz bloğu içi Pazar'
    else:
        kmask_pzr = (
            (soft_gun_df['day_dt'] >= g_dt - pd.Timedelta(days=14)) &
            (soft_gun_df['day_dt'] <= g_dt + pd.Timedelta(days=14)) &
            (soft_gun_df['day_str'] != g_str) & (~soft_gun_df['kucuk_gun_lt1000']) &
            (soft_gun_df['dow_num'] == 6)
        )
        pencere_not = '+-14 gün Pazar komşular'
    pzr_gunler = soft_gun_df.loc[kmask_pzr, 'day_str'].tolist()
    n_pzr = len(pzr_gunler)
    idx_o = gun_indeksleri[g_str]
    s_o = float(W_at_norm[idx_o, k_no].mean())
    a_o = float((am_at[idx_o] == k_no).mean())
    if n_pzr > 0:
        s_k = float(soft_gun_df.loc[kmask_pzr, f'soft_k{k_no}'].mean())
        a_k = float(argmax_gun_df.loc[kmask_pzr, f'argmax_k{k_no}'].mean())
        s_oran, a_oran = round(s_o / s_k, 2), round(a_o / a_k, 2)
    else:
        s_k, a_k, s_oran, a_oran = np.nan, np.nan, np.nan, np.nan
    pzr_2b_rows.append({
        'rol': 'önceden kaydedilmemiş, yöntem eki',
        'olay': olay_ad, 'test_gunu': g_str, 'konu': f'Konu {k_no}',
        'pencere': pencere_not, 'n_pazar_komsu': n_pzr,
        'pazar_komsular': ','.join(pzr_gunler) if pzr_gunler else 'YOK',
        'yumusak_olay_pct': round(100 * s_o, 3),
        'yumusak_pazar_komsu_pct': round(100 * s_k, 3) if not np.isnan(s_k) else np.nan,
        'yumusak_oran': s_oran,
        'argmax_olay_pct': round(100 * a_o, 3),
        'argmax_pazar_komsu_pct': round(100 * a_k, 3) if not np.isnan(a_k) else np.nan,
        'argmax_oran': a_oran,
        'guvenilirlik': 'güvenilmez (<3 Pazar)' if n_pzr < 3 else 'yeterli (>=3 Pazar)'
    })
# Bilgi amaçlı: Babalar Günü için blok dışı +-14 gün Pazarlar da eklenir
kmask_bg_tum = (
    (soft_gun_df['day_dt'] >= pd.Timestamp('2009-06-21') - pd.Timedelta(days=14)) &
    (soft_gun_df['day_dt'] <= pd.Timestamp('2009-06-21') + pd.Timedelta(days=14)) &
    (soft_gun_df['day_str'] != '2009-06-21') & (~soft_gun_df['kucuk_gun_lt1000']) &
    (soft_gun_df['dow_num'] == 6)
)
bg_pzr_gunler = soft_gun_df.loc[kmask_bg_tum, 'day_str'].tolist()
s_o_bg = float(W_at_norm[gun_indeksleri['2009-06-21'], 3].mean())
a_o_bg = float((am_at[gun_indeksleri['2009-06-21']] == 3).mean())
s_k_bg = float(soft_gun_df.loc[kmask_bg_tum, 'soft_k3'].mean())
a_k_bg = float(argmax_gun_df.loc[kmask_bg_tum, 'argmax_k3'].mean())
pzr_2b_rows.append({
    'rol': 'önceden kaydedilmemiş, yöntem eki',
    'olay': 'Babalar Günü', 'test_gunu': '2009-06-21', 'konu': 'Konu 3',
    'pencere': '+-14 gün blok dışı dahil Pazar (referans)', 'n_pazar_komsu': len(bg_pzr_gunler),
    'pazar_komsular': ','.join(bg_pzr_gunler),
    'yumusak_olay_pct': round(100 * s_o_bg, 3),
    'yumusak_pazar_komsu_pct': round(100 * s_k_bg, 3),
    'yumusak_oran': round(s_o_bg / s_k_bg, 2),
    'argmax_olay_pct': round(100 * a_o_bg, 3),
    'argmax_pazar_komsu_pct': round(100 * a_k_bg, 3),
    'argmax_oran': round(a_o_bg / a_k_bg, 2),
    'guvenilirlik': 'güvenilmez (<3 Pazar)' if len(bg_pzr_gunler) < 3 else 'yeterli (>=3 Pazar)'
})
df_pzr_2b = pd.DataFrame(pzr_2b_rows)
print('\\n(b) Yalnızca Pazar Komşularla (+-14 gün, <3 Pazar -> güvenilmez):')
print(df_pzr_2b.to_string(index=False))

# (c) Babalar Günü için Pazar farkıyla düzeltilmiş oran (17-25 Haz bloğu 7 hafta içi + 1 Cumartesi = 0 Pazar)
kmask_1725_bg = komsu_mask_al('2009-06-21', True)
komsu_dow_1725 = soft_gun_df.loc[kmask_1725_bg, 'dow_num'].value_counts().to_dict()
duzeltme_rows = []
for tanim, df_src, col_p, val_o in [
    ('Yumuşak', soft_gun_df, 'soft_k3', s_o_bg),
    ('Argmax', argmax_gun_df, 'argmax_k3', a_o_bg),
]:
    ham_k_ort = float(df_src.loc[kmask_1725_bg, col_p].mean())
    d_hi = pzr_fark_harita[(3, tanim)]['delta_hi']
    r_hi = pzr_fark_harita[(3, tanim)]['oran_hi']
    d_pd = pzr_fark_harita[(3, tanim)]['delta_pd']
    r_pd = pzr_fark_harita[(3, tanim)]['oran_pd']
    # Eklemeli (komşu + (Pazar - Hafta içi)) ve Çarpımsal (komşu * (Pazar / Hafta içi))
    duz_eklemeli_hi = ham_k_ort + d_hi
    duz_carpimsal_hi = ham_k_ort * r_hi
    duz_eklemeli_pd = ham_k_ort + d_pd
    duz_carpimsal_pd = ham_k_ort * r_pd
    duzeltme_rows.append({
        'rol': 'önceden kaydedilmemiş, yöntem eki',
        'olay': 'Babalar Günü (Konu 3)', 'tanim': tanim,
        'olay_gunu_pct': round(100 * val_o, 3),
        'ham_17_25_komsu_pct': round(100 * ham_k_ort, 3),
        'ham_oran': round(val_o / ham_k_ort, 2),
        'duz_eklemeli_hi_taban_pct': round(100 * duz_eklemeli_hi, 3),
        'duz_eklemeli_hi_oran': round(val_o / duz_eklemeli_hi, 2),
        'duz_carpimsal_hi_taban_pct': round(100 * duz_carpimsal_hi, 3),
        'duz_carpimsal_hi_oran': round(val_o / duz_carpimsal_hi, 2),
        'duz_eklemeli_pd_taban_pct': round(100 * duz_eklemeli_pd, 3),
        'duz_eklemeli_pd_oran': round(val_o / duz_eklemeli_pd, 2),
    })
print(f'\\n(c) Babalar Günü (21 Haz, Konu 3) Pazar Düzeltmeli Oran (17–25 Haz komşu gün dağılımı dow={komsu_dow_1725}, 0 Pazar):')
print(pd.DataFrame(duzeltme_rows).to_string(index=False))

# ------------------------------------------------------------------
# YÖNTEM EKİ 3: TERİMSİZ DUYARLILIK (Yorumsuz)
# ------------------------------------------------------------------
terimsiz_ciftler = [(o, k, g, s) for o, k, g, s, _ in beklenen_ciftler] + [('Babalar Günü', 15, '2009-06-21', True)]
terimsiz_rows = []
for olay_ad, k_no, g_str, s17 in terimsiz_ciftler:
    col_ind = f'ind_{olay_ad}'
    mask_terimsiz = (df_atanmis[col_ind].values == 0)
    idx_o_tf = np.where((df_atanmis['day_str'].values == g_str) & mask_terimsiz)[0]
    kmask = komsu_mask_al(g_str, s17)
    komsu_days = soft_gun_df.loc[kmask, 'day_str'].tolist()

    s_o_vals = W_at_norm[idx_o_tf, k_no]
    a_o_vals = (am_at[idx_o_tf] == k_no).astype(float)

    s_k_days, a_k_days = [], []
    for kg in komsu_days:
        idx_k = np.where((df_atanmis['day_str'].values == kg) & mask_terimsiz)[0]
        s_k_days.append(float(W_at_norm[idx_k, k_no].mean()))
        a_k_days.append(float((am_at[idx_k] == k_no).mean()))

    res_s_tf = cift_bootstrap_testi(s_o_vals, np.array(s_k_days), n_boot=2000, seed=RANDOM_STATE)
    res_a_tf = cift_bootstrap_testi(a_o_vals, np.array(a_k_days), n_boot=2000, seed=RANDOM_STATE)
    terimsiz_rows.append({
        'rol': 'önceden kaydedilmemiş, yöntem eki',
        'olay': olay_ad, 'test_gunu': g_str, 'konu': f'Konu {k_no}',
        'terimsiz_olay_tweet': len(idx_o_tf),
        'cikarilan_terimli_tweet': int((df_atanmis['day_str'].values == g_str).sum()) - len(idx_o_tf),
        'yumusak_olay_pct': res_s_tf['olay_pay_pct'],
        'yumusak_ci95': f"[{res_s_tf['olay_ci95_alt']}, {res_s_tf['olay_ci95_ust']}]",
        'yumusak_komsu_pct': res_s_tf['komsu_ort_pct'],
        'yumusak_komsu_ust': res_s_tf['komsu_ci95_ust'],
        'yumusak_oran': res_s_tf['oran'],
        'yumusak_ci_ok': res_s_tf['ci_ok'],
        'argmax_olay_pct': res_a_tf['olay_pay_pct'],
        'argmax_ci95': f"[{res_a_tf['olay_ci95_alt']}, {res_a_tf['olay_ci95_ust']}]",
        'argmax_komsu_pct': res_a_tf['komsu_ort_pct'],
        'argmax_komsu_ust': res_a_tf['argmax_komsu_ust'] if 'argmax_komsu_ust' in res_a_tf else res_a_tf['komsu_ci95_ust'],
        'argmax_oran': res_a_tf['oran'],
        'argmax_ci_ok': res_a_tf['ci_ok'],
    })
df_terimsiz = pd.DataFrame(terimsiz_rows)
df_terimsiz.to_csv(os.path.join(OUT_DIR, 'adim5_yontem_eki_terimsiz_duyarlilik.csv'), index=False)
print('\\n=== 5.12b. YÖNTEM EKİ: TERİMSİZ DUYARLILIK [önceden kaydedilmemiş, yöntem eki] ===')
print(df_terimsiz.to_string(index=False))
print('Gözlem: terimsiz oranlar 0,97x-1,08x, CI koşulu sağlanmadı.')

# ------------------------------------------------------------------
# YÖNTEM EKİ 4: PDT SAAT KAPSAMI (0-23) VE YENİDEN AĞIRLIKLANDIRMA
# ------------------------------------------------------------------
df_atanmis['saat'] = pd.to_datetime(df_atanmis['dt']).dt.hour
df_prep['saat'] = pd.to_datetime(df_prep['dt']).dt.hour

ham_hacim_olay_notu = {
    '2009-05-10': 26029, '2009-05-30': 103673, '2009-06-04': 7842,
    '2009-06-05': 58757, '2009-06-06': 111676, '2009-06-07': 96350,
    '2009-06-14': 8272, '2009-06-21': 16360
}

saat_gun_rows = []
for g_str, ham_n in ham_hacim_olay_notu.items():
    s17 = (g_str == '2009-06-21')
    kmask = komsu_mask_al(g_str, s17)
    komsu_list = soft_gun_df.loc[kmask, 'day_str'].tolist()

    hr_o = df_prep[df_prep['day_str'] == g_str]['saat'].value_counts().reindex(range(24), fill_value=0).values
    hr_k = df_prep[df_prep['day_str'].isin(komsu_list)]['saat'].value_counts().reindex(range(24), fill_value=0).values
    p_o = hr_o / hr_o.sum()
    p_k = hr_k / hr_k.sum()
    tv_mesafe = 0.5 * float(np.sum(np.abs(p_o - p_k)))
    aktif_saat = int((hr_o > 0).sum())
    komsu_aktif_saat = int((hr_k > 0).sum())
    uyari_h = 'DÜŞÜK HAM HACİM (<10.000)' if ham_n < 10000 else ('KISMİ SAAT (<24s)' if aktif_saat < 24 else 'tam (24s)')
    saat_gun_rows.append({
        'rol': 'önceden kaydedilmemiş, yöntem eki',
        'olay_gunu': g_str,
        'ham_1_6M_tweet': ham_n,
        'temiz_213k_tweet': int(hr_o.sum()),
        'aktif_saat_24': aktif_saat,
        'komsu_aktif_saat_24': komsu_aktif_saat,
        'saat_tv_mesafesi': round(tv_mesafe, 3),
        'eksik_saat_sayisi': 24 - aktif_saat,
        'kapsam_uyari': uyari_h
    })
df_saat_kapsam = pd.DataFrame(saat_gun_rows)
df_saat_kapsam.to_csv(os.path.join(OUT_DIR, 'adim5_yontem_eki_saat_kapsami.csv'), index=False)
print('\\n=== 5.12c. YÖNTEM EKİ: OLAY GÜNLERİ PDT SAAT KAPSAMI (0–23) ===')
print(df_saat_kapsam.to_string(index=False))

# Komşu saat dağılımına göre yeniden ağırlıklandırılmış paylar (beklenen çiftler + 3+15 + terim serileri)
saat_reweight_rows = []
for olay_ad, k_spec, g_str, s17, _ in beklenen_ciftler + [('Anneler Günü', '3+15', '2009-05-10', False, 'açıklayıcı')]:
    kmask = komsu_mask_al(g_str, s17)
    komsu_list = soft_gun_df.loc[kmask, 'day_str'].tolist()
    sub_o = df_atanmis[df_atanmis['day_str'] == g_str]
    sub_k = df_atanmis[df_atanmis['day_str'].isin(komsu_list)]

    q_h = sub_k['saat'].value_counts().reindex(range(24), fill_value=0).values.astype(float)
    q_h = q_h / q_h.sum()

    idx_o_all = np.where(df_atanmis['day_str'].values == g_str)[0]
    hrs_o = df_atanmis.loc[idx_o_all, 'saat'].values
    if isinstance(k_spec, int):
        s_vec = W_at_norm[idx_o_all, k_spec]
        a_vec = (am_at[idx_o_all] == k_spec).astype(float)
        k_s_ort = float(soft_gun_df.loc[kmask, f'soft_k{k_spec}'].mean())
        k_a_ort = float(argmax_gun_df.loc[kmask, f'argmax_k{k_spec}'].mean())
        konu_lbl = f'Konu {k_spec}'
    else:
        s_vec = W_at_norm[idx_o_all, 3] + W_at_norm[idx_o_all, 15]
        a_vec = np.isin(am_at[idx_o_all], [3, 15]).astype(float)
        k_s_ort = float(soft_gun_df.loc[kmask, 'soft_k3_15'].mean())
        k_a_ort = float(argmax_gun_df.loc[kmask, 'argmax_k3_15'].mean())
        konu_lbl = 'Konu 3+15'

    orig_s, orig_a = float(s_vec.mean()), float(a_vec.mean())
    w_sum, rw_s, rw_a = 0.0, 0.0, 0.0
    for h in range(24):
        hm = (hrs_o == h)
        if hm.sum() > 0 and q_h[h] > 0:
            w_sum += q_h[h]
            rw_s += q_h[h] * float(s_vec[hm].mean())
            rw_a += q_h[h] * float(a_vec[hm].mean())
    rw_s /= w_sum
    rw_a /= w_sum
    saat_reweight_rows.append({
        'rol': 'önceden kaydedilmemiş, yöntem eki',
        'olay': olay_ad, 'test_gunu': g_str, 'konu': konu_lbl,
        'aktif_saat_kapsanan_komsu_payi_pct': round(100 * w_sum, 2),
        'orijinal_yumusak_pct': round(100 * orig_s, 3),
        'saat_ag_yumusak_pct': round(100 * rw_s, 3),
        'saat_ag_yumusak_oran': round(rw_s / k_s_ort, 2),
        'orijinal_argmax_pct': round(100 * orig_a, 3),
        'saat_ag_argmax_pct': round(100 * rw_a, 3),
        'saat_ag_argmax_oran': round(rw_a / k_a_ort, 2),
    })

# Terim serileri için de düşük saat kapsamlı günler dahil saat-ağırlıklı karşılaştırma
for olay_ad, cfg in OLAY_TERIMLERI.items():
    col_ind = f'ind_{olay_ad}'
    for g_str in cfg['gunler']:
        if g_str not in ham_hacim_olay_notu:
            continue
        kmask = komsu_mask_al(g_str, cfg['sadece_17_25'])
        komsu_list = soft_gun_df.loc[kmask, 'day_str'].tolist()
        sub_o = df_prep[df_prep['day_str'] == g_str]
        sub_k = df_prep[df_prep['day_str'].isin(komsu_list)]
        q_h = sub_k['saat'].value_counts().reindex(range(24), fill_value=0).values.astype(float)
        q_h = q_h / q_h.sum()
        orig_t = float(sub_o[col_ind].mean())
        k_t = float(gun_serileri.loc[gun_serileri['day_str'].isin(komsu_list), f'{olay_ad}_pay'].mean())
        w_sum, rw_t = 0.0, 0.0
        for h in range(24):
            hm = (sub_o['saat'].values == h)
            if hm.sum() > 0 and q_h[h] > 0:
                w_sum += q_h[h]
                rw_t += q_h[h] * float(sub_o.loc[hm, col_ind].mean())
        rw_t /= w_sum if w_sum > 0 else 1.0
        saat_reweight_rows.append({
            'rol': 'önceden kaydedilmemiş, yöntem eki (terim düzeyi)',
            'olay': olay_ad, 'test_gunu': g_str, 'konu': 'Terim Payı',
            'aktif_saat_kapsanan_komsu_payi_pct': round(100 * w_sum, 2),
            'orijinal_yumusak_pct': round(100 * orig_t, 3),
            'saat_ag_yumusak_pct': round(100 * rw_t, 3),
            'saat_ag_yumusak_oran': round(rw_t / k_t, 2) if k_t > 0 else np.inf,
            'orijinal_argmax_pct': np.nan, 'saat_ag_argmax_pct': np.nan, 'saat_ag_argmax_oran': np.nan,
        })
df_saat_rw = pd.DataFrame(saat_reweight_rows)
df_saat_rw.to_csv(os.path.join(OUT_DIR, 'adim5_yontem_eki_saat_agirlikli.csv'), index=False)
print('\\nOrijinal vs Komşu Saat Dağılımına Göre Yeniden Ağırlıklandırılmış Paylar:')
print(df_saat_rw.to_string(index=False))

# ------------------------------------------------------------------
# YÖNTEM EKİ 5: KATALOG ŞARTI YAN YANA ÖZET
# ------------------------------------------------------------------
print('\\n=== 5.12d. KATALOG ŞARTI (Yumuşak + Argmax Yan Yana) ===')
print(df_beklenen_es[df_beklenen_es['rol'] == 'beklenen'][
    ['olay', 'test_gunu', 'konu', 'yumusak_ci_ok', 'argmax_ci_ok', 'sonuc_etiket']
].to_string(index=False))

# ------------------------------------------------------------------
# ÖN EK 0b: KEŞİFTE HOLM GEÇEN 4 SATIR İÇİN SAAT KAPSAMI VE AĞIRLIKLI PAY/ORAN
# ------------------------------------------------------------------
holm4_ciftler = [
    ('2009-06-04', 12, 'NBA Finalleri', False),
    ('2009-06-14', 1, 'İran Seçimi / NBA Finalleri (çift olay penceresi)', False),
    ('2009-06-14', 17, 'İran Seçimi / NBA Finalleri (çift olay penceresi)', False),
    ('2009-06-15', 4, 'İran Seçimi', False),
]
holm_saat_rows = []
for g_str, k_no, o_ad, s17 in holm4_ciftler:
    kmask = komsu_mask_al(g_str, s17)
    komsu_list = soft_gun_df.loc[kmask, 'day_str'].tolist()
    sub_o = df_atanmis[df_atanmis['day_str'] == g_str]
    sub_k = df_atanmis[df_atanmis['day_str'].isin(komsu_list)]
    n_aktif_saat = int(df_prep.loc[df_prep['day_str'] == g_str, 'saat'].nunique())

    q_h = sub_k['saat'].value_counts().reindex(range(24), fill_value=0).values.astype(float)
    q_h = q_h / q_h.sum()

    idx_o_all = np.where(df_atanmis['day_str'].values == g_str)[0]
    hrs_o = df_atanmis.loc[idx_o_all, 'saat'].values
    s_vec = W_at_norm[idx_o_all, k_no]
    a_vec = (am_at[idx_o_all] == k_no).astype(float)
    k_s_ort = float(soft_gun_df.loc[kmask, f'soft_k{k_no}'].mean())
    k_a_ort = float(argmax_gun_df.loc[kmask, f'argmax_k{k_no}'].mean())
    orig_s, orig_a = float(s_vec.mean()), float(a_vec.mean())

    w_sum, rw_s, rw_a = 0.0, 0.0, 0.0
    for h in range(24):
        hm = (hrs_o == h)
        if hm.sum() > 0 and q_h[h] > 0:
            w_sum += q_h[h]
            rw_s += q_h[h] * float(s_vec[hm].mean())
            rw_a += q_h[h] * float(a_vec[hm].mean())
    rw_s /= w_sum
    rw_a /= w_sum

    etiket_h = 'keşif · Holm geçti — saat kapsamı kısıtlı, yorumlanamaz' if n_aktif_saat <= 12 else 'keşif · Holm geçti (24/24 saat kapsamlı)'
    holm_saat_rows.append({
        'rol': 'önceden kaydedilmemiş, yöntem eki',
        'test_gunu': g_str, 'olay': o_ad, 'konu': f'Konu {k_no}',
        'kararlilik': kar_map.loc[k_no, 'etiket'],
        'aktif_saat_sayisi': n_aktif_saat,
        'kismi_gun_le12': int(n_aktif_saat <= 12),
        'kapsanan_komsu_saat_pct': round(100 * w_sum, 2),
        'orijinal_yumusak_pct': round(100 * orig_s, 3),
        'saat_ag_yumusak_pct': round(100 * rw_s, 3),
        'orijinal_yumusak_oran': round(orig_s / k_s_ort, 2),
        'saat_ag_yumusak_oran': round(rw_s / k_s_ort, 2),
        'orijinal_argmax_pct': round(100 * orig_a, 3),
        'saat_ag_argmax_pct': round(100 * rw_a, 3),
        'orijinal_argmax_oran': round(orig_a / k_a_ort, 2),
        'saat_ag_argmax_oran': round(rw_a / k_a_ort, 2),
        'etiket': etiket_h
    })
df_holm_saat = pd.DataFrame(holm_saat_rows)
df_holm_saat.to_csv(os.path.join(OUT_DIR, 'adim5_kesif_holm_saat_duyarlilik.csv'), index=False)
print('\\n=== 5.12e. KEŞİFTE HOLM GEÇEN 4 SATIR: SAAT KAPSAMI VE YENİDEN AĞIRLIKLANDIRMA ===')
print(df_holm_saat.to_string(index=False))
"""
)

code(
    "Terimsiz duyarlılık tablosuna eklenen Babalar Günü x Konu 15 (21 Haziran) satırını diğer üç satırla birlikte gösterir (yorumsuz; Babalar Günü x konu 15 önceden kaydedilmemiş bir keşiftir).",
    """
df_ter_guncel = pd.read_csv(os.path.join(OUT_DIR, 'adim5_yontem_eki_terimsiz_duyarlilik.csv'))
print('=== TERİMSİZ DUYARLILIK TABLOSU (Babalar Günü x Konu 15 Dahil, 4 Satır) ===')
print(df_ter_guncel.to_string(index=False))
print('Not: Babalar Günü x konu 15 önceden kaydedilmemiş bir keşiftir.')
"""
)

md("""
---
## 5.13. Konu Bazında Haftalık Eğilim (`g1` Çıktısı · Yorumsuz)
`17–25 Haziran` bloğu ve kısmi günler (`aktif_saat_sayisi <= 12`) hariç tutularak (`16` tam gün, `7` hafta: `W16, W18, W19, W20, W22, W23, W25`) her konunun haftalık pay serisi üzerinde doğrusal eğimi (`puan/hafta`) ve hafta-bazlı bootstrap %95 güven aralığı (`B = 2.000`, sabit tohum `42`) hesaplanır.
""")

code(
    "17-25 Haz bloğu ve <=12 saatlik kısmi günler hariç tutularak 20 konunun haftalık doğrusal eğimini ve bootstrap %95 GA'sını hesaplar; en çok artan 3 ve azalan 3 konuyu yazdırır.",
    """
gun_aktif_saat = df_prep.groupby('day_str')['saat'].nunique().to_dict()
soft_gun_df['aktif_saat_sayisi'] = soft_gun_df['day_str'].map(gun_aktif_saat)
soft_gun_df['kismi_gun_bayragi'] = (soft_gun_df['aktif_saat_sayisi'] <= 12).astype(int)

df_atanmis['aktif_saat_sayisi'] = df_atanmis['day_str'].map(gun_aktif_saat)
df_atanmis['hafta'] = pd.to_datetime(df_atanmis['dt']).dt.isocalendar().week.astype(int)
elig_mask_at = (~(pd.to_datetime(df_atanmis['day']) >= pd.Timestamp('2009-06-17'))) & (df_atanmis['aktif_saat_sayisi'] > 12)

df_elig_at = df_atanmis[elig_mask_at].copy()
W_elig_norm = W_at_norm[elig_mask_at.values]
am_elig = am_at[elig_mask_at.values]
haftalar_elig = sorted(df_elig_at['hafta'].unique().tolist())

hafta_soft_mat = np.zeros((len(haftalar_elig), 20))
hafta_arg_mat = np.zeros((len(haftalar_elig), 20))
for hi, hno in enumerate(haftalar_elig):
    mh = (df_elig_at['hafta'].values == hno)
    hafta_soft_mat[hi] = W_elig_norm[mh].mean(axis=0)
    for ki in range(20):
        hafta_arg_mat[hi, ki] = float((am_elig[mh] == ki).mean())

def hafta_egim_bootstrap(x_arr, y_arr, n_boot=2000, seed=RANDOM_STATE):
    rng = np.random.RandomState(seed)
    x = np.asarray(x_arr, dtype=float)
    y = np.asarray(y_arr, dtype=float)
    slope = float(np.polyfit(x, y, 1)[0])
    slopes = []
    n_w = len(x)
    while len(slopes) < n_boot:
        idx_b = rng.randint(0, n_w, size=n_w)
        xb = x[idx_b]
        if np.std(xb) > 0:
            yb = y[idx_b]
            xm, ym = xb.mean(), yb.mean()
            slopes.append(float(np.sum((xb - xm) * (yb - ym)) / np.sum((xb - xm) ** 2)))
    return slope, float(np.percentile(slopes, 2.5)), float(np.percentile(slopes, 97.5))

x_wks = np.array(haftalar_elig, dtype=float)
egim_rows = []
for k_no in range(20):
    sl_s, ci_s_alt, ci_s_ust = hafta_egim_bootstrap(x_wks, hafta_soft_mat[:, k_no] * 100.0, n_boot=2000, seed=RANDOM_STATE + k_no)
    sl_a, ci_a_alt, ci_a_ust = hafta_egim_bootstrap(x_wks, hafta_arg_mat[:, k_no] * 100.0, n_boot=2000, seed=RANDOM_STATE + 100 + k_no)
    egim_rows.append({
        'konu_no': k_no,
        'kararlilik': kar_map.loc[k_no, 'etiket'],
        'ilk3_kelime': ', '.join([w.strip() for w in final_top15[k_no].split(',')][:3]),
        'yumusak_egim_puan_hafta': round(sl_s, 4),
        'yumusak_ci95_alt': round(ci_s_alt, 4),
        'yumusak_ci95_ust': round(ci_s_ust, 4),
        'argmax_egim_puan_hafta': round(sl_a, 4),
        'argmax_ci95_alt': round(ci_a_alt, 4),
        'argmax_ci95_ust': round(ci_a_ust, 4),
    })

df_egim = pd.DataFrame(egim_rows).sort_values('yumusak_egim_puan_hafta', ascending=False).reset_index(drop=True)
df_egim.to_csv(os.path.join(OUT_DIR, 'adim5_nmf_k20_haftalik_egilim.csv'), index=False)

print(f'Haftalık eğilim kapsamı: {df_elig_at["day_str"].nunique()} tam gün, {len(haftalar_elig)} hafta ({haftalar_elig}), {len(df_elig_at):,} atanmış tweet.')
print('\\n=== EN ÇOK ARTAN 3 KONU (Yumuşak Haftalık Eğime Göre, Puan/Hafta) ===')
print(df_egim.head(3).to_string(index=False))
print('\\n=== EN ÇOK AZALAN 3 KONU (Yumuşak Haftalık Eğime Göre, Puan/Hafta) ===')
print(df_egim.tail(3).sort_values('yumusak_egim_puan_hafta', ascending=True).to_string(index=False))
"""
)

md("""
---
## 5.14 k=50 ek analizi: ÖN KAYIT *(Tarih: 2026-12-06)*

1. Motivasyon: k=20 konuları olaya özgül ayrışmadı (tam eşleşen konu 3 isimlendirilemedi; keşifler terim kaynaklı). Bu önceden kaydedilmemiş bir ek analizdir.
2. YALNIZCA k=50 denenecek, tek deneme. Sonuç ne olursa olsun başka k (30, 40, 60 vb.) denenmeyecek ve bu kural değiştirilmeyecek.
3. Model: topic_50k eğitim bölümü, aynı vectorizer (STOP_TWITTER, min_df=10, max_df=0.50, 2.980 terim), NMF(n_components=50, init='nndsvda', max_iter=300, random_state=42); 213k temiz kümeye yalnızca transform.
4. İçerik temelli beklenen konu: olay terimli tweet'lerde argmax payı >= %20 VE zenginleşme >= 3x (k=20'deki kural). Beş olay terim kümesi dondurulmuş listedir (Anneler, Babalar, BGT, İran, NBA).
5. Kararlılık: kuralı geçen konular için 3 farklı %80 alt örnekte (aynı yöntem, aynı sözlük) konu bazında üst-15 Jaccard; >= 0,5 "kararlı".
6. Olaya özgül adlandırılmış konu tanımı: (i) 4'ü geçer, (ii) kararlıdır, (iii) iki kodlayıcı bağımsız olarak temsilî 10 tweet'in en az 7'sinin olayla ilgili olduğunu işaretler ve isim olayla ilişkilidir (bu insan adımıdır, ajan yapmaz), (iv) zaman kriterini sağlar.
7. Zaman kriteri: 5.6 kriteri (komşu +-7 gün, olay günü hariç, >=1.000 tweet'li günler, yumuşak VE argmax, bootstrap B = 20.000), duygu karışımı kontrolü, saat kapsamı kontrolü ve saat-ağırlıklı oran.
8. Kapsam: yalnızca 4'ü geçen konular analiz edilir; 50 konu x tüm olay günü keşif taraması YAPILMAYACAK. Terimsiz duyarlılık çalıştırılmayacak (olaya özgül bir konu zaten o terimlerden oluşur); onun yerine olay terimli tweet'lerin konudaki payı (kesinlik) raporlanacak.
9. Raporlama: sonuç olumsuz olsa da yazılır; k=20 sonuçları silinmez, yanına konur.
""")

md("""
---
## 5.14 k=50 ek analizi (önceden kaydedilmemiş; ön kayıt yukarıda; k=20 sonuçları değişmedi)
Yukarıdaki ön kayıt kuralları değiştirilmeden `NMF(n_components=50, init='nndsvda', max_iter=300, random_state=42)` (`topic_50k` eğitim bölümü, `STOP_TWITTER`, `2.980` terim) çalıştırılmış ve `213.496` temiz tweet'e yalnızca `.transform(...)` uygulanmıştır (`k=20` sonuçları korunur). Kuralı geçen konular için yerel isimlendirme şablonu `yerel_kullanim/isimlendirme_NMF_k50_gecenler.csv` dosyasına yazılmıştır (defterde tweet metni gösterilmez).
""")

code(
    "k=50 ek analizi sonuç tablolarını (zenginleştirme ilk 3 konu, kuralı geçen konular için 3x%80 kararlılık, kesinlik, 5.6 B=20.000 zaman kriteri, duygu karışımı, saat kapsamı ve saat-ağırlıklı oran) sonuclar/ önbelleğinden veya model çalıştırarak gösterir (tweet metni gösterilmez).",
    """
K50_ZENG_CSV = os.path.join(OUT_DIR, 'adim5_k50_icerik_temelli_zenginlesme.csv')
K50_KAR_CSV = os.path.join(OUT_DIR, 'adim5_k50_gecen_konular_kararlilik.csv')
K50_KES_CSV = os.path.join(OUT_DIR, 'adim5_k50_gecen_konular_kesinlik.csv')
K50_ZAM_CSV = os.path.join(OUT_DIR, 'adim5_k50_zaman_eslestirme.csv')
K50_DUY_CSV = os.path.join(OUT_DIR, 'adim5_k50_duygu_kontrol.csv')
K50_SAAT_CSV = os.path.join(OUT_DIR, 'adim5_k50_saat_agirlikli.csv')

k50_files = [K50_ZENG_CSV, K50_KAR_CSV, K50_KES_CSV, K50_ZAM_CSV, K50_DUY_CSV, K50_SAAT_CSV]
if (not RUN_FULL_GRID) and all(os.path.exists(p) for p in k50_files):
    df_z50 = pd.read_csv(K50_ZENG_CSV)
    df_kar50 = pd.read_csv(K50_KAR_CSV)
    df_kes50 = pd.read_csv(K50_KES_CSV)
    df_zam50 = pd.read_csv(K50_ZAM_CSV)
    df_duy50 = pd.read_csv(K50_DUY_CSV)
    df_saat50 = pd.read_csv(K50_SAAT_CSV)
else:
    nmf_k50 = NMF(n_components=50, init='nndsvda', max_iter=300, random_state=RANDOM_STATE).fit(X_tr_tw_tf)
    W_50 = nmf_k50.transform(X_213k_tf)
    rs_50 = W_50.sum(axis=1)
    val_50 = rs_50 > 0
    W_50n = np.zeros_like(W_50, dtype=np.float64)
    W_50n[val_50] = W_50[val_50] / rs_50[val_50, None]
    tid_50 = np.where(val_50, np.argmax(W_50, axis=1), -1)
    base_50 = {ti: float((tid_50[val_50] == ti).mean()) for ti in range(50)}
    top15_50 = [', '.join(vocab_tw[np.argsort(c)[::-1][:15]]) for c in nmf_k50.components_]

    z50_rows, pass_pairs_50 = [], []
    for o_ad, cfg in OLAY_TERIMLERI.items():
        m_t = df_prep[f'ind_{o_ad}'].values == 1
        m_ev = val_50 & m_t
        cand = []
        for ti in range(50):
            arg_ev = float((tid_50[m_ev] == ti).mean())
            soft_ev = float(W_50n[m_ev, ti].mean())
            b_arg = base_50[ti]
            zg = (arg_ev / b_arg) if b_arg > 0 else 0.0
            gc = (arg_ev * 100.0 >= 20.0) and (zg >= 3.0)
            cand.append((arg_ev, soft_ev, ti, b_arg, zg, gc))
        cand.sort(key=lambda x: (x[0], x[1]), reverse=True)
        any_p = any(x[5] for x in cand)
        for _, _, ti, _, _, gc in cand:
            if gc:
                pass_pairs_50.append((o_ad, ti))
        for r_i, (arg_ev, soft_ev, ti, b_arg, zg, gc) in enumerate(cand[:3], start=1):
            ilk3 = ', '.join(vocab_tw[np.argsort(nmf_k50.components_[ti])[::-1][:3]])
            z50_rows.append({
                'model': 'NMF_k50', 'k': 50, 'olay': o_ad,
                'terimli_tweet_toplam': int(m_t.sum()), 'terimli_tweet_atanmis': int(m_ev.sum()),
                'sira': r_i, 'konu_no': ti, 'ilk3_kelime': ilk3,
                'yumusak_pay_pct': round(100.0 * soft_ev, 2),
                'argmax_pay_pct': round(100.0 * arg_ev, 2),
                'taban_argmax_pct': round(100.0 * b_arg, 2),
                'zenginlesme_oran': round(zg, 2),
                'kural_saglandi': bool(gc),
                'kural_sonucu': 'içerik temelli beklenen konu' if gc else ('konu düzeyinde eşleşme yok' if not any_p else 'eşik altı'),
                'olay_kural_ozeti': 'içerik temelli beklenen konu var' if any_p else 'konu düzeyinde eşleşme yok',
            })
    df_z50 = pd.DataFrame(z50_rows)
    df_z50.to_csv(K50_ZENG_CSV, index=False)

    pass_topics_50 = sorted(set(ti for _, ti in pass_pairs_50))
    rng_s50 = np.random.RandomState(RANDOM_STATE)
    n_tr_k = X_tr_tw_tf.shape[0]
    sub_idx_50 = [rng_s50.choice(n_tr_k, size=int(round(0.80 * n_tr_k)), replace=False) for _ in range(3)]
    ref_sets_50 = [set(vocab_tw[np.argsort(c)[::-1][:15]]) for c in nmf_k50.components_]
    pts_50 = np.zeros((50, 3))
    for s_i, idx_s in enumerate(sub_idx_50):
        sm = NMF(n_components=50, init='nndsvda', max_iter=300, random_state=RANDOM_STATE).fit(X_tr_tw_tf[idx_s])
        ss = [set(vocab_tw[np.argsort(c)[::-1][:15]]) for c in sm.components_]
        ri, ci = linear_sum_assignment(-jaccard_matrix(ref_sets_50, ss))
        for r, c in zip(ri, ci):
            pts_50[r, s_i] = jaccard_matrix(ref_sets_50, ss)[r, c]
    df_kar50 = pd.DataFrame([{
        'k': 50, 'konu_no': ti,
        'j_alt1': round(float(pts_50[ti, 0]), 4),
        'j_alt2': round(float(pts_50[ti, 1]), 4),
        'j_alt3': round(float(pts_50[ti, 2]), 4),
        'ort_jaccard': round(float(pts_50[ti].mean()), 4),
        'etiket': 'kararlı (>=0.5)' if pts_50[ti].mean() >= 0.50 else 'kararsız',
        'ust_15_kelime': top15_50[ti],
    } for ti in pass_topics_50])
    df_kar50.to_csv(K50_KAR_CSV, index=False)
    kar50_m = df_kar50.set_index('konu_no')

    df_kes50 = pd.DataFrame([{
        'olay': o_ad, 'konu_no': ti, 'kararlilik': kar50_m.loc[ti, 'etiket'],
        'argmax_tweet_sayisi': int((tid_50 == ti).sum()),
        'olay_terimli_tweet': int(((tid_50 == ti) & (df_prep[f'ind_{o_ad}'].values == 1)).sum()),
        'kesinlik_pct': round(100.0 * ((tid_50 == ti) & (df_prep[f'ind_{o_ad}'].values == 1)).sum() / max(1, int((tid_50 == ti).sum())), 2),
    } for o_ad, ti in pass_pairs_50])
    df_kes50.to_csv(K50_KES_CSV, index=False)

    df_at50 = df_prep[val_50].copy().reset_index(drop=True)
    W_at50, am_at50 = W_50n[val_50], tid_50[val_50]
    gun_ind50 = {g: np.where(df_at50['day_str'].values == g)[0] for g in gun_sirali}
    sg50 = soft_gun_df[['day_str', 'day_dt', 'kucuk_gun_lt1000']].copy()
    for ti in pass_topics_50:
        sg50[f'soft_k{ti}'] = [float(W_at50[gun_ind50[g], ti].mean()) for g in gun_sirali]
        sg50[f'argmax_k{ti}'] = [float((am_at50[gun_ind50[g]] == ti).mean()) for g in gun_sirali]

    zam50_rows, duy50_rows, saat50_rows = [], [], []
    for o_ad, ti in pass_pairs_50:
        cfg = OLAY_TERIMLERI[o_ad]
        for g_str in cfg['gunler']:
            km = komsu_mask_al(g_str, cfg['sadece_17_25'])
            kd = sg50.loc[km, 'day_str'].tolist()
            io = gun_ind50[g_str]
            rs = cift_bootstrap_testi(W_at50[io, ti], sg50.loc[km, f'soft_k{ti}'].values, n_boot=20000, seed=RANDOM_STATE)
            ra = cift_bootstrap_testi((am_at50[io] == ti).astype(float), sg50.loc[km, f'argmax_k{ti}'].values, n_boot=20000, seed=RANDOM_STATE)
            et = 'güvenilmez (<5 komşu)' if len(kd) < 5 else ('eşleşti (yumuşak + argmax)' if (rs['ci_ok'] and ra['ci_ok']) else ('tanıma duyarlı' if (rs['ci_ok'] or ra['ci_ok']) else 'eşleşmedi'))
            zam50_rows.append({
                'rol': 'önceden kaydedilmemiş, ek analiz (k=50)', 'olay': o_ad, 'test_gunu': g_str, 'konu': f'Konu {ti}',
                'kararlilik': kar50_m.loc[ti, 'etiket'], 'ort_jaccard': kar50_m.loc[ti, 'ort_jaccard'],
                'atanmis_gun_tweet': len(io), 'n_komsu': len(kd), 'n_boot': 20000,
                'yumusak_olay_pct': rs['olay_pay_pct'], 'yumusak_ci95': f"[{rs['olay_ci95_alt']}, {rs['olay_ci95_ust']}]",
                'yumusak_komsu_pct': rs['komsu_ort_pct'], 'yumusak_komsu_ust': rs['komsu_ci95_ust'],
                'yumusak_oran': rs['oran'], 'yumusak_ci_ok': rs['ci_ok'], 'yumusak_p_raw': rs['p_raw'],
                'argmax_olay_pct': ra['olay_pay_pct'], 'argmax_ci95': f"[{ra['olay_ci95_alt']}, {ra['olay_ci95_ust']}]",
                'argmax_komsu_pct': ra['komsu_ort_pct'], 'argmax_komsu_ust': ra['komsu_ci95_ust'],
                'argmax_oran': ra['oran'], 'argmax_ci_ok': ra['ci_ok'], 'argmax_p_raw': ra['p_raw'],
                'sonuc_etiket': et, 'uyari': '%100 olumsuz blok' if cfg['sadece_17_25'] else '-',
            })
            for yv, yad in [(1, 'Olumlu (y=1)'), (0, 'Olumsuz (y=0)')]:
                ioy = io[df_at50.loc[io, 'y'].values == yv]
                if len(ioy) == 0:
                    continue
                soy, aoy = float(W_at50[ioy, ti].mean()), float((am_at50[ioy] == ti).mean())
                sky, aky = [], []
                for kg in kd:
                    ik = gun_ind50[kg]
                    iky = ik[df_at50.loc[ik, 'y'].values == yv]
                    if len(iky) > 0:
                        sky.append(float(W_at50[iky, ti].mean()))
                        aky.append(float((am_at50[iky] == ti).mean()))
                kso, kao = float(np.mean(sky)), float(np.mean(aky))
                duy50_rows.append({
                    'olay': o_ad, 'test_gunu': g_str, 'konu': f'Konu {ti}', 'duygu': yad, 'olay_tweet': len(ioy),
                    'yumusak_olay_pct': round(100*soy, 2), 'yumusak_komsu_pct': round(100*kso, 2), 'yumusak_oran': round(soy/kso, 2),
                    'argmax_olay_pct': round(100*aoy, 2), 'argmax_komsu_pct': round(100*kao, 2), 'argmax_oran': round(aoy/kao, 2),
                })
            sub_o = df_at50.iloc[io]
            sub_k = df_at50[df_at50['day_str'].isin(kd)]
            q_h = sub_k['saat'].value_counts().reindex(range(24), fill_value=0).values.astype(float)
            q_h /= q_h.sum()
            os0, oa0 = float(W_at50[io, ti].mean()), float((am_at50[io] == ti).mean())
            ks0, ka0 = float(sg50.loc[km, f'soft_k{ti}'].mean()), float(sg50.loc[km, f'argmax_k{ti}'].mean())
            ws, rws, rwa = 0.0, 0.0, 0.0
            for h in range(24):
                hm = (sub_o['saat'].values == h)
                if hm.sum() > 0 and q_h[h] > 0:
                    ws += q_h[h]
                    rws += q_h[h] * float(W_at50[io[hm], ti].mean())
                    rwa += q_h[h] * float((am_at50[io[hm]] == ti).mean())
            saat50_rows.append({
                'olay': o_ad, 'test_gunu': g_str, 'konu': f'Konu {ti}',
                'aktif_saat_sayisi': int(df_prep.loc[df_prep['day_str'] == g_str, 'saat'].nunique()),
                'kismi_gun_le12': int(df_prep.loc[df_prep['day_str'] == g_str, 'saat'].nunique() <= 12),
                'kapsanan_komsu_saat_pct': round(100 * ws, 2),
                'orijinal_yumusak_pct': round(100 * os0, 3), 'saat_ag_yumusak_pct': round(100 * rws / ws, 3),
                'orijinal_yumusak_oran': round(os0 / ks0, 2), 'saat_ag_yumusak_oran': round((rws / ws) / ks0, 2),
                'orijinal_argmax_pct': round(100 * oa0, 3), 'saat_ag_argmax_pct': round(100 * rwa / ws, 3),
                'orijinal_argmax_oran': round(oa0 / ka0, 2), 'saat_ag_argmax_oran': round((rwa / ws) / ka0, 2),
            })
    df_zam50, df_duy50, df_saat50 = pd.DataFrame(zam50_rows), pd.DataFrame(duy50_rows), pd.DataFrame(saat50_rows)
    df_zam50.to_csv(K50_ZAM_CSV, index=False)
    df_duy50.to_csv(K50_DUY_CSV, index=False)
    df_saat50.to_csv(K50_SAAT_CSV, index=False)

cols_z50 = ['olay', 'terimli_tweet_atanmis', 'sira', 'konu_no', 'ilk3_kelime', 'yumusak_pay_pct', 'argmax_pay_pct', 'taban_argmax_pct', 'zenginlesme_oran', 'kural_sonucu']
print('=== 5.14a. NMF k=50 İÇERİK TEMELLİ ZENGİNLEŞTİRME (İlk 3 Konu) ===')
print(df_z50[cols_z50].to_string(index=False))

print('\\n=== 5.14b. KURALI GEÇEN KONULAR: 3x%80 KARARLILIK ===')
print(df_kar50.to_string(index=False))

print('\\n=== 5.14c. KURALI GEÇEN KONULAR: OLAY TERİMİ KESİNLİĞİ (Argmax Tweetlerinde) ===')
print(df_kes50.to_string(index=False))

print('\\n=== 5.14d. 5.6 ZAMAN KRİTERİ (B = 20.000, Yumuşak + Argmax) ===')
print(df_zam50[['olay', 'test_gunu', 'konu', 'kararlilik', 'n_komsu', 'yumusak_olay_pct', 'yumusak_komsu_pct', 'yumusak_oran', 'yumusak_ci_ok', 'yumusak_p_raw', 'argmax_olay_pct', 'argmax_komsu_pct', 'argmax_oran', 'argmax_ci_ok', 'argmax_p_raw', 'sonuc_etiket', 'uyari']].to_string(index=False))

print('\\n=== 5.14e. DUYGU KARIŞIMI KONTROLÜ ===')
print(df_duy50.to_string(index=False))

print('\\n=== 5.14f. SAAT KAPSAMI VE SAAT-AĞIRLIKLI ORAN ===')
print(df_saat50.to_string(index=False))
"""
)

md("""
---
## 5.15 Takvim örüntüsü ek analizi: ÖN KAYIT *(Tarih: 2026-12-06)*

1. Motivasyon: konu düzeyinde olaya özgül eşleşme bulunamadı (k=20 ve k=50). Haftalık takvim örüntüleri, isimlendirilmiş ve kararlı iki konu için ek analizdir. Bunun yönerge şartı ("en az iki konunun takvimdeki bir olayla eşleştirilmesi") için sayılıp sayılmayacağı hocanın cevabına bağlıdır; cevap gelene kadar "takvim örüntüsü ek analizi" diye adlandırılır. Sonuç olumsuz olsa da raporlanır; önceden kaydedilmemiş yöntem eki değil, bu kayıtla önceden tanımlanmış analizdir.
2. Kapsam: YALNIZCA k=20 NMF modelinin iki konusu ve iki hipotez. Başka konu, başka k, başka gün gruplaması denenmeyecek ve bu kurallar değiştirilmeyecek.
3. H1: Konu 4 ("Takip ve teşekkür etkileşimi", üst kelimelerinde followfriday var) günlük yumuşak payı Cuma günlerinde diğer günlerden yüksektir.
4. H2: Konu 0 ("İş ve çalışma yorgunluğu", üst kelimelerinde work ve monday var) günlük yumuşak payı hafta içi günlerde (Pzt-Cum) hafta sonundan (Cmt-Paz) yüksektir.
5. Seri: günlük yumuşak konu payı (topic_id != -1 paydasıyla), saat-standardizasyonlu seri (gunluk_konu_serisi_saat_std.csv) birincil. Uygun gün: aktif_saat_sayisi >= 6 VE 17-25 Haziran bloğu dışında VE >= 1.000 tweet'li gün. Ham seri (standardizasyonsuz, yalnızca bu uygunluk koşullarıyla) duyarlılık olarak verilir.
6. Test: günlük pay farkının (grup ortalamaları farkı, puan) ve oranının (grup ortalamaları oranı) gün etiketleri üzerinde permütasyon testi (B = 20.000, çift yönlü), bootstrap %95 GA (gün bazında). İki hipotez için Holm düzeltmesi. Test edilebilirlik: uygun günler içinde H1 için en az 3 Cuma ve 10 diğer gün, H2 için en az 5 hafta sonu günü ve 10 hafta içi gün yoksa o hipotez "güvenilmez" etiketlenir.
7. "Eşleşti" tanımı: Holm p < 0,05 VE fark yönü hipotezle aynı. Oran ve GA her durumda raporlanır; pratik anlamlılık yorumu bizdedir.
8. Negatif kontrol (keşif, önceden kaydedilmiş): diğer 18 konu için aynı iki test (Cuma vs diğer; hafta içi vs hafta sonu), Holm düzeltmesi 36 test üzerinden ayrı; kaçının geçtiği ve H1/H2'nin bu dağılımda nerede durduğu raporlanır.
9. Destek: konu 4 için "followfriday" token payının Cuma/diğer gün tablosu (önceki pozitif kontrol) tekrar verilir.
10. Raporlama: ne olursa olsun yazılır; k=20 ve k=50 sonuçları değişmez.
""")

md("""
---
## 5.15 Takvim örüntüsü ek analizi (ön kayıtlı; ek bulgu: haftalık örüntü, takvim olayı sayılmaz)
Yukarıdaki `5.15 ÖN KAYIT` kuralları değiştirilmeden uygulanmıştır: birincil seri `gunluk_konu_serisi_saat_std.csv` (`topic_id != -1` paydasıyla saat-standardizasyonlu günlük yumuşak pay), duyarlılık serisi ise aynı uygunluk koşullarıyla `gunluk_konu_serisi_ham.csv` serisidir (`k=20` ve `k=50` sonuçları değişmez; çıktılarda tweet metni yoktur).
""")

code(
    "5.15 ön kayıt kurallarını (uygun gün ve test edilebilirlik kontrolü; H1 ve H2 için B=20.000 çift yönlü permütasyon testi, bootstrap %95 GA ve Holm düzeltmesi; ham seri duyarlılığı; 18 konu x 2 = 36 testlik negatif kontrol tablosu; followfriday pozitif kontrol tablosu; haftanın günlerine göre görsel) çalıştırır, sonuclar/ altına CSV ve PNG kaydeder (tweet metni gösterilmez).",
    """
ANOM_DIR_515 = os.path.join(OUT_DIR, 'anomali_girdi')
STD_CSV_515 = os.path.join(ANOM_DIR_515, 'gunluk_konu_serisi_saat_std.csv')
HAM_CSV_515 = os.path.join(ANOM_DIR_515, 'gunluk_konu_serisi_ham.csv')
DIM_CSV_515 = os.path.join(ANOM_DIR_515, 'dim_date.csv')

OUT_UYGUN_515 = os.path.join(OUT_DIR, 'adim5_takvim_uygun_gun_ozet.csv')
OUT_HIP_515 = os.path.join(OUT_DIR, 'adim5_takvim_hipotez_testleri.csv')
OUT_NEG_515 = os.path.join(OUT_DIR, 'adim5_takvim_negatif_kontrol.csv')
OUT_FF_515 = os.path.join(OUT_DIR, 'adim5_takvim_followfriday_destek.csv')
OUT_PNG_515 = os.path.join(OUT_DIR, 'adim5_takvim_haftanin_gunu_gorsel.png')

# 1) Veri yükleme (birincil ve duyarlılık günlük serileri; yoksa bellekten hesaplama yedeği)
dow_names_tr_515 = {0: 'Pazartesi', 1: 'Salı', 2: 'Çarşamba', 3: 'Perşembe', 4: 'Cuma', 5: 'Cumartesi', 6: 'Pazar'}
dow_order_515 = ['Pazartesi', 'Salı', 'Çarşamba', 'Perşembe', 'Cuma', 'Cumartesi', 'Pazar']
dow_short_515 = {'Pazartesi': 'Pzt', 'Salı': 'Sal', 'Çarşamba': 'Çar', 'Perşembe': 'Per', 'Cuma': 'Cum', 'Cumartesi': 'Cmt', 'Pazar': 'Paz'}

if os.path.exists(STD_CSV_515) and os.path.exists(HAM_CSV_515) and os.path.exists(DIM_CSV_515):
    df_std_515 = pd.read_csv(STD_CSV_515)
    df_ham_515 = pd.read_csv(HAM_CSV_515)
    df_dim_515 = pd.read_csv(DIM_CSV_515)
else:
    # Defter baştan ve temiz sonuclar/ klasörüyle çalıştırılırsa Adım 4 öncesi serileri birebir üret
    tam24_515 = [g for g in gun_sirali if gun_aktif_saat[g] == 24]
    ref_24_list = []
    for tg in tam24_515:
        vc_h = df_atanmis.loc[df_atanmis['day_str'] == tg, 'saat'].value_counts().reindex(range(24), fill_value=0).values.astype(float)
        ref_24_list.append(vc_h / vc_h.sum())
    q_ref_515 = np.mean(ref_24_list, axis=0)
    q_ref_515 = q_ref_515 / q_ref_515.sum()

    ham_rows_515, std_rows_515, dim_rows_515 = [], [], []
    for g_str in gun_sirali:
        g_dt = pd.Timestamp(g_str)
        tot_n = int((df_prep['day_str'].values == g_str).sum())
        at_idx = gun_indeksleri[g_str]
        n_hr = int(gun_aktif_saat[g_str])
        dow_i = int(g_dt.dayofweek)
        dim_rows_515.append({
            'tarih': g_str,
            'haftanin_gunu': dow_names_tr_515[dow_i],
            'hafta_sonu': int(dow_i >= 5),
            'aktif_saat_sayisi': n_hr,
            'blok_17_25_bayragi': int(g_dt >= pd.Timestamp('2009-06-17')),
        })
        sat_h = {'tarih': g_str, 'toplam_tweet': tot_n, 'atanmis_tweet': len(at_idx)}
        sat_s = {'tarih': g_str, 'toplam_tweet': tot_n, 'atanmis_tweet': len(at_idx), 'aktif_saat_sayisi': n_hr, 'saat_std_uygulandi': int(n_hr >= 6)}
        for ki in range(20):
            sat_h[f'soft_k{ki}'] = round(float(W_at_norm[at_idx, ki].mean()), 6)
        if n_hr < 6:
            for ki in range(20):
                sat_s[f'soft_k{ki}'] = np.nan
        else:
            hrs_d = df_atanmis.loc[at_idx, 'saat'].values
            w_sum, soft_acc = 0.0, np.zeros(20, dtype=np.float64)
            for h in range(24):
                hm = (hrs_d == h)
                if hm.sum() > 0:
                    w_sum += q_ref_515[h]
                    soft_acc += q_ref_515[h] * W_at_norm[at_idx[hm], :].mean(axis=0)
            soft_std_v = soft_acc / w_sum
            for ki in range(20):
                sat_s[f'soft_k{ki}'] = round(float(soft_std_v[ki]), 6)
        ham_rows_515.append(sat_h)
        std_rows_515.append(sat_s)
    df_ham_515 = pd.DataFrame(ham_rows_515)
    df_std_515 = pd.DataFrame(std_rows_515)
    df_dim_515 = pd.DataFrame(dim_rows_515)

m_std_515 = df_std_515.merge(df_dim_515[['tarih', 'haftanin_gunu', 'hafta_sonu', 'blok_17_25_bayragi']], on='tarih')
m_ham_515 = df_ham_515.merge(df_dim_515[['tarih', 'haftanin_gunu', 'hafta_sonu', 'aktif_saat_sayisi', 'blok_17_25_bayragi']], on='tarih')

# Kural 5 uygun gün koşulu: aktif_saat_sayisi >= 6 VE 17-25 Haz dışı VE >= 1.000 tweet
uygun_mask_515 = (
    (m_std_515['aktif_saat_sayisi'] >= 6) &
    (m_std_515['blok_17_25_bayragi'] == 0) &
    (m_std_515['toplam_tweet'] >= 1000)
)
m_std_515['uygun_gun'] = uygun_mask_515.astype(int)
m_ham_515['uygun_gun'] = uygun_mask_515.astype(int)

es_515 = m_std_515[uygun_mask_515].reset_index(drop=True)
eh_515 = m_ham_515[uygun_mask_515].reset_index(drop=True)

n_toplam_gun = len(m_std_515)
n_uygun_gun = int(uygun_mask_515.sum())
n_blok_gun = int((m_std_515['blok_17_25_bayragi'] == 1).sum())
n_kismi_dis_gun = int(((m_std_515['blok_17_25_bayragi'] == 0) & (m_std_515['aktif_saat_sayisi'] < 6)).sum())
n_kucuk_dis_gun = int(((m_std_515['blok_17_25_bayragi'] == 0) & (m_std_515['aktif_saat_sayisi'] >= 6) & (m_std_515['toplam_tweet'] < 1000)).sum())

n_cuma_uygun = int((es_515['haftanin_gunu'] == 'Cuma').sum())
n_diger_uygun = int((es_515['haftanin_gunu'] != 'Cuma').sum())
n_hafta_ici_uygun = int((es_515['hafta_sonu'] == 0).sum())
n_hafta_sonu_uygun = int((es_515['hafta_sonu'] == 1).sum())

h1_test_edilebilir = (n_cuma_uygun >= 3) and (n_diger_uygun >= 10)
h2_test_edilebilir = (n_hafta_sonu_uygun >= 5) and (n_hafta_ici_uygun >= 10)

# Uygun gün ve test edilebilirlik özeti tablosu
uygun_ozet_rows = [
    {'kategori': 'Genel uygunluk', 'alt_grup': 'Toplam aktif gün', 'gun_sayisi': n_toplam_gun, 'kural_esigi': '-', 'durum': 'bilgi'},
    {'kategori': 'Genel uygunluk', 'alt_grup': 'Dışlanan: 17-25 Haziran bloğu', 'gun_sayisi': n_blok_gun, 'kural_esigi': 'blok == 0', 'durum': 'dışlandı'},
    {'kategori': 'Genel uygunluk', 'alt_grup': 'Dışlanan: blok dışı & <6 saat', 'gun_sayisi': n_kismi_dis_gun, 'kural_esigi': 'aktif_saat >= 6', 'durum': 'dışlandı'},
    {'kategori': 'Genel uygunluk', 'alt_grup': 'Dışlanan: blok dışı, >=6 saat & <1.000 tweet', 'gun_sayisi': n_kucuk_dis_gun, 'kural_esigi': 'toplam_tweet >= 1000', 'durum': 'dışlandı'},
    {'kategori': 'Genel uygunluk', 'alt_grup': 'Uygun gün toplamı', 'gun_sayisi': n_uygun_gun, 'kural_esigi': 'tüm 3 koşul', 'durum': 'uygun'},
    {'kategori': 'H1 test edilebilirlik', 'alt_grup': 'Cuma (uygun)', 'gun_sayisi': n_cuma_uygun, 'kural_esigi': '>= 3', 'durum': 'test edilebilir' if h1_test_edilebilir else 'güvenilmez'},
    {'kategori': 'H1 test edilebilirlik', 'alt_grup': 'Diğer günler (uygun)', 'gun_sayisi': n_diger_uygun, 'kural_esigi': '>= 10', 'durum': 'test edilebilir' if h1_test_edilebilir else 'güvenilmez'},
    {'kategori': 'H2 test edilebilirlik', 'alt_grup': 'Hafta içi Pzt-Cum (uygun)', 'gun_sayisi': n_hafta_ici_uygun, 'kural_esigi': '>= 10', 'durum': 'test edilebilir' if h2_test_edilebilir else 'güvenilmez'},
    {'kategori': 'H2 test edilebilirlik', 'alt_grup': 'Hafta sonu Cmt-Paz (uygun)', 'gun_sayisi': n_hafta_sonu_uygun, 'kural_esigi': '>= 5', 'durum': 'test edilebilir' if h2_test_edilebilir else 'güvenilmez'},
]
for d_ad in dow_order_515:
    sub_d = m_std_515[m_std_515['haftanin_gunu'] == d_ad]
    uygun_ozet_rows.append({
        'kategori': 'Haftanın günü dağılımı',
        'alt_grup': f'{d_ad} (uygun / toplam)',
        'gun_sayisi': int((sub_d['uygun_gun'] == 1).sum()),
        'kural_esigi': f"toplam={len(sub_d)}",
        'durum': f"uygun_degil={int((sub_d['uygun_gun'] == 0).sum())}"
    })
df_uygun_ozet = pd.DataFrame(uygun_ozet_rows)
df_uygun_ozet.to_csv(OUT_UYGUN_515, index=False)

# Konu meta bilgileri (isimlendirme_uzlasma.csv ve adim5_konu_kararlilik_k20.csv)
uz_515 = pd.read_csv(os.path.join(OUT_DIR, 'isimlendirme_uzlasma.csv'))
kar_515 = pd.read_csv(os.path.join(OUT_DIR, 'adim5_konu_kararlilik_k20.csv'))
uz_map_515 = uz_515.set_index('konu_no')
kar_map_515 = kar_515.set_index('konu_no')

# 2) İki yönlü permütasyon testi (B = 20.000) + gün bazında bootstrap %95 GA + Holm
def takvim_perm_bootstrap_515(vals, grp_mask, n_perm=20000, seed=RANDOM_STATE):
    vals = np.asarray(vals, dtype=np.float64)
    grp_mask = np.asarray(grp_mask, dtype=bool)
    n = len(vals)
    n1 = int(grp_mask.sum())
    n2 = n - n1
    g1 = vals[grp_mask]
    g2 = vals[~grp_mask]
    m1 = float(g1.mean())
    m2 = float(g2.mean())
    diff_obs = m1 - m2
    ratio_obs = (m1 / m2) if m2 > 0 else np.inf
    log_r_obs = float(np.log(ratio_obs)) if (m1 > 0 and m2 > 0) else np.inf

    # Gün etiketleri üzerinde B = 20.000 permütasyon
    rng_p = np.random.RandomState(seed)
    idx_p = np.argsort(rng_p.random((n_perm, n)), axis=1)[:, :n1]
    S = float(vals.sum())
    s1 = vals[idx_p].sum(axis=1)
    m1_p = s1 / n1
    m2_p = (S - s1) / n2
    diff_p = m1_p - m2_p
    log_r_p = np.log(m1_p / m2_p)

    p_raw_fark = max(float(np.mean(np.abs(diff_p) >= abs(diff_obs) - 1e-15)), 1.0 / (n_perm + 1))
    p_raw_oran = max(float(np.mean(np.abs(log_r_p) >= abs(log_r_obs) - 1e-15)), 1.0 / (n_perm + 1))

    # Gün bazında bootstrap %95 GA (grup ortalamaları, fark puan ve oran)
    rng_b = np.random.RandomState(seed)
    b1 = g1[rng_b.randint(0, n1, size=(n_perm, n1))].mean(axis=1)
    b2 = g2[rng_b.randint(0, n2, size=(n_perm, n2))].mean(axis=1)
    m1_ci = np.percentile(100.0 * b1, [2.5, 97.5])
    m2_ci = np.percentile(100.0 * b2, [2.5, 97.5])
    diff_ci = np.percentile(100.0 * (b1 - b2), [2.5, 97.5])
    ratio_ci = np.percentile(b1 / b2, [2.5, 97.5])

    return {
        'n1': n1, 'n2': n2,
        'm1_pct': round(100.0 * m1, 4),
        'm1_ci95_alt': round(float(m1_ci[0]), 4),
        'm1_ci95_ust': round(float(m1_ci[1]), 4),
        'm2_pct': round(100.0 * m2, 4),
        'm2_ci95_alt': round(float(m2_ci[0]), 4),
        'm2_ci95_ust': round(float(m2_ci[1]), 4),
        'fark_puan': round(100.0 * diff_obs, 4),
        'fark_ci95_alt': round(float(diff_ci[0]), 4),
        'fark_ci95_ust': round(float(diff_ci[1]), 4),
        'fark_ci95': f"[{round(float(diff_ci[0]), 4):+.4f}, {round(float(diff_ci[1]), 4):+.4f}]",
        'oran': round(float(ratio_obs), 4),
        'oran_ci95_alt': round(float(ratio_ci[0]), 4),
        'oran_ci95_ust': round(float(ratio_ci[1]), 4),
        'oran_ci95': f"[{round(float(ratio_ci[0]), 4):.4f}, {round(float(ratio_ci[1]), 4):.4f}]",
        'fark_p_raw': round(p_raw_fark, 5),
        'oran_p_raw': round(p_raw_oran, 5),
    }

def holm_duzeltme_515(p_arr):
    p_arr = np.asarray(p_arr, dtype=np.float64)
    m = len(p_arr)
    ord_i = np.argsort(p_arr)
    adj = np.empty(m, dtype=np.float64)
    rmax = 0.0
    for rnk, idx_i in enumerate(ord_i):
        v = (m - rnk) * p_arr[idx_i]
        rmax = max(rmax, v)
        adj[idx_i] = min(1.0, rmax)
    return adj

def hipotez_tablosu_hesapla_515(df_ser, seri_adi):
    mask_fri = (df_ser['haftanin_gunu'].values == 'Cuma')
    mask_wkd = (df_ser['hafta_sonu'].values == 0)
    specler = [
        ('H1', 4, 'Cuma vs diğer günler', mask_fri, h1_test_edilebilir),
        ('H2', 0, 'Hafta içi (Pzt-Cum) vs hafta sonu (Cmt-Paz)', mask_wkd, h2_test_edilebilir),
    ]
    rows = []
    for h_ad, k_no, t_tanim, g_mask, t_ok in specler:
        res = takvim_perm_bootstrap_515(df_ser[f'soft_k{k_no}'].values, g_mask, n_perm=20000, seed=RANDOM_STATE)
        u_isim = str(uz_map_515.loc[k_no, 'uzlasilan_isim']) if pd.notna(uz_map_515.loc[k_no, 'uzlasilan_isim']) else ''
        rows.append({
            'hipotez': h_ad,
            'seri': seri_adi,
            'konu_no': k_no,
            'uzlasilan_isim': u_isim,
            'test_tanimi': t_tanim,
            'test_edilebilir': bool(t_ok),
            'n_hedef': res['n1'],
            'n_karsi': res['n2'],
            'hedef_ort_pct': res['m1_pct'],
            'hedef_ci95': f"[{res['m1_ci95_alt']:.4f}, {res['m1_ci95_ust']:.4f}]",
            'karsi_ort_pct': res['m2_pct'],
            'karsi_ci95': f"[{res['m2_ci95_alt']:.4f}, {res['m2_ci95_ust']:.4f}]",
            'fark_puan': res['fark_puan'],
            'fark_ci95': res['fark_ci95'],
            'oran': res['oran'],
            'oran_ci95': res['oran_ci95'],
            'fark_p_raw': res['fark_p_raw'],
            'oran_p_raw': res['oran_p_raw'],
        })
    df_h = pd.DataFrame(rows)
    df_h['fark_p_holm'] = np.round(holm_duzeltme_515(df_h['fark_p_raw'].values), 5)
    df_h['oran_p_holm'] = np.round(holm_duzeltme_515(df_h['oran_p_raw'].values), 5)

    def etiketle_h(r):
        if not r['test_edilebilir']:
            return 'güvenilmez'
        if (r['fark_p_holm'] < 0.05) and (r['oran_p_holm'] < 0.05) and (r['fark_puan'] > 0):
            return 'eşleşti'
        if (r['fark_p_holm'] < 0.05) ^ (r['oran_p_holm'] < 0.05):
            return 'tanıma duyarlı (fark/oran)'
        return 'eşleşmedi'

    df_h['etiket'] = df_h.apply(etiketle_h, axis=1)
    return df_h

df_hip_std = hipotez_tablosu_hesapla_515(es_515, 'birincil (saat_std)')
df_hip_ham = hipotez_tablosu_hesapla_515(eh_515, 'duyarlılık (ham)')
df_hip_all = pd.concat([df_hip_std, df_hip_ham], ignore_index=True)
df_hip_all.to_csv(OUT_HIP_515, index=False)

# 3) Negatif kontrol: diğer 18 konu x 2 test = 36 test (Holm 36 üzerinden ayrı)
mask_fri_es = (es_515['haftanin_gunu'].values == 'Cuma')
mask_wkd_es = (es_515['hafta_sonu'].values == 0)
neg_rows = []
for k_no in range(20):
    if k_no in (0, 4):
        continue
    u_kat = str(uz_map_515.loc[k_no, 'uzlasilan_kategori'])
    u_isim = str(uz_map_515.loc[k_no, 'uzlasilan_isim']) if pd.notna(uz_map_515.loc[k_no, 'uzlasilan_isim']) and str(uz_map_515.loc[k_no, 'uzlasilan_isim']).strip() else '(Bulgu değildir)'
    kar_et = str(kar_map_515.loc[k_no, 'etiket'])
    vals_k = es_515[f'soft_k{k_no}'].values
    for t_ad, g_m in [('Cuma vs diğer', mask_fri_es), ('Hafta içi vs hafta sonu', mask_wkd_es)]:
        res = takvim_perm_bootstrap_515(vals_k, g_m, n_perm=20000, seed=RANDOM_STATE)
        neg_rows.append({
            'konu_no': k_no,
            'uzlasilan_kategori': u_kat,
            'uzlasilan_isim': u_isim,
            'kararlilik': kar_et,
            'test_tanimi': t_ad,
            'n_hedef': res['n1'],
            'n_karsi': res['n2'],
            'hedef_ort_pct': res['m1_pct'],
            'karsi_ort_pct': res['m2_pct'],
            'fark_puan': res['fark_puan'],
            'fark_ci95': res['fark_ci95'],
            'oran': res['oran'],
            'oran_ci95': res['oran_ci95'],
            'fark_p_raw': res['fark_p_raw'],
            'oran_p_raw': res['oran_p_raw'],
        })

df_neg_515 = pd.DataFrame(neg_rows)
df_neg_515['fark_p_holm_36'] = np.round(holm_duzeltme_515(df_neg_515['fark_p_raw'].values), 5)
df_neg_515['oran_p_holm_36'] = np.round(holm_duzeltme_515(df_neg_515['oran_p_raw'].values), 5)
df_neg_515['holm_gecti_fark'] = df_neg_515['fark_p_holm_36'] < 0.05
df_neg_515['holm_gecti_oran'] = df_neg_515['oran_p_holm_36'] < 0.05
df_neg_515['yon_pozitif'] = df_neg_515['fark_puan'] > 0
df_neg_515 = df_neg_515.sort_values(['fark_p_raw', 'konu_no']).reset_index(drop=True)
df_neg_515.to_csv(OUT_NEG_515, index=False)

# 4) Destek: followfriday token payı (tüm 48 gün ve 25 uygun gün)
if 'df_prep' in globals() and 'has_followfriday' in df_prep.columns:
    df_ff_src = df_prep[['day_str', 'has_followfriday']].rename(columns={'day_str': 'tarih'})
else:
    df_ff_src = pd.read_csv(os.path.join(PROC_DIR, 'prep_all_200k.csv'), usecols=['dt', 'text_clean_base'], keep_default_na=False)
    df_ff_src['tarih'] = pd.to_datetime(df_ff_src['dt']).dt.strftime('%Y-%m-%d')
    df_ff_src['has_followfriday'] = df_ff_src['text_clean_base'].astype(str).str.lower().map(lambda s: int('followfriday' in set(re.findall(r'[a-z]+', s))))
    df_ff_src = df_ff_src[['tarih', 'has_followfriday']]

ff_day_515 = df_ff_src.groupby('tarih').agg(toplam_tweet=('has_followfriday', 'size'), ff_tweet=('has_followfriday', 'sum')).reset_index()
ff_day_515 = ff_day_515.merge(m_std_515[['tarih', 'haftanin_gunu', 'uygun_gun']], on='tarih')
ff_day_515['ff_pay_pct'] = 100.0 * ff_day_515['ff_tweet'] / ff_day_515['toplam_tweet']

ff_rows_515 = []
for kaps, df_k in [('Tüm aktif günler (48 gün; 5.8 pozitif kontrol)', ff_day_515), ('Uygun günler (25 gün; Kural 5)', ff_day_515[ff_day_515['uygun_gun'] == 1])]:
    c_mask = (df_k['haftanin_gunu'] == 'Cuma')
    p_cuma = 100.0 * df_k.loc[c_mask, 'ff_tweet'].sum() / df_k.loc[c_mask, 'toplam_tweet'].sum()
    p_dig = 100.0 * df_k.loc[~c_mask, 'ff_tweet'].sum() / df_k.loc[~c_mask, 'toplam_tweet'].sum()
    g_cuma = float(df_k.loc[c_mask, 'ff_pay_pct'].mean())
    g_dig = float(df_k.loc[~c_mask, 'ff_pay_pct'].mean())
    for grp_ad, sub_g, oran_t, oran_g in [
        ('Cuma', df_k[c_mask], p_cuma / p_dig, g_cuma / g_dig),
        ('Diğer günler', df_k[~c_mask], 1.0, 1.0),
    ]:
        tot_tw = int(sub_g['toplam_tweet'].sum())
        ff_tw = int(sub_g['ff_tweet'].sum())
        ff_rows_515.append({
            'kapsam': kaps,
            'grup': grp_ad,
            'gun_sayisi': len(sub_g),
            'toplam_tweet': tot_tw,
            'ff_tweet': ff_tw,
            'toplu_pay_pct': round(100.0 * ff_tw / tot_tw, 4),
            'gunluk_ort_pct': round(float(sub_g['ff_pay_pct'].mean()), 4),
            'cuma_diger_oran_toplu': round(oran_t, 2),
            'cuma_diger_oran_gunort': round(oran_g, 2),
        })
    for d_ad in dow_order_515:
        sub_d = df_k[df_k['haftanin_gunu'] == d_ad]
        tot_tw = int(sub_d['toplam_tweet'].sum())
        ff_tw = int(sub_d['ff_tweet'].sum())
        ff_rows_515.append({
            'kapsam': kaps + ' · Haftanın günü',
            'grup': d_ad,
            'gun_sayisi': len(sub_d),
            'toplam_tweet': tot_tw,
            'ff_tweet': ff_tw,
            'toplu_pay_pct': round(100.0 * ff_tw / tot_tw, 4),
            'gunluk_ort_pct': round(float(sub_d['ff_pay_pct'].mean()), 4),
            'cuma_diger_oran_toplu': np.nan,
            'cuma_diger_oran_gunort': np.nan,
        })
df_ff_515 = pd.DataFrame(ff_rows_515)
df_ff_515.to_csv(OUT_FF_515, index=False)

# 5) Yazdırma: tüm tablolar (yorum yok)
print('=== 5.15a. UYGUN GÜN SAYILARI VE TEST EDİLEBİLİRLİK (KURAL 5 & 6) ===')
print(df_uygun_ozet.to_string(index=False))

print('\\n=== 5.15b. H1 & H2 TEST SONUÇLARI (BİRİNCİL: saat_std | DUYARLILIK: ham | B = 20.000) ===')
cols_hip_show = ['hipotez', 'seri', 'konu_no', 'n_hedef', 'n_karsi', 'test_edilebilir',
                 'hedef_ort_pct', 'karsi_ort_pct', 'fark_puan', 'fark_ci95', 'oran', 'oran_ci95',
                 'fark_p_raw', 'fark_p_holm', 'oran_p_raw', 'oran_p_holm', 'etiket']
print(df_hip_all[cols_hip_show].to_string(index=False))

print('\\n=== 5.15c. NEGATİF KONTROL ÖZETİ VE H1/H2 KONUMU (18 KONU x 2 TEST = 36 TEST, HOLM 36 ÜZERİNDEN) ===')
n_pass_fark = int(df_neg_515['holm_gecti_fark'].sum())
n_pass_oran = int(df_neg_515['holm_gecti_oran'].sum())
n_pass_pos = int((df_neg_515['holm_gecti_fark'] & df_neg_515['yon_pozitif']).sum())
print(f'Holm (36 test) p < 0.05 geçen: fark={n_pass_fark}/36 | oran={n_pass_oran}/36 | pozitif yön (fark > 0)={n_pass_pos}/36')
for h_row in df_hip_std.itertuples():
    n_kucuk_f = int((df_neg_515['fark_puan'] >= h_row.fark_puan).sum())
    n_buyuk_o = int((df_neg_515['oran'] >= h_row.oran).sum())
    n_kucuk_pf = int((df_neg_515['fark_p_raw'] <= h_row.fark_p_raw).sum())
    n_kucuk_po = int((df_neg_515['oran_p_raw'] <= h_row.oran_p_raw).sum())
    print(f"{h_row.hipotez} (Konu {h_row.konu_no}, {h_row.test_tanimi}): "
          f"fark={h_row.fark_puan:+.4f} puan (>= {36 - n_kucuk_f}/36 negatif kontrol), "
          f"oran={h_row.oran:.4f}x (>= {36 - n_buyuk_o}/36 negatif kontrol), "
          f"fark_p_raw={h_row.fark_p_raw:.5f} (<= {36 - n_kucuk_pf}/36 negatif kontrol; sırada {n_kucuk_pf + 1}/37), "
          f"oran_p_raw={h_row.oran_p_raw:.5f} (sırada {n_kucuk_po + 1}/37)")

cols_neg_show = ['konu_no', 'uzlasilan_isim', 'kararlilik', 'test_tanimi', 'hedef_ort_pct', 'karsi_ort_pct',
                 'fark_puan', 'fark_ci95', 'oran', 'oran_ci95', 'fark_p_raw', 'fark_p_holm_36', 'oran_p_raw', 'oran_p_holm_36', 'holm_gecti_fark']
print(df_neg_515[cols_neg_show].to_string(index=False))

print('\\n=== 5.15d. DESTEK: "followfriday" TOKEN PAYI (CUMA VS DİĞER GÜNLER, PDT) ===')
print(df_ff_515[~df_ff_515['kapsam'].str.contains('Haftanın günü')].to_string(index=False))
print('\\nHaftanın gününe göre "followfriday" payı (48 gün ve 25 uygun gün):')
print(df_ff_515[df_ff_515['kapsam'].str.contains('Haftanın günü')].drop(columns=['cuma_diger_oran_toplu', 'cuma_diger_oran_gunort']).to_string(index=False))

# 6) Görsel: iki konu için haftanın günlerine göre ortalama günlük pay (hata çubuklarıyla, uygun ve uygun olmayan ayrı)
def weekday_boot_ci_515(vals, n_boot=20000, seed=RANDOM_STATE):
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    m = float(arr.mean())
    if len(arr) == 1:
        return m, m, m
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(arr), size=(n_boot, len(arr)))
    b_m = arr[idx].mean(axis=1)
    lo, hi = np.percentile(b_m, [2.5, 97.5])
    return m, float(lo), float(hi)

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), sharey=False)
paneller = [
    (axes[0], 4, 'Konu 4 · Takip ve teşekkür etkileşimi\\n(H1: Cuma vs diğer günler)', lambda d: d == 'Cuma', 'Cuma (H1 hedef)', 'Diğer günler'),
    (axes[1], 0, 'Konu 0 · İş ve çalışma yorgunluğu\\n(H2: Hafta içi Pzt-Cum vs hafta sonu)', lambda d: d in {'Pazartesi', 'Salı', 'Çarşamba', 'Perşembe', 'Cuma'}, 'Hafta içi (H2 hedef)', 'Hafta sonu'),
]

x_pos = np.arange(len(dow_order_515))
rng_jit = np.random.RandomState(RANDOM_STATE)

for ax, k_no, baslik, hedef_fn, lbl_hedef, lbl_karsi in paneller:
    col_k = f'soft_k{k_no}'
    means, err_lo, err_hi, bar_cols, x_lbls = [], [], [], [], []
    for d_ad in dow_order_515:
        v_elig = 100.0 * es_515.loc[es_515['haftanin_gunu'] == d_ad, col_k].values
        m_v, lo_v, hi_v = weekday_boot_ci_515(v_elig, n_boot=20000, seed=RANDOM_STATE + k_no)
        means.append(m_v)
        err_lo.append(max(0.0, m_v - lo_v))
        err_hi.append(max(0.0, hi_v - m_v))
        bar_cols.append('#2ca02c' if (k_no == 4 and hedef_fn(d_ad)) else ('#1f77b4' if (k_no == 0 and hedef_fn(d_ad)) else '#9ecae1'))
        x_lbls.append(f"{dow_short_515[d_ad]}\\n(n={len(v_elig)})")

    ax.bar(x_pos, means, width=0.58, color=bar_cols, alpha=0.55, edgecolor='#333333', linewidth=0.8, zorder=2)
    ax.errorbar(x_pos, means, yerr=[err_lo, err_hi], fmt='none', ecolor='#222222', elinewidth=1.4, capsize=4, zorder=3, label='Uygun gün ort. (%95 bootstrap GA)')

    # Uygun gün tekil noktalar
    hedef_plotted, karsi_plotted = False, False
    blok_plotted, kismi_plotted = False, False
    for xi, d_ad in enumerate(dow_order_515):
        v_el = 100.0 * es_515.loc[es_515['haftanin_gunu'] == d_ad, col_k].values
        if len(v_el) > 0:
            jit = rng_jit.uniform(-0.14, 0.14, size=len(v_el))
            is_h = hedef_fn(d_ad)
            c_pt = '#1b7837' if (k_no == 4 and is_h) else ('#08519c' if (k_no == 0 and is_h) else '#4a6b82')
            lbl = (f'Uygun gün: {lbl_hedef}' if (is_h and not hedef_plotted) else (f'Uygun gün: {lbl_karsi}' if (not is_h and not karsi_plotted) else None))
            if is_h:
                hedef_plotted = True
            else:
                karsi_plotted = True
            ax.scatter(xi + jit, v_el, color=c_pt, edgecolor='white', linewidth=0.7, s=42, zorder=4, label=lbl)

        # Uygun olmayan 17-25 Haz bloğu (>=6 saat, saat_std)
        sub_blok = m_std_515[(m_std_515['haftanin_gunu'] == d_ad) & (m_std_515['uygun_gun'] == 0) & (m_std_515['blok_17_25_bayragi'] == 1) & (m_std_515[col_k].notna())]
        if len(sub_blok) > 0:
            v_blk = 100.0 * sub_blok[col_k].values
            jit_b = rng_jit.uniform(-0.16, 0.16, size=len(v_blk))
            ax.scatter(xi + jit_b, v_blk, marker='X', color='#d62728', s=52, zorder=5, label='Uygun değil: 17-25 Haz bloğu (saat-std)' if not blok_plotted else None)
            blok_plotted = True

        # Uygun olmayan <6 saat kısmi günler (saat_std=NaN, ham seri referansı)
        sub_lt6 = m_ham_515[(m_ham_515['haftanin_gunu'] == d_ad) & (m_ham_515['uygun_gun'] == 0) & (m_ham_515['aktif_saat_sayisi'] < 6)]
        if len(sub_lt6) > 0:
            v_lt6 = 100.0 * sub_lt6[col_k].values
            jit_l = rng_jit.uniform(-0.16, 0.16, size=len(v_lt6))
            ax.scatter(xi + jit_l, v_lt6, marker='^', facecolors='none', edgecolors='#666666', linewidth=1.1, s=44, zorder=4, label='Uygun değil: <6 saat (ham seri, std=NaN)' if not kismi_plotted else None)
            kismi_plotted = True

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_lbls, fontsize=9)
    ax.set_ylabel('Günlük yumuşak konu payı (%, topic_id != -1)')
    ax.set_title(baslik, fontsize=10.5)
    all_y = list(means) + list(100.0 * m_ham_515[col_k].dropna().values) + list(100.0 * m_std_515[col_k].dropna().values)
    ax.set_ylim(0, max(all_y) * 1.18)
    ax.legend(loc='lower left', fontsize=7.6, framealpha=0.9)

fig.suptitle('5.15 Takvim Örüntüsü Ek Analizi · Haftanın Gününe Göre Ortalama Pay (%95 Bootstrap GA) ve Uygun/Uygun Olmayan Günler', fontsize=11.5, y=1.01)
plt.tight_layout()
plt.savefig(OUT_PNG_515, dpi=150, bbox_inches='tight')
plt.show()
"""
)

md("""
---
## 5.16 Durak listesi ve konu sayısı taraması: ÖN KAYIT *(Tarih: 2026-12-07)*

1. Motivasyon: hocanın yönlendirmesi (iki FARKLI konunun birer takvim olayıyla eşleşmesi gerekir; durak listesine "day, today, happy" gibi genel kelimeleri ekleyip yeniden çalıştırma ve konu sayısını birkaç değerle tarama önerildi). Önceki sonuçlarda tam eşleşen tek konu (konu 3) genel "gün" tweet'lerinden oluşuyordu.
2. Izgara (sabit, 10 yapılandırma): durak listesi L1 = mevcut genişletilmiş liste (412) + {day, today, happy}; L2 = L1 + {tomorrow, tonight, night, time, morning, week, weekend, yesterday}. Konu sayısı k ∈ {15, 20, 30, 40, 50}. 2 liste x 5 k = 10 yapılandırma. Başka liste, başka k, başka kelime ekleme veya çıkarma YAPILMAYACAK; bu kural değiştirilmeyecek.
3. Model: her yapılandırmada topic_50k eğitim bölümü, vectorizer ayarları aynı (min_df=10, max_df=0.50; durak listesi değişir, sözlük boyutu yapılandırma başına yazılır), NMF(init='nndsvda', max_iter=300, random_state=42); 213.496 temiz tweet'e yalnızca transform.
4. İçerik temelli beklenen konu: olay terimli tweet'lerde argmax payı >= %20 VE zenginleşme >= 3x (önceki kural). Olay terim kümeleri dondurulmuş beş küme (Anneler, Babalar, BGT, İran, NBA).
5. Kararlılık: kuralı geçen konular için 3 farklı %80 alt örnekte konu bazında üst-15 Jaccard ortalaması >= 0,5.
6. Zaman kriteri: önceki 5.6 kriteri (komşu +-7 gün, olay günü hariç, >=1.000 tweet'li günler, yumuşak VE argmax, B = 20.000), duygu karışımı, saat kapsamı ve saat-ağırlıklı oran.
7. İki-konu koşulu: aynı yapılandırmada, üst-15 kelime Jaccard benzerliği < 0,5 olan en az İKİ farklı konunun, 4, 5 ve 6. maddelerin hepsini sağlayıp İKİ FARKLI olayla eşleşmesi. İki konunun aynı olayla eşleşmesi ayrıca raporlanır ama birincil koşul değildir.
8. İnsan adımı: yalnızca (4), (5) ve (6)'yı geçen en az iki farklı konu içeren yapılandırmalar için, iki kodlayıcı bağımsız olarak temsilî 10 tweet'in en az 7'sinin olayla ilgili olduğunu işaretler ve konu ismi olayla ilişkili olmalıdır. Birden fazla yapılandırma geçerse deterministik sıra: önce en küçük k, sonra L1 < L2; yine de hepsi raporlanır.
9. Kapsam: yalnızca (4)'ü geçen konular analiz edilir; 10 yapılandırma x tüm olay günü keşif taraması YAPILMAYACAK; terimsiz duyarlılık YAPILMAYACAK (olaya özgül konu zaten o terimlerden oluşur); onun yerine olay terimli tweet'lerin konudaki payı (kesinlik) raporlanır.
10. Raporlama: 10 yapılandırmanın TAMAMI sonuç ne olursa olsun tabloda gösterilir (kaç denendiği raporda belirtilir); sonuç olumsuz olsa da yazılır; önceki k=20/30/50 ve 5.15 sonuçları değişmez. Haftalık takvim örüntüleri (5.15) hocanın cevabı gereği "ek bulgu"dur, bu aramanın parçası değildir.
""")

md("""
---
## 5.16 Durak listesi ve konu sayısı taraması (ön kayıtlı)
Yukarıdaki `5.16 ÖN KAYIT` kuralları değiştirilmeden `10` yapılandırma (`L1`, `L2` × `k ∈ {15, 20, 30, 40, 50}`) `topic_50k` eğitim bölümü (`39.889` tweet) üzerinde çalıştırılmış ve `213.496` temiz tweet'e yalnızca `.transform(...)` uygulanmıştır (`k=20/30/50` genişletilmiş liste sonuçları ile `5.15` korunur; defterde tweet metni gösterilmez).
""")

code(
    "5.16 ön kayıt ızgarasını (L1/L2 x k in {15,20,30,40,50}) çalıştırır veya sonuclar/ önbelleğinden yükler; içerik kuralı ilk 3 konu, geçenler için 3x%80 kararlılık, kesinlik, 5.6 B=20.000 zaman kriteri, duygu karışımı, saat kapsamı/ağırlıklı oran ve 7. madde iki-konu koşulu özetini yazdırır (tweet metni gösterilmez).",
    """
S516_ICERIK_CSV = os.path.join(OUT_DIR, 'adim5_durak_k_taramasi_icerik_kurali.csv')
S516_OZET_CSV   = os.path.join(OUT_DIR, 'adim5_durak_k_taramasi_ozet.csv')
S516_KAR_CSV    = os.path.join(OUT_DIR, 'adim5_durak_k_taramasi_gecenler_kararlilik.csv')
S516_KES_CSV    = os.path.join(OUT_DIR, 'adim5_durak_k_taramasi_gecenler_kesinlik.csv')
S516_ZAM_CSV    = os.path.join(OUT_DIR, 'adim5_durak_k_taramasi_gecenler_zaman.csv')
S516_DUY_CSV    = os.path.join(OUT_DIR, 'adim5_durak_k_taramasi_gecenler_duygu.csv')
S516_SAAT_CSV   = os.path.join(OUT_DIR, 'adim5_durak_k_taramasi_gecenler_saat.csv')

s516_files = [S516_ICERIK_CSV, S516_OZET_CSV, S516_KAR_CSV, S516_KES_CSV, S516_ZAM_CSV, S516_DUY_CSV, S516_SAAT_CSV]

STOP_L1_516 = sorted(set(STOP_TWITTER) | {'day', 'today', 'happy'})
STOP_L2_516 = sorted(set(STOP_L1_516) | {'tomorrow', 'tonight', 'night', 'time', 'morning', 'week', 'weekend', 'yesterday'})
STOP_GRID_516 = [('L1', STOP_L1_516), ('L2', STOP_L2_516)]
K_GRID_516 = [15, 20, 30, 40, 50]

if (not RUN_FULL_GRID) and all(os.path.exists(p) for p in s516_files):
    df_516_ic   = pd.read_csv(S516_ICERIK_CSV)
    df_516_oz   = pd.read_csv(S516_OZET_CSV)
    df_516_kar  = pd.read_csv(S516_KAR_CSV)
    df_516_kes  = pd.read_csv(S516_KES_CSV)
    df_516_zam  = pd.read_csv(S516_ZAM_CSV)
    df_516_duy  = pd.read_csv(S516_DUY_CSV)
    df_516_saat = pd.read_csv(S516_SAAT_CSV)
else:
    if 'saat' not in df_prep.columns:
        df_prep['saat'] = pd.to_datetime(df_prep['dt']).dt.hour.astype(int)

    rng_s516 = np.random.RandomState(RANDOM_STATE)
    n_tr_516 = len(t50_tr)
    sub_idx_516 = [rng_s516.choice(n_tr_516, size=int(round(0.80 * n_tr_516)), replace=False) for _ in range(3)]

    ic_rows_516, oz_rows_516 = [], []
    kar_rows_516, kes_rows_516 = [], []
    zam_rows_516, duy_rows_516, saat_rows_516 = [], [], []

    for l_ad, slist in STOP_GRID_516:
        tf_cfg = TfidfVectorizer(stop_words=slist, min_df=10, max_df=0.50)
        X_tr_cfg = tf_cfg.fit_transform(t50_tr['text_topic'])
        X_213_cfg = tf_cfg.transform(df_prep['text_topic'])
        vocab_cfg = tf_cfg.get_feature_names_out()
        n_vocab = int(len(vocab_cfg))

        for k_val in K_GRID_516:
            cfg_ad = f'{l_ad}_k{k_val}'
            nmf_cfg = NMF(n_components=k_val, init='nndsvda', max_iter=300, random_state=RANDOM_STATE).fit(X_tr_cfg)
            W_cfg = nmf_cfg.transform(X_213_cfg)
            rs_cfg = W_cfg.sum(axis=1)
            val_cfg = rs_cfg > 0
            n_bos_cfg = int((~val_cfg).sum())
            Wn_cfg = np.zeros_like(W_cfg, dtype=np.float64)
            Wn_cfg[val_cfg] = W_cfg[val_cfg] / rs_cfg[val_cfg, None]
            tid_cfg = np.where(val_cfg, np.argmax(W_cfg, axis=1), -1)
            base_cfg = {ti: float((tid_cfg[val_cfg] == ti).mean()) for ti in range(k_val)}
            top15_sets_cfg = [set(vocab_cfg[np.argsort(c)[::-1][:15]]) for c in nmf_cfg.components_]
            top15_str_cfg = [', '.join(vocab_cfg[np.argsort(c)[::-1][:15]]) for c in nmf_cfg.components_]

            pass_pairs_cfg = []
            for o_ad, o_cfg in OLAY_TERIMLERI.items():
                m_t = (df_prep[f'ind_{o_ad}'].values == 1)
                m_ev = val_cfg & m_t
                cand = []
                for ti in range(k_val):
                    arg_ev = float((tid_cfg[m_ev] == ti).mean())
                    soft_ev = float(Wn_cfg[m_ev, ti].mean())
                    b_arg = base_cfg[ti]
                    zg = (arg_ev / b_arg) if b_arg > 0 else 0.0
                    gc = (arg_ev * 100.0 >= 20.0) and (zg >= 3.0)
                    cand.append((arg_ev, soft_ev, ti, b_arg, zg, gc))
                cand.sort(key=lambda x: (x[0], x[1]), reverse=True)
                any_p = any(x[5] for x in cand)
                for _, _, ti, _, _, gc in cand:
                    if gc:
                        pass_pairs_cfg.append((o_ad, ti))
                for r_i, (arg_ev, soft_ev, ti, b_arg, zg, gc) in enumerate(cand[:3], start=1):
                    ilk3 = ', '.join(vocab_cfg[np.argsort(nmf_cfg.components_[ti])[::-1][:3]])
                    ic_rows_516.append({
                        'yapilandirma': cfg_ad, 'durak_listesi': l_ad, 'durak_kelime_sayisi': len(slist),
                        'k': k_val, 'sozluk_boyutu': n_vocab, 'bos_belge_213k': n_bos_cfg,
                        'olay': o_ad, 'terimli_tweet_toplam': int(m_t.sum()), 'terimli_tweet_atanmis': int(m_ev.sum()),
                        'sira': r_i, 'konu_no': ti, 'ilk3_kelime': ilk3,
                        'yumusak_pay_pct': round(100.0 * soft_ev, 2),
                        'argmax_pay_pct': round(100.0 * arg_ev, 2),
                        'taban_argmax_pct': round(100.0 * b_arg, 2),
                        'zenginlesme_oran': round(zg, 2),
                        'kural_saglandi': bool(gc),
                        'kural_sonucu': 'içerik temelli beklenen konu' if gc else ('konu düzeyinde eşleşme yok' if not any_p else 'eşik altı'),
                        'olay_kural_ozeti': 'içerik temelli beklenen konu var' if any_p else 'konu düzeyinde eşleşme yok',
                    })

            pass_topics_cfg = sorted(set(ti for _, ti in pass_pairs_cfg))
            kar_cfg_map = {}
            if pass_topics_cfg:
                pts_cfg = np.zeros((k_val, 3))
                for s_i, idx_s in enumerate(sub_idx_516):
                    sm = NMF(n_components=k_val, init='nndsvda', max_iter=300, random_state=RANDOM_STATE).fit(X_tr_cfg[idx_s])
                    ss = [set(vocab_cfg[np.argsort(c)[::-1][:15]]) for c in sm.components_]
                    jmat = jaccard_matrix(top15_sets_cfg, ss)
                    ri, ci = linear_sum_assignment(-jmat)
                    for r, c in zip(ri, ci):
                        pts_cfg[r, s_i] = jmat[r, c]
                for ti in pass_topics_cfg:
                    ort_j = float(pts_cfg[ti].mean())
                    et_k = 'kararlı (>=0.5)' if ort_j >= 0.50 else 'kararsız'
                    kar_cfg_map[ti] = (et_k, round(ort_j, 4))
                    kar_rows_516.append({
                        'yapilandirma': cfg_ad, 'durak_listesi': l_ad, 'k': k_val, 'konu_no': ti,
                        'j_alt1': round(float(pts_cfg[ti, 0]), 4),
                        'j_alt2': round(float(pts_cfg[ti, 1]), 4),
                        'j_alt3': round(float(pts_cfg[ti, 2]), 4),
                        'ort_jaccard': round(ort_j, 4),
                        'etiket': et_k,
                        'ust_15_kelime': top15_str_cfg[ti],
                    })

                df_at_c = df_prep[val_cfg].copy().reset_index(drop=True)
                W_at_c, am_at_c = Wn_cfg[val_cfg], tid_cfg[val_cfg]
                gun_ind_c = {g: np.where(df_at_c['day_str'].values == g)[0] for g in gun_sirali}
                sg_c = soft_gun_df[['day_str', 'day_dt', 'kucuk_gun_lt1000']].copy()
                for ti in pass_topics_cfg:
                    sg_c[f'soft_k{ti}'] = [float(W_at_c[gun_ind_c[g], ti].mean()) for g in gun_sirali]
                    sg_c[f'argmax_k{ti}'] = [float((am_at_c[gun_ind_c[g]] == ti).mean()) for g in gun_sirali]

                for o_ad, ti in pass_pairs_cfg:
                    m_t = (df_prep[f'ind_{o_ad}'].values == 1)
                    m_ev = val_cfg & m_t
                    n_arg_ti = int((tid_cfg == ti).sum())
                    n_ortak = int(((tid_cfg == ti) & m_t).sum())
                    et_k, ort_j = kar_cfg_map[ti]
                    kes_rows_516.append({
                        'yapilandirma': cfg_ad, 'durak_listesi': l_ad, 'k': k_val,
                        'olay': o_ad, 'konu_no': ti, 'kararlilik': et_k,
                        'olay_terimli_toplam': int(m_t.sum()),
                        'olay_terimli_atanmis': int(m_ev.sum()),
                        'argmax_tweet_sayisi': n_arg_ti,
                        'ortak_tweet_sayisi': n_ortak,
                        'olay_terimlide_konu_payi_pct': round(100.0 * n_ortak / max(1, int(m_ev.sum())), 2),
                        'konu_argmax_icinde_olay_terim_pct': round(100.0 * n_ortak / max(1, n_arg_ti), 2),
                    })

                    cfg_o = OLAY_TERIMLERI[o_ad]
                    for g_str in cfg_o['gunler']:
                        km = komsu_mask_al(g_str, cfg_o['sadece_17_25'])
                        kd = sg_c.loc[km, 'day_str'].tolist()
                        io = gun_ind_c[g_str]
                        rs = cift_bootstrap_testi(W_at_c[io, ti], sg_c.loc[km, f'soft_k{ti}'].values, n_boot=20000, seed=RANDOM_STATE)
                        ra = cift_bootstrap_testi((am_at_c[io] == ti).astype(float), sg_c.loc[km, f'argmax_k{ti}'].values, n_boot=20000, seed=RANDOM_STATE)
                        et_z = 'güvenilmez (<5 komşu)' if len(kd) < 5 else ('eşleşti (yumuşak + argmax)' if (rs['ci_ok'] and ra['ci_ok']) else ('tanıma duyarlı' if (rs['ci_ok'] or ra['ci_ok']) else 'eşleşmedi'))
                        zam_rows_516.append({
                            'yapilandirma': cfg_ad, 'durak_listesi': l_ad, 'k': k_val,
                            'olay': o_ad, 'test_gunu': g_str, 'konu': f'Konu {ti}',
                            'kararlilik': et_k, 'ort_jaccard': ort_j,
                            'atanmis_gun_tweet': len(io), 'n_komsu': len(kd), 'n_boot': 20000,
                            'yumusak_olay_pct': rs['olay_pay_pct'], 'yumusak_ci95': f"[{rs['olay_ci95_alt']}, {rs['olay_ci95_ust']}]",
                            'yumusak_komsu_pct': rs['komsu_ort_pct'], 'yumusak_komsu_ust': rs['komsu_ci95_ust'],
                            'yumusak_oran': rs['oran'], 'yumusak_ci_ok': rs['ci_ok'], 'yumusak_p_raw': rs['p_raw'],
                            'argmax_olay_pct': ra['olay_pay_pct'], 'argmax_ci95': f"[{ra['olay_ci95_alt']}, {ra['olay_ci95_ust']}]",
                            'argmax_komsu_pct': ra['komsu_ort_pct'], 'argmax_komsu_ust': ra['komsu_ci95_ust'],
                            'argmax_oran': ra['oran'], 'argmax_ci_ok': ra['ci_ok'], 'argmax_p_raw': ra['p_raw'],
                            'sonuc_etiket': et_z, 'uyari': '%100 olumsuz blok' if cfg_o['sadece_17_25'] else '-',
                        })

                        for yv, yad in [(1, 'Olumlu (y=1)'), (0, 'Olumsuz (y=0)')]:
                            ioy = io[df_at_c.loc[io, 'y'].values == yv]
                            if len(ioy) == 0:
                                continue
                            soy, aoy = float(W_at_c[ioy, ti].mean()), float((am_at_c[ioy] == ti).mean())
                            sky, aky = [], []
                            for kg in kd:
                                ik = gun_ind_c[kg]
                                iky = ik[df_at_c.loc[ik, 'y'].values == yv]
                                if len(iky) > 0:
                                    sky.append(float(W_at_c[iky, ti].mean()))
                                    aky.append(float((am_at_c[iky] == ti).mean()))
                            kso = float(np.mean(sky)) if sky else np.nan
                            kao = float(np.mean(aky)) if aky else np.nan
                            duy_rows_516.append({
                                'yapilandirma': cfg_ad, 'olay': o_ad, 'test_gunu': g_str, 'konu': f'Konu {ti}',
                                'duygu': yad, 'olay_tweet': len(ioy),
                                'yumusak_olay_pct': round(100*soy, 2), 'yumusak_komsu_pct': round(100*kso, 2),
                                'yumusak_oran': round(soy/kso, 2) if (kso and kso > 0) else np.inf,
                                'argmax_olay_pct': round(100*aoy, 2), 'argmax_komsu_pct': round(100*kao, 2),
                                'argmax_oran': round(aoy/kao, 2) if (kao and kao > 0) else np.inf,
                            })

                        sub_o = df_at_c.iloc[io]
                        sub_k = df_at_c[df_at_c['day_str'].isin(kd)]
                        q_h = sub_k['saat'].value_counts().reindex(range(24), fill_value=0).values.astype(float)
                        q_h /= q_h.sum()
                        os0, oa0 = float(W_at_c[io, ti].mean()), float((am_at_c[io] == ti).mean())
                        ks0, ka0 = float(sg_c.loc[km, f'soft_k{ti}'].mean()), float(sg_c.loc[km, f'argmax_k{ti}'].mean())
                        ws, rws, rwa = 0.0, 0.0, 0.0
                        for h in range(24):
                            hm = (sub_o['saat'].values == h)
                            if hm.sum() > 0 and q_h[h] > 0:
                                ws += q_h[h]
                                rws += q_h[h] * float(W_at_c[io[hm], ti].mean())
                                rwa += q_h[h] * float((am_at_c[io[hm]] == ti).mean())
                        saat_rows_516.append({
                            'yapilandirma': cfg_ad, 'olay': o_ad, 'test_gunu': g_str, 'konu': f'Konu {ti}',
                            'aktif_saat_sayisi': int(df_prep.loc[df_prep['day_str'] == g_str, 'saat'].nunique()),
                            'kismi_gun_le12': int(df_prep.loc[df_prep['day_str'] == g_str, 'saat'].nunique() <= 12),
                            'kapsanan_komsu_saat_pct': round(100 * ws, 2),
                            'orijinal_yumusak_pct': round(100 * os0, 3), 'saat_ag_yumusak_pct': round(100 * rws / ws, 3),
                            'orijinal_yumusak_oran': round(os0 / ks0, 2), 'saat_ag_yumusak_oran': round((rws / ws) / ks0, 2),
                            'orijinal_argmax_pct': round(100 * oa0, 3), 'saat_ag_argmax_pct': round(100 * rwa / ws, 3),
                            'orijinal_argmax_oran': round(oa0 / ka0, 2), 'saat_ag_argmax_oran': round((rwa / ws) / ka0, 2),
                        })

            # Madde 7 değerlendirmesi (bu yapılandırma için)
            gecen_456 = []
            for zr in [z for z in zam_rows_516 if z['yapilandirma'] == cfg_ad]:
                ti_z = int(zr['konu'].split()[1])
                if zr['kararlilik'] == 'kararlı (>=0.5)' and zr['sonuc_etiket'] == 'eşleşti (yumuşak + argmax)':
                    gecen_456.append((zr['olay'], ti_z))
            gecen_456_konular = sorted(set(t for _, t in gecen_456))
            gecen_456_olaylar = sorted(set(o for o, _ in gecen_456))

            # Üst-15 Jaccard < 0.5 ile farklı konu bileşen sayısı
            if len(gecen_456_konular) <= 1:
                farkli_konu_j_lt05 = len(gecen_456_konular)
            else:
                # Greedy/connected components where edge exists if Jaccard >= 0.5 (distinct topics require Jaccard < 0.5)
                benzer_gruplar = []
                for t_cand in gecen_456_konular:
                    if all((len(top15_sets_cfg[t_cand] & top15_sets_cfg[t_rep]) / len(top15_sets_cfg[t_cand] | top15_sets_cfg[t_rep])) < 0.50 for t_rep in benzer_gruplar):
                        benzer_gruplar.append(t_cand)
                farkli_konu_j_lt05 = len(benzer_gruplar)

            iki_konu_farkli_olay = (farkli_konu_j_lt05 >= 2) and (len(gecen_456_olaylar) >= 2)
            iki_konu_ayni_olay = (farkli_konu_j_lt05 >= 2) and (len(gecen_456_olaylar) == 1)
            insan_gerekli = (farkli_konu_j_lt05 >= 2)

            oz_rows_516.append({
                'yapilandirma': cfg_ad,
                'durak_listesi': l_ad,
                'durak_kelime_sayisi': len(slist),
                'k': k_val,
                'sozluk_boyutu': n_vocab,
                'bos_belge_213k': n_bos_cfg,
                'kural4_gecen_cift': len(pass_pairs_cfg),
                'kural4_gecen_konular': '; '.join(f'{o}: Konu {t}' for o, t in pass_pairs_cfg) if pass_pairs_cfg else '-',
                'kural4_farkli_konu': len(pass_topics_cfg),
                'kural5_kararli_konu': sum(1 for ti in pass_topics_cfg if kar_cfg_map[ti][0] == 'kararlı (>=0.5)'),
                'kural6_zaman_gecen_cift': len(gecen_456),
                'kural6_farkli_olay': len(gecen_456_olaylar),
                'kural456_farkli_konu_jaccard_lt05': farkli_konu_j_lt05,
                'iki_konu_farkli_olay_kosulu': bool(iki_konu_farkli_olay),
                'iki_konu_ayni_olay_notu': bool(iki_konu_ayni_olay),
                'insan_adimi_gerekli': bool(insan_gerekli),
                'durum_ozeti': (
                    'koşul sağlandı (en az 2 farklı konu x 2 farklı olay)' if iki_konu_farkli_olay else (
                        'aynı olayda >=2 konu' if iki_konu_ayni_olay else (
                            f"koşul sağlanmadı (0 konu geçti)" if not pass_pairs_cfg else
                            f"koşul sağlanmadı (tek olay/konu: {', '.join(gecen_456_olaylar) if gecen_456_olaylar else 'zaman/kararlılık elendi'})"
                        )
                    )
                ),
            })

    df_516_ic   = pd.DataFrame(ic_rows_516)
    df_516_oz   = pd.DataFrame(oz_rows_516)
    df_516_kar  = pd.DataFrame(kar_rows_516)
    df_516_kes  = pd.DataFrame(kes_rows_516)
    df_516_zam  = pd.DataFrame(zam_rows_516)
    df_516_duy  = pd.DataFrame(duy_rows_516)
    df_516_saat = pd.DataFrame(saat_rows_516)

    df_516_ic.to_csv(S516_ICERIK_CSV, index=False)
    df_516_oz.to_csv(S516_OZET_CSV, index=False)
    df_516_kar.to_csv(S516_KAR_CSV, index=False)
    df_516_kes.to_csv(S516_KES_CSV, index=False)
    df_516_zam.to_csv(S516_ZAM_CSV, index=False)
    df_516_duy.to_csv(S516_DUY_CSV, index=False)
    df_516_saat.to_csv(S516_SAAT_CSV, index=False)

print('=== 5.16a. 10 YAPILANDIRMA ÖZETİ VE 7. MADDE İKİ-KONU KOŞULU DEĞERLENDİRMESİ ===')
print(df_516_oz[['yapilandirma', 'durak_kelime_sayisi', 'sozluk_boyutu', 'bos_belge_213k',
                 'kural4_gecen_cift', 'kural4_gecen_konular', 'kural5_kararli_konu',
                 'kural6_zaman_gecen_cift', 'kural6_farkli_olay', 'kural456_farkli_konu_jaccard_lt05',
                 'iki_konu_farkli_olay_kosulu', 'insan_adimi_gerekli', 'durum_ozeti']].to_string(index=False))

n_insan = int(df_516_oz['insan_adimi_gerekli'].sum())
print(f'\\n8. madde insan adımı gereken yapılandırma sayısı: {n_insan}/10' + (' -> yerel_kullanim/ şablonu üretilmedi.' if n_insan == 0 else ''))

print('\\n=== 5.16b. İÇERİK TEMELLİ KURAL: 10 YAPILANDIRMA x 5 OLAY x İLK 3 KONU (150 SATIR) ===')
cols_ic516 = ['yapilandirma', 'sozluk_boyutu', 'olay', 'terimli_tweet_toplam', 'terimli_tweet_atanmis',
              'sira', 'konu_no', 'ilk3_kelime', 'argmax_pay_pct', 'taban_argmax_pct', 'zenginlesme_oran', 'kural_sonucu']
print(df_516_ic[cols_ic516].to_string(index=False))

print('\\n=== 5.16c. KURALI GEÇEN KONULAR: 3x%80 KARARLILIK ===')
print(df_516_kar.to_string(index=False))

print('\\n=== 5.16d. KURALI GEÇEN KONULAR: KESİNLİK VE OLAY TERİMLİ PAY ===')
print(df_516_kes.to_string(index=False))

print('\\n=== 5.16e. KURALI GEÇEN KONULAR: 5.6 ZAMAN KRİTERİ (B = 20.000, Yumuşak + Argmax) ===')
cols_z516 = ['yapilandirma', 'olay', 'test_gunu', 'konu', 'kararlilik', 'n_komsu',
             'yumusak_olay_pct', 'yumusak_komsu_pct', 'yumusak_oran', 'yumusak_ci_ok', 'yumusak_p_raw',
             'argmax_olay_pct', 'argmax_komsu_pct', 'argmax_oran', 'argmax_ci_ok', 'argmax_p_raw', 'sonuc_etiket', 'uyari']
print(df_516_zam[cols_z516].to_string(index=False))

print('\\n=== 5.16f. KURALI GEÇEN KONULAR: DUYGU KARIŞIMI KONTROLÜ ===')
print(df_516_duy.to_string(index=False))

print('\\n=== 5.16g. KURALI GEÇEN KONULAR: SAAT KAPSAMI VE SAAT-AĞIRLIKLI ORAN ===')
print(df_516_saat.to_string(index=False))
"""
)

md("""
---
## 5.17 Sonuç: konu–olay eşleşmesi şartı
- Hocamızın yönlendirmesi doğrultusunda katalogdaki "en az iki konunun takvimdeki bir olayla eşleştirilmesi" şartı **en az iki FARKLI konunun** birer takvim olayıyla eşleşmesini gerektirir; aynı konunun iki olayla eşleşmesi tek başına yeterli değildir.
- Bu kapsamda `L0` (`k=20, 30, 50`) ve ön kayıtlı `10` yapılandırma (`L1`, `L2` × `k ∈ {15, 20, 30, 40, 50}`) olmak üzere toplam **`13` yapılandırma** denenmiştir (`L0` sonuçları ve `5.15` sonuçları değişmemiştir).
- Ön kayıtlı `10` yapılandırmanın **hiçbirinde iki-konu koşulu sağlanmamıştır (`0/10`)**: yalnızca Anneler Günü için `3` yapılandırmada içerik kuralını geçen aday konu çıkmış (`L1 k=50` Konu `38`: kesinlik `%13,76`; `L2 k=15` Konu `12`: `%3,96`; `L2 k=40` Konu `34`: `%14,88`), Babalar Günü, BGT Finali, İran Seçimi ve NBA Finalleri için hiçbir yapılandırmada konu oluşmamıştır (`8.` madde insan adımı tetiklenmemiştir).
- Önceki `L0 k=20` modelinde Konu `3` iki olayda tam eşleşmiş olsa da iki kodlayıcı tarafından *"Bulgu değildir"* işaretlenmiştir; Konu `15` yalnızca yumuşak tanımda eşleşmiştir ve tüm konu düzeyi eşleşmeleri olay terimli tweet'lerden kaynaklanmaktadır (`5.12` terimsiz oranlar `0,97×–1,08×`). `L0 k=50`'de ise yalnızca Konu `3` kararlı (`0,88`) ve zamanda eşleşmiş olup kesinliği `%10,7` (Anneler) / `%4,5` (Babalar) düzeyindedir; Konu `48` (NBA) kararsız (`0,48`) ve eşleşmemiştir.
- Terim düzeyinde (`5.7`) dört olay eşleşmiştir (Anneler Günü `8,45×`, Babalar Günü `8,55×`, BGT Finali `13,58×`, NBA `14` Haziran `8,48×`); bu sonuçlar **"konu modeli dışı, sözlük tabanlı"** destekleyici kanıttır.
- Haftalık takvim örüntüleri (`5.15`: Konu `4` Cuma `1,19×`, `p_holm = 0,0052`; Konu `0` hafta içi `1,27×`, `p_holm = 0,0005`) **"ek bulgu"**dur ve takvim olayı sayılmaz.
""")

# ==============================================================================
# STEP 4: OLAP STAR SCHEMA, POWER BI & ANOMALY INPUTS
# ==============================================================================
md("""
---
## Adım 4 · OLAP Yıldız Şeması, Power BI Veri Katmanı ve Anomali Girdi Dosyaları

Tane = **1 temiz tweet (`213.496` satır)** olacak biçimde **kullanıcı boyutu olmadan** dört tablodan oluşan yıldız şeması kurulur:
- **`fact_tweet`** (`213.496` satır): `tweet_sk`, `date_key`, `saat`, `topic_id` (`-1` dahil), `w_max`, `belirgin` (`0/1`), `y`, `blok_bayragi` (`17–25 Haz = 1`). *(`user_gid` ve tweet metni YOKTUR.)*
- **`dim_date`** (`48` aktif gün): `date_key`, `tarih`, `gun`, `hafta`, `ay`, `ay_adi`, `haftanin_gunu`, `hafta_sonu`, **`aktif_saat_sayisi`**, **`kismi_gun_bayragi`** (`<= 12` saat), `kucuk_gun_bayragi`, `blok_17_25_bayragi`, `olay_gunu_bayragi`, `olay_adi`.
- **`dim_topic`** (`21` satır, `-1..19`): `topic_id`, `gecici_etiket` (`"Konu k: ilk 3 kelime"`), `ust_15_kelime`, `kararlilik`, `boyut`, boş `isim_A`, `isim_B`, `uzlasilan_isim`.
- **`dim_sentiment`** (`2` satır): `y`, `duygu_etiketi`, `kaynak_notu`.

Ayrıca anomali görevini yürütecek ekip arkadaşı için **`sonuclar/anomali_girdi/`** altına yalnızca gün bazlı özet seriler (`gunluk_konu_serisi_ham.csv`, `gunluk_konu_serisi_saat_std.csv`, `dim_date.csv`, `README_anomali_girdi.md`) kaydedilir.
""")

code(
    "Yıldız şeması tablolarını (aktif_saat_sayisi ve kismi_gun_bayragi dahil) powerbi_veri/ içine, anomali girdi dosyalarını sonuclar/anomali_girdi/ içine yazar ve 5 OLAP pivot tablosunu yazdırır.",
    """
PBI_DIR = os.path.join(BASE_DIR, 'powerbi_veri')
ANOM_DIR = os.path.join(OUT_DIR, 'anomali_girdi')
os.makedirs(PBI_DIR, exist_ok=True)
os.makedirs(ANOM_DIR, exist_ok=True)

dt_pbi = pd.to_datetime(df_prep['dt'])
date_keys = dt_pbi.dt.strftime('%Y%m%d').astype(int)

# 1) fact_tweet (213.496 satır; user_gid ve metin YOK)
fact_tweet = pd.DataFrame({
    'tweet_sk': np.arange(1, len(df_prep) + 1, dtype=np.int64),
    'date_key': date_keys.values,
    'saat': dt_pbi.dt.hour.astype(int).values,
    'topic_id': df_prep['topic_id'].astype(int).values,
    'w_max': np.round(df_prep['w_max'].astype(float).values, 6),
    'belirgin': df_prep['belirgin'].astype(int).values,
    'y': df_prep['y'].astype(int).values,
    'blok_bayragi': (pd.to_datetime(df_prep['day']) >= pd.Timestamp('2009-06-17')).astype(int).values,
})

# 2) dim_date (48 aktif gün; aktif_saat_sayisi ve kismi_gun_bayragi dahil)
olay_gun_ad_map = {}
for o_ad, cfg in OLAY_TERIMLERI.items():
    for g_str in cfg['gunler']:
        olay_gun_ad_map[g_str] = o_ad if g_str not in olay_gun_ad_map else f"{olay_gun_ad_map[g_str]} + {o_ad}"

ay_adlari_tr = {4: 'Nisan', 5: 'Mayıs', 6: 'Haziran'}
dim_date_rows = []
for g_str in gun_sirali:
    g_dt = pd.Timestamp(g_str)
    n_gun_tw = int((df_prep['day_str'].values == g_str).sum())
    n_aktif_hr = int(gun_aktif_saat[g_str])
    dow_i = int(g_dt.dayofweek)
    dim_date_rows.append({
        'date_key': int(g_dt.strftime('%Y%m%d')),
        'tarih': g_str,
        'gun': int(g_dt.day),
        'hafta': int(g_dt.isocalendar().week),
        'ay': int(g_dt.month),
        'ay_adi': ay_adlari_tr[int(g_dt.month)],
        'haftanin_gunu': dow_names_tr[dow_i],
        'hafta_sonu': int(dow_i >= 5),
        'aktif_saat_sayisi': n_aktif_hr,
        'kismi_gun_bayragi': int(n_aktif_hr <= 12),
        'kucuk_gun_bayragi': int(n_gun_tw < 1000),
        'blok_17_25_bayragi': int(g_dt >= pd.Timestamp('2009-06-17')),
        'olay_gunu_bayragi': int(g_str in olay_gun_ad_map),
        'olay_adi': olay_gun_ad_map.get(g_str, 'Yok'),
    })
dim_date = pd.DataFrame(dim_date_rows)

# 3) dim_topic (topic_id = -1 ve 0..19; sonuclar/isimlendirme_uzlasma.csv mevcutsa doldurulur)
uz_csv_pbi = os.path.join(OUT_DIR, 'isimlendirme_uzlasma.csv')
uz_map_pbi = pd.read_csv(uz_csv_pbi, keep_default_na=False).set_index('konu_no') if os.path.exists(uz_csv_pbi) else None
dim_topic_rows = [{
    'topic_id': -1,
    'gecici_etiket': 'Konu -1: Konu Atanamadı',
    'ust_15_kelime': '-',
    'kararlilik': '-',
    'boyut': int((fact_tweet['topic_id'] == -1).sum()),
    'isim_A': '-',
    'isim_B': '-',
    'uzlasilan_kategori': '-',
    'uzlasilan_isim': 'Konu atanamadı',
    'isim_uyumu': '-',
    'uzlasilan_hangi_konuyla_ayni': '',
    'etiket': 'Konu -1: Konu atanamadı',
}]
for t_i in range(20):
    ilk3 = ', '.join([w.strip() for w in final_top15[t_i].split(',')][:3])
    if uz_map_pbi is not None and t_i in uz_map_pbi.index:
        ur = uz_map_pbi.loc[t_i]
        uz_is = ur['uzlasilan_isim']
        et_val = f'Konu {t_i}: {uz_is}' if str(uz_is).strip() != '' else f'Konu {t_i}: [bulgu değildir] {ilk3}'
        dim_topic_rows.append({
            'topic_id': t_i,
            'gecici_etiket': f'Konu {t_i}: {ilk3}',
            'ust_15_kelime': final_top15[t_i],
            'kararlilik': kar_map.loc[t_i, 'etiket'],
            'boyut': int((fact_tweet['topic_id'] == t_i).sum()),
            'isim_A': ur['isim_A'],
            'isim_B': ur['isim_B'],
            'uzlasilan_kategori': ur['uzlasilan_kategori'],
            'uzlasilan_isim': uz_is,
            'isim_uyumu': ur['isim_uyumu'],
            'uzlasilan_hangi_konuyla_ayni': '12' if t_i == 16 else '',
            'etiket': et_val,
        })
    else:
        dim_topic_rows.append({
            'topic_id': t_i,
            'gecici_etiket': f'Konu {t_i}: {ilk3}',
            'ust_15_kelime': final_top15[t_i],
            'kararlilik': kar_map.loc[t_i, 'etiket'],
            'boyut': int((fact_tweet['topic_id'] == t_i).sum()),
            'isim_A': '',
            'isim_B': '',
            'uzlasilan_kategori': '',
            'uzlasilan_isim': '',
            'isim_uyumu': '',
            'uzlasilan_hangi_konuyla_ayni': '',
            'etiket': f'Konu {t_i}: {ilk3}',
        })
dim_topic = pd.DataFrame(dim_topic_rows)

# 4) dim_sentiment
dim_sentiment = pd.DataFrame([
    {'y': 0, 'duygu_etiketi': 'Olumsuz', 'kaynak_notu': 'Otomatik emoticon kuralı (target=0)'},
    {'y': 1, 'duygu_etiketi': 'Olumlu', 'kaynak_notu': 'Otomatik emoticon kuralı (target=4)'},
])

assert len(fact_tweet) == 213496
assert set(fact_tweet['date_key']).issubset(set(dim_date['date_key']))
assert set(fact_tweet['topic_id']).issubset(set(dim_topic['topic_id']))
assert set(fact_tweet['y']).issubset(set(dim_sentiment['y']))
for df_chk_pbi in [fact_tweet, dim_date, dim_topic, dim_sentiment]:
    for col_chk in df_chk_pbi.columns:
        assert 'user' not in col_chk.lower() and 'text' not in col_chk.lower() and 'clean' not in col_chk.lower()

fact_tweet.to_csv(os.path.join(PBI_DIR, 'fact_tweet.csv'), index=False)
dim_date.to_csv(os.path.join(PBI_DIR, 'dim_date.csv'), index=False)
dim_topic.to_csv(os.path.join(PBI_DIR, 'dim_topic.csv'), index=False)
dim_sentiment.to_csv(os.path.join(PBI_DIR, 'dim_sentiment.csv'), index=False)

print(f'Power BI tabloları kaydedildi ({PBI_DIR}/):')
print(f'  fact_tweet    : {len(fact_tweet):,} x {fact_tweet.shape[1]} -> {fact_tweet.columns.tolist()}')
print(f'  dim_date      : {len(dim_date):,} x {dim_date.shape[1]} -> {dim_date.columns.tolist()}')
print(f'  dim_topic     : {len(dim_topic):,} x {dim_topic.shape[1]} -> {dim_topic.columns.tolist()}')
print(f'  dim_sentiment : {len(dim_sentiment):,} x {dim_sentiment.shape[1]} -> {dim_sentiment.columns.tolist()}')

# ==================================================================
# ARKADAŞA ANOMALİ GİRDİ DOSYALARI (sonuclar/anomali_girdi/)
# ==================================================================
# (1) gunluk_konu_serisi_ham.csv
ham_anom_rows = []
for idx_g, g_str in enumerate(gun_sirali):
    g_dt = pd.Timestamp(g_str)
    tot_n = int((df_prep['day_str'].values == g_str).sum())
    at_idx = gun_indeksleri[g_str]
    at_n = len(at_idx)
    neg1_oran = (tot_n - at_n) / float(tot_n)
    sat = {
        'tarih': g_str,
        'date_key': int(g_dt.strftime('%Y%m%d')),
        'toplam_tweet': tot_n,
        'atanmis_tweet': at_n,
        'atanamadi_neg1_oran': round(neg1_oran, 6),
    }
    for ki in range(20):
        sat[f'soft_k{ki}'] = round(float(W_at_norm[at_idx, ki].mean()), 6)
    for ki in range(20):
        sat[f'argmax_k{ki}'] = round(float((am_at[at_idx] == ki).mean()), 6)
    ham_anom_rows.append(sat)
df_anom_ham = pd.DataFrame(ham_anom_rows)
df_anom_ham.to_csv(os.path.join(ANOM_DIR, 'gunluk_konu_serisi_ham.csv'), index=False)

# (2) gunluk_konu_serisi_saat_std.csv
# Referans saat profili: 24/24 saat kapsamlı günlerin ortalama PDT saat dağılımı
tam24_gunler = [g for g in gun_sirali if gun_aktif_saat[g] == 24]
ref_hr_paylar = []
for tg in tam24_gunler:
    vc_h = df_atanmis.loc[df_atanmis['day_str'] == tg, 'saat'].value_counts().reindex(range(24), fill_value=0).values.astype(float)
    ref_hr_paylar.append(vc_h / vc_h.sum())
q_ref_24 = np.mean(ref_hr_paylar, axis=0)
q_ref_24 = q_ref_24 / q_ref_24.sum()

# -1 oranı için tüm temiz tweetlerin 24/24 referans saat profili
ref_hr_all = []
for tg in tam24_gunler:
    vc_ha = df_prep.loc[df_prep['day_str'] == tg, 'saat'].value_counts().reindex(range(24), fill_value=0).values.astype(float)
    ref_hr_all.append(vc_ha / vc_ha.sum())
q_ref_all24 = np.mean(ref_hr_all, axis=0)
q_ref_all24 = q_ref_all24 / q_ref_all24.sum()

std_anom_rows = []
for g_str in gun_sirali:
    g_dt = pd.Timestamp(g_str)
    tot_n = int((df_prep['day_str'].values == g_str).sum())
    at_idx = gun_indeksleri[g_str]
    at_n = len(at_idx)
    n_hr = int(gun_aktif_saat[g_str])

    sat = {
        'tarih': g_str,
        'date_key': int(g_dt.strftime('%Y%m%d')),
        'toplam_tweet': tot_n,
        'atanmis_tweet': at_n,
        'aktif_saat_sayisi': n_hr,
        'saat_std_uygulandi': int(n_hr >= 6),
    }
    if n_hr < 6:
        sat['atanamadi_neg1_oran'] = np.nan
        for ki in range(20):
            sat[f'soft_k{ki}'] = np.nan
        for ki in range(20):
            sat[f'argmax_k{ki}'] = np.nan
    else:
        # -1 oranı saat standardize
        sub_all_d = df_prep[df_prep['day_str'] == g_str]
        w_all_sum, rw_neg1 = 0.0, 0.0
        for h in range(24):
            hm_a = (sub_all_d['saat'].values == h)
            if hm_a.sum() > 0:
                w_all_sum += q_ref_all24[h]
                rw_neg1 += q_ref_all24[h] * float(sub_all_d['konu_atanamadi'].values[hm_a].mean())
        sat['atanamadi_neg1_oran'] = round(rw_neg1 / w_all_sum, 6)

        hrs_d = df_atanmis.loc[at_idx, 'saat'].values
        w_sum = 0.0
        soft_acc = np.zeros(20, dtype=np.float64)
        arg_acc = np.zeros(20, dtype=np.float64)
        for h in range(24):
            hm = (hrs_d == h)
            if hm.sum() > 0:
                w_sum += q_ref_24[h]
                soft_acc += q_ref_24[h] * W_at_norm[at_idx[hm], :].mean(axis=0)
                for ki in range(20):
                    arg_acc[ki] += q_ref_24[h] * float((am_at[at_idx[hm]] == ki).mean())
        soft_std = soft_acc / w_sum
        arg_std = arg_acc / w_sum
        for ki in range(20):
            sat[f'soft_k{ki}'] = round(float(soft_std[ki]), 6)
        for ki in range(20):
            sat[f'argmax_k{ki}'] = round(float(arg_std[ki]), 6)
    std_anom_rows.append(sat)

df_anom_std = pd.DataFrame(std_anom_rows)
df_anom_std.to_csv(os.path.join(ANOM_DIR, 'gunluk_konu_serisi_saat_std.csv'), index=False)
dim_date.to_csv(os.path.join(ANOM_DIR, 'dim_date.csv'), index=False)

readme_anom = f\"\"\"# Anomali Tespiti (Adım 8) Girdi Dosyaları

Bu klasör, **BSM 429 g1** projesinin **Adım 8 (Günlük Konu Payı Anomali Tespiti)** adımı için hazırlanmış olup **yalnızca gün × konu düzeyinde toplulaştırılmış özet seriler** içerir. Tweet metni, ham kayıt, `user` veya `user_gid` içermez.

## Dosyalar ve Sütunlar

1. **`gunluk_konu_serisi_ham.csv`** (`48` gün × `45` sütun)
   - `tarih`, `date_key`: Aktif gün (`YYYY-MM-DD` ve `YYYYMMDD`).
   - `toplam_tweet`: Temiz kümedeki (`df_prep`) o güne ait tweet sayısı.
   - `atanmis_tweet`: Konu atanmış (`topic_id != -1`) tweet sayısı.
   - `atanamadi_neg1_oran`: `topic_id = -1` (boş konu belgesi) oranı (`(toplam - atanmis) / toplam`).
   - `soft_k0..soft_k19`: **`topic_id != -1` paydasıyla** satır-normalize NMF k=20 konu ağırlıklarının günlük ortalaması (yumuşak pay, satır toplamı `1.0`).
   - `argmax_k0..argmax_k19`: **`topic_id != -1` paydasıyla** sert `argmax` payları (satır toplamı `1.0`).

2. **`gunluk_konu_serisi_saat_std.csv`** (`48` gün × `47` sütun)
   - Ek sütunlar: `aktif_saat_sayisi` (`1..24`), `saat_std_uygulandi` (`1` veya `0`).
   - **Yöntem:** Referans saat profili $q_h^{{\\\\text{{ref}}}}$, veri kümesinde `24/24` PDT saat kapsamına sahip **`{len(tam24_gunler)}` tam günün** (`{', '.join(tam24_gunler)}`) saat dağılımlarının ortalamasıdır. `aktif_saat_sayisi >= 6` olan günlerde her saatin ortalaması bu referans profile göre yeniden ağırlıklandırılır.
   - **Neden `< 6` saat olan günlerde `NaN` bırakıldı?** `aktif_saat_sayisi < 6` olan `{int((dim_date['aktif_saat_sayisi'] < 6).sum())}` günde günün `<%25`'i gözlenmiştir; `1–5` saatten tam 24 saatlik gün profiline kestirim yapmak aşırı örnekleme varyansı ve saatlik yanlılık üreteceğinden bu günlerin konu payları kasıtlı olarak **`NaN`** bırakılmıştır.

3. **`dim_date.csv`** (`48` gün × `14` sütun)
   - `aktif_saat_sayisi`: O gün en az 1 tweet gözlenen PDT saat sayısı (`0–23`).
   - `kismi_gun_bayragi`: `aktif_saat_sayisi <= 12` ise `1`, aksi hâlde `0`.
   - `kucuk_gun_bayragi`: `toplam_tweet < 1000` ise `1` (`23, 25, 27 Mayıs` — hepsinde `aktif_saat_sayisi = 1`).
   - `blok_17_25_bayragi`: `17–25 Haziran 2009` dönemi için `1`.
   - `olay_gunu_bayragi`, `olay_adi`: Dondurulmuş takvim olay günleri.

## Kritik Veri Kalitesi ve Artefakt Uyarıları
- **`17–25 Haziran` Rejim Kayması:** Bu `9` günlük blok **`%100 olumsuz (y=0)`** etiketlidir ve bir veri toplama artefaktıdır; anomali dedektöründe olası kırılma tespit edildiğinde veri toplama artefaktı olarak etiketlenmelidir (`blok_17_25_bayragi == 1`).
- **Saat Kapsamı Kısıtı:** Birçok günde veri toplama tüm 24 saati kapsamaz (`kismi_gun_bayragi == 1`, toplam `{int(dim_date['kismi_gun_bayragi'].sum())}/48` gün). Haftanın günü etkisi arındırması sonrası hem `ham` hem `saat_std` serileri üzerinde hassasiyet kontrolü yapılması önerilir.
- **Üretim Kaynağı:** Tüm değerler `01_veri_hazirlik_adim1-3.ipynb` (`213.496` temiz tweet) ve `02_konu_modelleme_adim5.ipynb` (`NMF k=20`, `topic_50k` eğitimli, `Genişletilmiş Twitter` durak listesi, `.transform` ile) çıktılarından türetilmiştir.
\"\"\"
with open(os.path.join(ANOM_DIR, 'README_anomali_girdi.md'), 'w', encoding='utf-8') as f_anom:
    f_anom.write(readme_anom)

print(f'\\nAnomali girdi dosyaları kaydedildi ({ANOM_DIR}/):')
print(f'  24/24 referans gün sayısı: {len(tam24_gunler)} | <6 saat (NaN bırakılan gün): {int((df_anom_std["saat_std_uygulandi"] == 0).sum())}/48 | <=12 saat (kismi_gun): {int(dim_date["kismi_gun_bayragi"].sum())}/48')

# OLAP PIVOT TABLOLARI (Defter Çıktısı)
fact_m = fact_tweet.merge(dim_date[['date_key', 'tarih', 'hafta', 'olay_adi']], on='date_key', how='left')
fact_at = fact_m[fact_m['topic_id'] != -1].copy()

hafta_sirali = sorted(fact_at['hafta'].unique().tolist())
odak_konular = [3, 15, 12, 16, 10, 4]
kh_rows = []
for h_no in hafta_sirali:
    m_h = (df_atanmis['hafta'].values == h_no)
    sat = {'hafta': h_no, 'atanmis_tweet': int(m_h.sum())}
    for k_no in odak_konular:
        sat[f'k{k_no}_soft%'] = round(100.0 * float(W_at_norm[m_h, k_no].mean()), 2)
        sat[f'k{k_no}_argmax%'] = round(100.0 * float((am_at[m_h] == k_no).mean()), 2)
    kh_rows.append(sat)
print('\\n=== OLAP PİVOT 1: KONU x HAFTA (Yumuşak ve Argmax %, Seçili Konular) ===')
print(pd.DataFrame(kh_rows).to_string(index=False))

rollup_hafta = fact_m.groupby('hafta').agg(
    toplam_tweet=('tweet_sk', 'size'),
    atanmis_tweet=('topic_id', lambda s: int((s != -1).sum())),
    atanamadi_pct=('topic_id', lambda s: round(100.0 * (s == -1).mean(), 2)),
    belirgin_pct=('belirgin', lambda s: round(100.0 * s.mean(), 2)),
    olumlu_pct=('y', lambda s: round(100.0 * s.mean(), 2)),
    konu3_argmax_pct=('topic_id', lambda s: round(100.0 * (s[s != -1] == 3).mean(), 2)),
    konu15_argmax_pct=('topic_id', lambda s: round(100.0 * (s[s != -1] == 15).mean(), 2)),
).reset_index()
print('\\n=== OLAP PİVOT 2: ROLL-UP (Gün -> Hafta Özeti) ===')
print(rollup_hafta.to_string(index=False))

w19_gunler = fact_at[fact_at['hafta'] == 19].groupby(['hafta', 'tarih']).agg(
    atanmis_tweet=('tweet_sk', 'size'),
    konu3_argmax_pct=('topic_id', lambda s: round(100.0 * (s == 3).mean(), 2)),
    konu15_argmax_pct=('topic_id', lambda s: round(100.0 * (s == 15).mean(), 2)),
).reset_index()
may10_saat = fact_at[fact_at['tarih'] == '2009-05-10'].copy()
may10_saat['saat_dilimi'] = pd.cut(may10_saat['saat'], bins=[-1, 5, 11, 17, 23], labels=['00-05', '06-11', '12-17', '18-23'])
may10_dd = may10_saat.groupby('saat_dilimi', observed=True).agg(
    atanmis_tweet=('tweet_sk', 'size'),
    konu3_argmax_pct=('topic_id', lambda s: round(100.0 * (s == 3).mean(), 2)),
    konu15_argmax_pct=('topic_id', lambda s: round(100.0 * (s == 15).mean(), 2)),
).reset_index()
print('\\n=== OLAP PİVOT 3: DRILL-DOWN (Hafta 19 Günleri -> 10 Mayıs Saat Dilimleri) ===')
print(w19_gunler.to_string(index=False))
print('\\n10 Mayıs (2009-05-10) Saat Dilimi Kırılımı:')
print(may10_dd.to_string(index=False))

slice_rows = []
for k_no in range(20):
    m_k = (fact_at['topic_id'] == k_no)
    m_y0 = (fact_at['y'] == 0)
    m_y1 = (fact_at['y'] == 1)
    m_bel = (fact_at['belirgin'] == 1)
    slice_rows.append({
        'topic_id': k_no,
        'kararlilik': kar_map.loc[k_no, 'etiket'],
        'tum_argmax_pct': round(100.0 * float(m_k.mean()), 2),
        'olumsuz_y0_pct': round(100.0 * float((fact_at.loc[m_y0, 'topic_id'] == k_no).mean()), 2),
        'olumlu_y1_pct': round(100.0 * float((fact_at.loc[m_y1, 'topic_id'] == k_no).mean()), 2),
        'yalniz_belirgin_pct': round(100.0 * float((fact_at.loc[m_bel, 'topic_id'] == k_no).mean()), 2),
    })
print('\\n=== OLAP PİVOT 4 & 5: DUYGU SLICE (y=0 vs y=1) VE YALNIZCA BELİRGİN (w_max >= 0.50) ===')
print(pd.DataFrame(slice_rows).to_string(index=False))
"""
)

md("""
### Power BI DAX Ölçüleri ve 5 Sayfalık Rapor Tasarım Tarifi (`aktif_saat_sayisi` & `kismi_gun_bayragi` Dahil)

**Temel DAX Ölçüleri:**
```dax
Tweet Sayısı = COUNTROWS(fact_tweet)

Konu Atanmış Tweet = CALCULATE(COUNTROWS(fact_tweet), fact_tweet[topic_id] <> -1)

Günlük Konu Payı (%) =
DIVIDE(
    CALCULATE(COUNTROWS(fact_tweet), fact_tweet[topic_id] <> -1),
    CALCULATE(COUNTROWS(fact_tweet), REMOVEFILTERS(dim_topic), fact_tweet[topic_id] <> -1),
    0
)

Konu Atanamadı (-1) Oranı (%) =
DIVIDE(
    CALCULATE(COUNTROWS(fact_tweet), fact_tweet[topic_id] = -1),
    [Tweet Sayısı],
    0
)

Olay Günü / Komşu Ortalaması Oranı =
VAR SeciliTarih = SELECTEDVALUE(dim_date[tarih])
VAR OlayPayi = [Günlük Konu Payı (%)]
VAR KomsuOrt =
    AVERAGEX(
        FILTER(
            ALL(dim_date),
            ABS(DATEDIFF(dim_date[tarih], SeciliTarih, DAY)) <= 7
                && dim_date[tarih] <> SeciliTarih
                && dim_date[kucuk_gun_bayragi] = 0
        ),
        [Günlük Konu Payı (%)]
    )
RETURN DIVIDE(OlayPayi, KomsuOrt, BLANK())

Tam Saatlik Günler Konu Payı (%) =
CALCULATE([Günlük Konu Payı (%)], dim_date[kismi_gun_bayragi] = 0)
```

**5 Sayfalık Rapor Tasarım Tarifi (`.pbix`):**
1. **Sayfa 1 — Yönetici Özeti ve Veri Kapsamı:** KPI kartları (`213.496` temiz tweet, `48` aktif gün, `%-1` oranı, `kismi_gun_bayragi = 0` tam gün sayısı), günlük hacim ve `17–25 Haz` artefaktı.
2. **Sayfa 2 — Konu Kayması Zaman Serisi:** `dim_topic[gecici_etiket]` dilimleyicili haftalık/günlük konu payı çizgi grafiği + **`dim_date[kismi_gun_bayragi]`** ("Kısmi Günleri Gizle") ve `belirgin = 1` anahtarı + `-1` oranı alt grafiği.
3. **Sayfa 3 — Dondurulmuş Olay Eşleştirmesi:** `Konu 3`, `Konu 15` ve olay günü/komşu oran kartları; `Anneler Günü (10 May)` ve `Babalar Günü (21 Haz, %100 olumsuz blok)` drill-down (`hafta → gün → saat`) matrisi.
4. **Sayfa 4 — Duygu Kırılımı (Slice) ve `17–25 Haz` Artefaktı:** `dim_sentiment` kırılımında konu payları, `6 Nis–15 Haz` vs `16 Haz` vs `17–25 Haz` karşılaştırması.
5. **Sayfa 5 — Veri Kalitesi, Saat Kapsamı ve Sınırlılıklar:** `dim_date[aktif_saat_sayisi]` çubuk grafiği (`<= 12` saatlik kısmi günler `kismi_gun_bayragi = 1` vurgulu), `<1000` gün uyarısı ve `kararlı / kararsız` konu kararlılık matrisi.
""")

# ==============================================================================
# STEP 7: CLUSTERING (cluster_15k.csv)
# ==============================================================================
md("""
---
## Adım 7 · Kümeleme Analizi (`cluster_15k.csv`, `14.981` Tweet)
`cluster_15k.csv` alt örneği (`14.981` satır) üzerinde:
1. Aynı `Genişletilmiş Twitter` TF-IDF sözlüğü (`tf_tw`, `2.980` terim) ile dönüşüm (`TF-IDF satır toplamı > 0` olan `14.372` geçerli nokta alınır). **Dışarıda kalan `609` tweet'in (`%4,07`) dökümü:** `43` tweet harf temizliği (`text_topic`) sonrası tamamen boş kalmıştır (yalnız URL/`@bahsetme`/rakam/noktalama); `566` tweet'te ise `Genişletilmiş Twitter` durak listesi + `min_df=10, max_df=0.50` sözlüğüne düşen tek bir terim kalmadığından TF-IDF satır toplamı `0` olmuştur (sıfır vektörde L2 normalizasyonu ve NMF konu ataması tanımsızdır).
2. **`TruncatedSVD(n_components=100, random_state=42)` + L2 `Normalizer`** indirgeme.
3. **k-ortalamalar (`KMeans`):** `k = 4, 6, 8, 10, 15, 20` için dirsek (inertia) ve siluet skoru (`sample_size=5000, random_state=42`).
4. **Hiyerarşik kümeleme (`AgglomerativeClustering`, `linkage='ward'`):** Sabit tohumla (`SEED=42`) seçilen **`5.000` satırlık alt örnek** üzerinde aynı `k` değerleri.
5. **Sabit kural ile seçilen `k`** (`KMeans` siluetini maksimize eden `k`) için iki yöntemin birbiriyle ve `NMF k=20` konu atamasıyla **`ARI` / `NMI`** uyumu; her küme için **üst-15 TF-IDF kelimesi** *(tweet metni gösterilmez)*.
   - **Tablodaki `baskin_nmf_uyum_pct` ("Uyum %") Tanımı:** `P(NMF_konu = baskin_nmf | KMeans_küme = c_i)` olarak hesaplanır — yani **küme içindeki tweet'lerin yüzde kaçının o kümedeki en sık (mod) NMF konusuna ait olduğu** (`küme içi baskın NMF konusu saflık oranı`), tersi (`NMF konusu içindeki küme oranı`) **değildir.**
""")

code(
    "cluster_15k.csv üzerinde TF-IDF + SVD(100) + Normalize kurar; KMeans ve Ward (5.000 alt örnek) için k=4..20 dirsek/siluet, ARI/NMI ve üst-15 küme kelimelerini hesaplayıp sonuclar/ altına kaydeder.",
    """
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score

df_cl_raw = pd.read_csv(os.path.join(PROC_DIR, 'cluster_15k.csv'), keep_default_na=False)
df_cl_raw['text_topic'] = (
    df_cl_raw['text'].astype(str)
    .map(html.unescape)
    .str.replace(r'https?://\\S+|www\\.\\S+', ' ', regex=True)
    .str.replace(r'@\\w+', ' ', regex=True)
    .str.lower()
    .str.replace(r'[^a-z\\s]', ' ', regex=True)
    .str.replace(r'\\s+', ' ', regex=True)
    .str.strip()
)
n_cl_ham = len(df_cl_raw)
df_cl_nonempty_txt = df_cl_raw[df_cl_raw['text_topic'] != ''].copy().reset_index(drop=True)
n_cl_txt = len(df_cl_nonempty_txt)

X_cl_tf_all = tf_tw.transform(df_cl_nonempty_txt['text_topic'])
valid_cl_mask = (X_cl_tf_all.sum(axis=1).A1 > 0)
X_cl_tf = X_cl_tf_all[valid_cl_mask]
df_cl = df_cl_nonempty_txt[valid_cl_mask].copy().reset_index(drop=True)
n_cl_valid = X_cl_tf.shape[0]

# NMF k=20 konu ataması (karşılaştırma için)
W_cl_nmf = nmf_final.transform(X_cl_tf)
nmf_cl_topics = np.argmax(W_cl_nmf, axis=1)

# TruncatedSVD(100) + L2 Normalizer
svd_100 = TruncatedSVD(n_components=100, random_state=RANDOM_STATE)
X_cl_svd_raw = svd_100.fit_transform(X_cl_tf)
expl_var_100 = float(svd_100.explained_variance_ratio_.sum())
X_cl_svd = Normalizer(copy=False).fit_transform(X_cl_svd_raw)

# Ward için sabit tohumla 5.000 noktalık alt örnek
rng_cl = np.random.RandomState(RANDOM_STATE)
idx_5k = np.sort(rng_cl.choice(n_cl_valid, size=5000, replace=False))
X_cl_5k = X_cl_svd[idx_5k]

print(f'Kümeleme nokta sayıları: ham cluster_15k={n_cl_ham:,} -> harf temizliği={n_cl_txt:,} (elenen boş={n_cl_ham - n_cl_txt:,}) -> aynı sözlükte (TF-IDF > 0) KMeans noktası={n_cl_valid:,} (sözlük dışı sıfır vektör={n_cl_txt - n_cl_valid:,}) | Toplam dışarıda kalan={n_cl_ham - n_cl_valid:,} | Ward alt örneği={len(idx_5k):,}')
print('Uyum % tanımı: baskin_nmf_uyum_pct = küme içindeki tweetlerin o kümenin mod NMF konusuna atanma oranı P(NMF=mod | Küme), tersi değildir.')
print(f'TruncatedSVD (100 bileşen) açıklanan toplam varyans oranı: {expl_var_100:.2%}')

k_cl_list = [4, 6, 8, 10, 15, 20]
cl_metrik_rows = []
km_labels_map = {}
ward_labels_map = {}

for k_c in k_cl_list:
    km = KMeans(n_clusters=k_c, random_state=RANDOM_STATE, n_init=10)
    lbl_km = km.fit_predict(X_cl_svd)
    sil_km = silhouette_score(X_cl_svd, lbl_km, sample_size=5000, random_state=RANDOM_STATE)
    km_labels_map[k_c] = lbl_km

    ward = AgglomerativeClustering(n_clusters=k_c, linkage='ward')
    lbl_w = ward.fit_predict(X_cl_5k)
    sil_w = silhouette_score(X_cl_5k, lbl_w)
    ward_labels_map[k_c] = lbl_w

    # Ward için küme içi kareler toplamı (inertia benzeri)
    w_ss = 0.0
    for c_i in range(k_c):
        pts = X_cl_5k[lbl_w == c_i]
        ctr = pts.mean(axis=0)
        w_ss += float(np.sum((pts - ctr) ** 2))

    ari_kw = adjusted_rand_score(lbl_km[idx_5k], lbl_w)
    nmi_kw = normalized_mutual_info_score(lbl_km[idx_5k], lbl_w)

    cl_metrik_rows.append({
        'k': k_c,
        'kmeans_nokta': n_cl_valid,
        'kmeans_inertia': round(float(km.inertia_), 1),
        'kmeans_siluet_5k': round(float(sil_km), 4),
        'ward_nokta': len(idx_5k),
        'ward_ic_ss': round(w_ss, 1),
        'ward_siluet': round(float(sil_w), 4),
        'ari_kmeans_ward_5k': round(float(ari_kw), 4),
        'nmi_kmeans_ward_5k': round(float(nmi_kw), 4),
    })

df_cl_metrik = pd.DataFrame(cl_metrik_rows)
df_cl_metrik.to_csv(os.path.join(OUT_DIR, 'adim7_kumeleme_metrikler.csv'), index=False)

print('\\n=== ADIM 7 · K-ORTALAMALAR VE HİYERARŞİK (WARD) KARŞILAŞTIRMASI ===')
print(df_cl_metrik.to_string(index=False))

# Sabit kural: KMeans siluetini (sample_size=5000) maksimize eden k seçilir
k_secilen = int(df_cl_metrik.loc[df_cl_metrik['kmeans_siluet_5k'].idxmax(), 'k'])
lbl_km_best = km_labels_map[k_secilen]
lbl_w_best = ward_labels_map[k_secilen]
best_sil_km = float(df_cl_metrik.loc[df_cl_metrik['k'] == k_secilen, 'kmeans_siluet_5k'].iloc[0])
best_sil_w = float(df_cl_metrik.loc[df_cl_metrik['k'] == k_secilen, 'ward_siluet'].iloc[0])

ari_km_nmf = adjusted_rand_score(lbl_km_best, nmf_cl_topics)
nmi_km_nmf = normalized_mutual_info_score(lbl_km_best, nmf_cl_topics)
ari_w_nmf = adjusted_rand_score(lbl_w_best, nmf_cl_topics[idx_5k])
nmi_w_nmf = normalized_mutual_info_score(lbl_w_best, nmf_cl_topics[idx_5k])
ari_km_w = adjusted_rand_score(lbl_km_best[idx_5k], lbl_w_best)
nmi_km_w = normalized_mutual_info_score(lbl_km_best[idx_5k], lbl_w_best)

print(f'\\nSeçilen k (maks KMeans siluet kuralı): k = {k_secilen}')
print(f'Siluet değerlendirmesi: KMeans={best_sil_km:.4f} (n={n_cl_valid:,}, sample=5.000), Ward={best_sil_w:.4f} (n=5.000).')
if best_sil_km < 0.25:
    print('Not: Kısa tweet metinlerinin seyrek ve yüksek boyutlu TF-IDF/SVD uzayında kümeler iç içe geçtiği için siluet değerleri düşüktür (< 0.25).')
print(f'Uyum (k={k_secilen}):')
print(f'  KMeans vs Ward (5.000 ortak alt örnek) : ARI={ari_km_w:.4f} | NMI={nmi_km_w:.4f}')
print(f'  KMeans vs NMF k=20 ({n_cl_valid:,} nokta)     : ARI={ari_km_nmf:.4f} | NMI={nmi_km_nmf:.4f}')
print(f'  Ward vs NMF k=20 (5.000 alt örnek)     : ARI={ari_w_nmf:.4f} | NMI={nmi_w_nmf:.4f}')

# Seçilen k için her kümenin üst-15 kelimesi (TF-IDF küme merkezi, tweet metni YOK)
ust15_cl_rows = []
for c_i in range(k_secilen):
    c_mask = (lbl_km_best == c_i)
    n_ci = int(c_mask.sum())
    mean_tfidf = np.asarray(X_cl_tf[c_mask].mean(axis=0)).ravel()
    top15_w = ', '.join(vocab_tw[np.argsort(mean_tfidf)[::-1][:15]])
    baskin_nmf = int(pd.Series(nmf_cl_topics[c_mask]).mode().iloc[0])
    baskin_nmf_oran = float((nmf_cl_topics[c_mask] == baskin_nmf).mean())
    ust15_cl_rows.append({
        'kume_no': c_i,
        'tweet_sayisi': n_ci,
        'pay_pct': round(100.0 * n_ci / n_cl_valid, 2),
        'baskin_nmf_konu': baskin_nmf,
        'baskin_nmf_uyum_pct': round(100.0 * baskin_nmf_oran, 1),
        'ust_15_kelime': top15_w,
    })
df_cl_ust15 = pd.DataFrame(ust15_cl_rows)
df_cl_ust15.to_csv(os.path.join(OUT_DIR, 'adim7_kumeleme_ust15.csv'), index=False)
print(f'\\n=== SEÇİLEN KÜMELEME (KMeans k={k_secilen}) ÜST-15 KELİMELERİ (Tweet Metni Gösterilmez) ===')
print(df_cl_ust15.to_string(index=False))

# Dirsek ve siluet grafiği
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
ax = axes[0]
ax.plot(df_cl_metrik['k'], df_cl_metrik['kmeans_inertia'], 'o-', color='#1f77b4', label=f'KMeans Inertia (n={n_cl_valid:,})')
ax.set_title('Adım 7 · K-Ortalamalar Dirsek Eğrisi (SVD-100 Normalize)')
ax.set_xlabel('Küme Sayısı (k)')
ax.set_ylabel('Inertia (Küme İçi Kareler Toplamı)')
ax.set_xticks(k_cl_list)
ax.legend()

ax = axes[1]
ax.plot(df_cl_metrik['k'], df_cl_metrik['kmeans_siluet_5k'], 'o-', color='#2ca02c', label='KMeans Siluet (sample=5.000)')
ax.plot(df_cl_metrik['k'], df_cl_metrik['ward_siluet'], 's--', color='#ff7f0e', label='Ward Hiyerarşik Siluet (n=5.000)')
ax.axvline(k_secilen, color='#d62728', linestyle=':', label=f'Seçilen k = {k_secilen}')
ax.set_title('Adım 7 · Siluet Skorları (KMeans vs Ward)')
ax.set_xlabel('Küme Sayısı (k)')
ax.set_ylabel('Siluet Skoru')
ax.set_xticks(k_cl_list)
ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'adim7_kumeleme_dirsek_siluet.png'), dpi=150)
plt.show()
"""
)

md("""
---
### KARAR (Adım 4 OLAP, Adım 5 Tamamlama ve Adım 7 Kümeleme):
İsimlendirme tamamlandı (uzlaşılan: 14/20 isimlendirilebilir).
""")

md("""
---
## Adım 9 · Etik ve Mahremiyet Değerlendirmesi *(Revize — İfade ve Gerekçeler Gözden Geçirilecek)*
- **Kullanıcı adlarını dışarıda bıraktık:** Biz tüm analiz tablolarından, OLAP yıldız şemasından ve defter çıktılarından kullanıcı adlarını çıkarıp yalnızca anonim `user_gid` kullandık, çünkü kamuya açık veri olsa bile kişi bazlı analiz mahremiyet sorunudur.
- **Kimler zarar görebilir (otomatik etiket ve yanlılık):** Biz otomatik emoticon etiketi ile ironi ve lehçe kullanımı nedeniyle belirli kullanıcı gruplarının duygusunun sistematik olarak yanlış okunabileceğini ve zarar görebileceğini not ettik, ancak veride demografik bilgi olmadığı için hata farklarını gruplara göre ölçemedik (`[BEKLİYOR: sınıflandırma ve değerlendirme sonuçları]`).
- **Açık rıza ve silinen tweet riski:** Biz veri kümesinin büyük olasılıkla kullanıcıların açık rızası olmadan toplandığını ve platformdan silinen tweet'lerin hâlâ veri kümesinde bulunabileceğini not ettik, çünkü veri toplama koşullarının bir kaynaktan doğrulanması gerekir.
- **Yeniden kimliklendirme ve ekip içi paylaşım:** Biz defter çıktılarında ve repoda ham veya temsilî tweet metni göstermedik; ancak konu isimlendirmesi için bahsetme ve URL'leri temizlenmiş temsilî tweet içeren yerel dosyaların yalnızca ekip içinde paylaşıldığını ve repo dışında tutulduğunu belirtiyoruz, çünkü tweet metni arama yoluyla yazarına ulaştırabilir.
- **Gözetim aracına dönüşme riskini azalttık:** Biz konu × zaman izlemesini yalnızca günlük toplulaştırılmış serilerle kurup OLAP `fact_tweet` tablosunda (`213.496` satır) `user_gid` ve metne yer vermeyerek kişi bazlı gözetim riskini azalttık ama tamamen ortadan kaldırmadık, çünkü aynı yöntem kullanıcı kimliğiyle birleştirilirse kişi veya grup izleme aracına dönüşebilir.
- **Yapay zekâ kullanım beyanı:** Biz kod üretiminde yapay zekâ aracı kullanıldığını beyan ettik (`[BEKLİYOR: ekip arkadaşınızın yapay zekâ cevabı]`); ayrıntılı beyan raporun sonundaki ilgili bölümde yer alacaktır.
""")

md("""
---
## Adım 10 · "Neye Güvenmiyorum" *(Revize — Sunumda İlk 5 Madde Önceliklidir)*
1. **Otomatik etiket tavanı:** Biz model başarısının gerçek insan duygusunu eksiksiz yansıttığına güvenmiyoruz, çünkü etiketler emoticon kuralıyla otomatik üretilmiştir ve başarının bir kısmı yapay olabilir (`[BEKLİYOR: sınıflandırma ve değerlendirme sonuçları]`).
2. **Olay eşleşmesi ile isimlendirme çelişkisi:** Biz `k = 20` konularının takvim olaylarıyla tematik olarak örtüştüğünü iddia etmeye güvenmiyoruz, çünkü iki tanımda da tam eşleşen tek konu olan Konu `3` "bulgu değildir" sınıfındadır, Konu `15` ise yalnızca yumuşak tanımda eşleşmiş olup uzlaşılan adı ("Mutluluk ve iyi hissetme") olayla ilişkili değildir; konu düzeyinde adlandırılmış ve olaya özgül konu bulunamamıştır (`[BEKLİYOR: k = 50 kararı]`).
3. **Olay eşleşmelerinin terime bağlı olması:** Biz konu düzeyindeki olay eşleşmelerinin olay terimlerinden bağımsız bir tematik kayma olduğuna güvenmiyoruz, çünkü olay terimli tweet'ler çıkarıldığında oranlar `0,97x–1,08x`'e (`Babalar Günü × Konu 15` keşif satırında `1,10x–1,29x`) düşmüş ve hiçbirinde güven aralığı koşulu sağlanmamıştır (`[BEKLİYOR: k = 50 kararı]`).
4. **Son 9 gündeki tek sınıflı rejim kayması:** Biz `17–25 Haziran` blokundaki (`44.908` temiz tweet) konu–duygu örüntülerine güvenmiyoruz, çünkü son `9` günün `%100`'ü olumsuz etiketlidir ve bu büyük olasılıkla bir toplama artefaktıdır (nedeni doğrulanmadı); konu–duygu ilişkisi yalnızca ilk dönemde yorumlanabilir (`[BEKLİYOR: anomali tespiti sonuçları]`).
5. **Zaman boşlukları ve kısmi saat kapsamı:** Biz günlük payların her gün için aynı kesinlikte olduğuna güvenmiyoruz, çünkü `81` günlük takvimde yalnızca `48` aktif gün vardır (`33` gün eksiktir), `27/48` gün kısmi saat kapsamlıdır (`<= 12` saat), `15` gün `< 6` saat ve yalnızca `9` gün `24/24` saat kapsamlıdır.
6. **Konu isimlendirmesinin öznelliği ve şans düzeyinde uyum:** Biz konu isimlendirmesinin nesnel ve tekrarlanabilir olduğuna güvenmiyoruz, çünkü bağımsız kategori uyumu `4` kategoride `%10` (`κ = -0,20`), `3` grupta `%50` (`κ = -0,03`) ile şansı aşmamıştır; isim uyumu `8` tam / `8` kısmi / `3` uymuyor / `1` karşılaştırılamaz, uzlaşılan isimlendirilebilir oran `%70`'tir (`14/20`) ve ayrışmanın bir kısmı betimleyici/yorumlayıcı tarz farkından kaynaklanmaktadır (`[BEKLİYOR: ekip arkadaşınızın yapay zekâ cevabı]`).
7. **Kararlılık, çeşitlilik ve yorumlanabilirlik sınırları:** Biz kararlılık ve model metriklerinin tüm konuların anlamlı ve ayrışık olduğunu gösterdiğine güvenmiyoruz, çünkü LDA tohumlar arası kararsızdır (`≈ 0,10`), NMF `k = 20` çeşitliliği düşüktür (`0,61`), Konu `18` (`0,23`) ve `19` (`0,43`) isimlendirildiği hâlde kararsızdır; öte yandan `3`, `6`, `7`, `8` ve `17` numaralı konular kararlı (`0,67–0,84`) olduğu hâlde isimlendirilememiştir (kararlılık yorumlanabilirlik göstermez).
8. **Sert `argmax` atamasının zayıflığı:** Biz sert `argmax` atamasına güvenmiyoruz, çünkü tweet'lerin yalnızca `≈ %43`'ünde (`%42,87`) baskın konu ağırlığı `>= 0,5`'tir (`medyan 0,40`); OLAP'taki tek konu ataması bu yüzden belirsizdir.
9. **Hacmi yetersiz olaylar:** Biz BGT, İran ve NBA için konu düzeyinde eşleşme çıkmamasını etki yokluğu saymaya güvenmiyoruz, çünkü olay terimli tweet toplamı küçüktür (`BGT 148`, `İran 175`, `NBA 324`; BGT olay gününde `57`, İran günlerinde günde `5–18`, NBA günlerinde `4–32` ve `14 Haziran`'da `69` tweet), bu da etkinin olmadığını değil ölçüm gücünün yetersizliğini gösterir.
10. **Keşif tablosunda çoklu test, bağımsızlık varsayımı ve saat kapsamı:** Biz keşif tablosunun pozitif satırlarına güvenmiyoruz, çünkü `217` testin ham eşikte tesadüfen `≈ 10,85` eşleşmesi beklenir ve bootstrap tweet'leri bağımsız sayar (hashtag veya aynı kişinin tekrarları `p` değerlerini iyimser kılabilir); Holm'u iki tanımda geçen dört satırın üçü saat kapsamı yüzünden yorumlanamaz (`4 Haziran` Konu `12`; `14 Haziran` Konu `1` ve `17`), biri (`15 Haziran` Konu `4`) olayla ilişkisizdir; yalnızca bir tanımda geçen beş satır (ör. `21 Haziran × Konu 15`) önceden kaydedilmemiş keşiftir.
11. **Haftalık eğilimin dar kapsamı:** Biz haftalık eğilimlerin genel bir dönem trendini kanıtladığına güvenmiyoruz, çünkü hesap yalnızca `7` hafta (`16` tam gün) üzerinde kaba bootstrap güven aralığına dayanmaktadır ve büyüklükler sınırlıdır (yumuşak payda `≈ 0,07–0,11`, `argmax` payında `≈ 0,06–0,21` puan/hafta; azalan konulardan hiçbirinde güven aralığı anlamlı değildir).
12. **Kümeleme ayrışmasının zayıflığı:** Biz kümelemenin ayrık tweet segmentleri bulduğuna güvenmiyoruz, çünkü siluet çok düşüktür (`0,03–0,10`), yöntemler uyuşmamaktadır (`ARI 0,16`) ve seçilen `k = 20` denenen ızgara sınırındadır.
13. **Tarihsel genelleme, bot kalıntısı ve kodlama/kısa metin sınırı:** Biz verinin bugünü ya da tüm platformu temsil ettiğine güvenmiyoruz, çünkü örneklem 2009 İngilizce ABD ağırlıklıdır, kullanıcı başına `5` tweet sınırına (`1.581.466 → 1.206.385`) rağmen bot hesaplar tamamen elenmemiştir, veride kodlama kusurları (`iï¿½m` vb.) vardır ve kısa tweet'lerde sıfır vektör nedeniyle `7.898` belge konu modelinde, `609` tweet kümelemede dışarıda kalmıştır.
""")

nb['cells'] = cells
with open('02_konu_modelleme_adim5.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print('Defter 02 oluşturuldu: 02_konu_modelleme_adim5.ipynb')
