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
### KARAR: Final Model Seçimi ve İsimlendirme Beklentisi
1. **Final Model Seçimi (`NMF k=20` vs `NMF k=30` vs `LDA k=20/30`):** Konu bazlı `3×%80` kararlılık tablolarına ve `yerel_kullanim/` altındaki isimlendirme CSV'lerine göre grup kararı beklenmektedir.
2. **Bağımsız İsimlendirme & Beklenen Olay:** `İsim A`, `İsim B`, uyum yüzdesi ve her olay için `beklenen konu` iletildiğinde final `konu × zaman` serisi, olay eşleştirmesi ve Adım 4 OLAP çalıştırılacaktır.

### GEREKÇE:
*(Grup kararları ve bağımsız isimlendirmeler iletildikten sonra kesinleştirilecektir.)*
""")

nb['cells'] = cells
with open('02_konu_modelleme_adim5.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print('Defter 02 oluşturuldu: 02_konu_modelleme_adim5.ipynb')
