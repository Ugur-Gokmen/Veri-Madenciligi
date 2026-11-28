import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(note, src):
    cells.append(nbf.v4.new_markdown_cell(f"**Ne yapıyor / Neden?** {note.strip()}"))
    cells.append(nbf.v4.new_code_cell(src.strip()))


# ==============================================================================
# TITLE & COLAB ENVIRONMENT
# ==============================================================================
md("""
# BSM 429 Veri Madenciliği · Defter 01: Veri Hazırlığı (Adım 1–3, Dondurulmuş)
**Proje:** g · Trend analizi ve konu modelleme | **Varyant:** g1 — *Konu kayması*  
**Veri Kümesi:** Sentiment140 (`training.1600000.processed.noemoticon.csv` veya `archive.zip`)  
**Ortam:** Google Colab / Python 3 · `SEED = 42` (`random_state = 42`)

> **Kapsam ve Sorumluluk:** Bu defter **Adım 1, Adım 2, Örnekleme ve Adım 3 (Ön İşleme, Bölmeler, Bayrak Sütunları ve Sızıntı Önlemi)** adımlarını içerir ve `data_processed/` altındaki ara CSV dosyaları ile `sonuclar/` altındaki Adım 2–3 görsellerini üretir. Sonraki defterler (`02` konu modelleme, `03` sınıflandırma) bu çıktıları salt okunur kullanır.  
> **Gizlilik:** Ham `user` sütunu bu defterde alfabetik sıralamaya dayalı anonim **`user_gid`** tamsayı kimliğine dönüştürülüp tamamen düşürülür; çıktılarda ve görsellerde **kullanıcı adı veya tweet metni gösterilmez.**
""")

code(
    "Bağımsız yapılandırma hücresi: Google Colab/Drive yolu, rastgelelik tohumu (SEED=42), kütüphane sürümlerinin yazdırılması ve çıktı klasörlerinin (sonuclar/, data_processed/, yerel_kullanim/) oluşturulması.",
    """
import os
import sys
import re
import html
import zipfile
import warnings
import numpy as np
import pandas as pd
import scipy
import sklearn
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
from sklearn.model_selection import GroupShuffleSplit, GroupKFold

warnings.filterwarnings('ignore', category=FutureWarning)

# --- COLAB / YEREL YOL YAPILANDIRMASI ---
# Google Colab'da Drive kullanacaksanız aşağıdaki iki satırın yorumunu kaldırın:
# from google.colab import drive
# drive.mount('/content/drive')

BASE_DIR = '.'  # Örn. Colab Drive için: '/content/drive/MyDrive/BSM429_Proje'
DATA_CSV = os.path.join(BASE_DIR, 'training.1600000.processed.noemoticon.csv')
DATA_ZIP = os.path.join(BASE_DIR, 'archive.zip')
DATA_DIR_CSV = os.path.join(BASE_DIR, 'data', 'training.1600000.processed.noemoticon.csv')
DATA_DIR_ZIP = os.path.join(BASE_DIR, 'data', 'archive.zip')

OUT_DIR = os.path.join(BASE_DIR, 'sonuclar')
PROC_DIR = os.path.join(BASE_DIR, 'data_processed')
LOCAL_DIR = os.path.join(BASE_DIR, 'yerel_kullanim')

SEED = 42
RANDOM_STATE = SEED
np.random.seed(SEED)

pd.set_option('display.max_columns', 20)
pd.set_option('display.width', 140)
plt.rcParams['figure.dpi'] = 120
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(LOCAL_DIR, exist_ok=True)

print('Ortam hazır | BASE_DIR =', os.path.abspath(BASE_DIR), '| SEED =', SEED)
print(
    f'Sürümler -> Python: {sys.version.split()[0]} | '
    f'pandas: {pd.__version__} | numpy: {np.__version__} | '
    f'scikit-learn: {sklearn.__version__} | scipy: {scipy.__version__} | matplotlib: {matplotlib.__version__}'
)
"""
)

# ==============================================================================
# STEP 1
# ==============================================================================
md("""
---
## Adım 1 · İş Problemi ve Başarı Ölçütü (H1)

CRISP-DM sürecinin ilk aşaması gereği, veriye bakmadan önce verilecek kararı, sayısal başarı ölçütlerini ve somut kısıtları tanımlıyoruz.

### 1.1. İş Anlayışının Üç Sorusu
1. **Hangi karar verilecek?**  
   Bir marka veya kamu iletişim ekibi, sosyal medya akışında **hangi konuların belirli günlerde/haftalarda yükseldiğini** ve bu konuların **hangi duygu eğilimiyle** öne çıktığını izleyerek **haftalık içerik, kriz iletişimi ve önceliklendirme kararını** verecektir. Kararı iletişim yöneticisi verir; haftalık analiz raporu üzerinden uygulanır.
2. **Başarı neyle ölçülecek?**  
   - **İş ölçütü:** İncelenen dönemdeki konuların en az **%70'inin** insan tarafından anlamlı biçimde isimlendirilebilmesi ve zaman serisinde öne çıkan **en az 2 gerçek takvim olayının** konu sıçramalarıyla eşleşebilmesi.  
   - **Teknik ölçüt:** Konu modellemede tutarlılık (*coherence*), çeşitlilik ve tohum kararlılığı açısından en iyi `(yöntem, k, durak_listesi)` bileşiminin seçilmesi; duygu sınıflandırmasında ise örnekleme sonrası ölçülen **çoğunluk sınıfı taban çizgisinin (baseline)** üzerinde **Makro-F1** ve **ROC-AUC** elde edilmesi (yükselen olumsuz konuları kaçırmamak için olumsuz sınıf duyarlılığı öncelikli izlenir).
3. **Kısıtlar neler?**  
   - **Tarihsel ve dilsel kapsam:** Veri yalnızca **Nisan–Haziran 2009** dönemine ait **İngilizce** tweet'lerden oluşur; bugüne veya Türkçe'ye doğrudan genellenemez.  
   - **Zaman çizgisi boşlukları:** 6 Nisan–25 Haziran arasında yalnızca **48 farklı gün** vardır (33 gün eksiktir) ve günlük hacimler 169 ile 111.676 arasında değişir. Bu yüzden ham hacim değil **gün içi konu payı** kullanılır.  
   - **Otomatik etiket tavanı ve son günler rejim kayması:** Etiketler büyük olasılıkla emoticon'a dayalı otomatik kuralla üretilmiştir (`noemoticon`). Ayrıca **17–25 Haziran arası 9 gün %100 olumsuz** etiketlidir.  
   - **Etik ve mahremiyet (H13):** Kamuya açık veri olsa da kişi bazlı analiz yapılmaz; **kullanıcı adları defterde, görsellerde, CSV çıktılarında ve raporda asla gösterilmez.**  
   - **Donanım ve süre:** Google Colab bellek/süre sınırı nedeniyle güne göre tabakalı temsili alt örnekler kullanılır.

### 1.2. Dondurulmuş Olay Listesi (Ön Kayıt — Konu Sonuçlarına Bakmadan Önce)
- **Anneler Günü:** 10 Mayıs 2009 *(9–11 Mayıs verisi mevcut)*
- **Britain's Got Talent (BGT) Finali:** 30 Mayıs 2009 *(çevresi dolu)*
- **İran Cumhurbaşkanlığı Seçimi:** Yalnızca **14 Haziran ve sonrası** aranabilir *(8–13 Haziran verisi yok)*
- **NBA Finalleri:** Yalnızca **4–7 Haziran ve 14 Haziran** *(kısmi veri, gün gün izlenemez)*
- **Babalar Günü:** 21 Haziran 2009 *(komşular yalnızca 17–25 Haziran bloğundan; %100 olumsuz dönem)*
- **Memorial Day (23–25 Mayıs):** Listeden **ÇIKARILDI** *(23 Mayıs 169, 24 Mayıs 0, 25 Mayıs 169 tweet; test edilemez — raporda "test edilemedi" notu olarak yer alacak)*

### KARAR:
Biz Adım 1 iş kararını haftalık konu ve duygu önceliklendirmesi olarak belirledik ve yukarıdaki 5 olaylık (artı 1 "test edilemedi" notlu) takvim listesini konu sonuçlarına bakmadan dondurduk.

### GEREKÇE:
Çünkü karar cümlesi olmadan üretilen grafikler eyleme dönüşmez ve olay listesini konu çıktılarını gördükten sonra seçmek çoklu karşılaştırma yanlılığına yol açar; ayrıca eksik günlerin olduğu Memorial Day'i listeden çıkarmak dürüst bir değerlendirme sağlar.
""")

# ==============================================================================
# STEP 2
# ==============================================================================
md("""
---
## Adım 2 · Veri Anlayışı ve Doğrulama (H2)

Bu bölümde ham Sentiment140 dosyasını yüklüyor, veri sözlüğünü ve 6 veri kalitesi boyutunu çıkarıyor, EDA görsellerini çiziyor ve temel istatistikleri ham veri üzerinde doğruluyoruz.
""")

code(
    "Ham veri dosyasını (BASE_DIR veya data/ altındaki CSV ya da archive.zip içinden) latin-1 kodlamasıyla ve başlıksız olarak okuyor, boyut ile NaN sayısını denetliyoruz.",
    """
cols = ['target', 'ids', 'date', 'flag', 'user', 'text']

if os.path.exists(DATA_CSV):
    df_raw = pd.read_csv(DATA_CSV, encoding='latin-1', header=None, names=cols)
    kaynak = DATA_CSV
elif os.path.exists(DATA_DIR_CSV):
    df_raw = pd.read_csv(DATA_DIR_CSV, encoding='latin-1', header=None, names=cols)
    kaynak = DATA_DIR_CSV
elif os.path.exists(DATA_ZIP):
    with zipfile.ZipFile(DATA_ZIP, 'r') as zf:
        inner_csv = [n for n in zf.namelist() if n.endswith('.csv')][0]
        with zf.open(inner_csv) as f:
            df_raw = pd.read_csv(f, encoding='latin-1', header=None, names=cols)
    kaynak = f'{DATA_ZIP} -> {inner_csv}'
elif os.path.exists(DATA_DIR_ZIP):
    with zipfile.ZipFile(DATA_DIR_ZIP, 'r') as zf:
        inner_csv = [n for n in zf.namelist() if n.endswith('.csv')][0]
        with zf.open(inner_csv) as f:
            df_raw = pd.read_csv(f, encoding='latin-1', header=None, names=cols)
    kaynak = f'{DATA_DIR_ZIP} -> {inner_csv}'
else:
    raise FileNotFoundError(
        f'Veri dosyası bulunamadı! Lütfen {DATA_CSV} veya {DATA_ZIP} dosyasını BASE_DIR (veya data/) içine koyun.'
    )

print(f'Kaynak: {kaynak}')
print(f'Boyut : {df_raw.shape[0]:,} satır x {df_raw.shape[1]} sütun')
print('Boş (NaN) hücre sayıları:', df_raw.isna().sum().to_dict())
"""
)

code(
    "Hedef sütun sıralamasını, flag değerini ve tekrarlı kayıt sayılarını (ids ve text) kontrol ediyoruz.",
    """
print('flag benzersiz değerleri:', df_raw['flag'].unique().tolist())
print('target değer dağılımı:', df_raw['target'].value_counts().sort_index().to_dict())
print('İlk 800.000 satır target:', df_raw.iloc[:800000]['target'].unique().tolist())
print('Son 800.000 satır target:', df_raw.iloc[800000:]['target'].unique().tolist())

dup_ids = df_raw.duplicated(subset=['ids']).sum()
dup_text = df_raw.duplicated(subset=['text']).sum()
df_dedup_check = df_raw.drop_duplicates(subset=['ids']).drop_duplicates(subset=['text'])

print(f'Tekrarlı ids sayısı : {dup_ids:,}')
print(f'Tekrarlı text sayısı: {dup_text:,}')
print(f'İkisi de silinince kalan satır: {len(df_dedup_check):,}')
"""
)

code(
    "Tarih sütununu (PDT) ayrıştırıp 48 aktif günü, 33 eksik takvim gününü, günlük hacim aralığını ve 16–25 Haziran rejim kaymasını doğruluyoruz.",
    """
pdt_count = df_raw['date'].str.contains(' PDT ', regex=False).sum()
dt_series = pd.to_datetime(
    df_raw['date'].str.replace(' PDT ', ' ', regex=False),
    format='%a %b %d %H:%M:%S %Y'
)
df_raw['dt'] = dt_series
df_raw['day'] = dt_series.dt.date

gun_ozet = df_raw.groupby('day').agg(
    toplam=('target', 'size'),
    olumlu=('target', lambda s: (s == 4).sum())
).reset_index()
gun_ozet['olumlu_oran'] = gun_ozet['olumlu'] / gun_ozet['toplam']
gun_ozet['day_dt'] = pd.to_datetime(gun_ozet['day'])

tum_takvim = pd.date_range(gun_ozet['day_dt'].min(), gun_ozet['day_dt'].max(), freq='D')
eksik_gunler = sorted(set(tum_takvim.date) - set(gun_ozet['day']))

print(f'PDT içeren satır: {pdt_count:,} / {len(df_raw):,}')
print(f'Tarih aralığı: {gun_ozet["day"].min()} -> {gun_ozet["day"].max()}')
print(f'Takvim günü: {len(tum_takvim)} | Aktif gün: {len(gun_ozet)} | Eksik gün: {len(eksik_gunler)}')
print(f'Günlük hacim min: {gun_ozet["toplam"].min():,} | maks: {gun_ozet["toplam"].max():,} | medyan: {gun_ozet["toplam"].median():,.0f}')
print(f"1000'den az tweet olan gün sayısı: {(gun_ozet['toplam'] < 1000).sum()}")
print(gun_ozet[gun_ozet['toplam'] < 1000][['day', 'toplam', 'olumlu_oran']].to_string(index=False))

d_17_25 = gun_ozet[gun_ozet['day'] >= pd.to_datetime('2009-06-17').date()]
d_16 = gun_ozet[gun_ozet['day'] == pd.to_datetime('2009-06-16').date()]
d_ilk = gun_ozet[gun_ozet['day'] <= pd.to_datetime('2009-06-15').date()]

print(f'\\n6 Nisan–15 Haziran ({len(d_ilk)} gün): {d_ilk["toplam"].sum():,} tweet | Olumlu: {d_ilk["olumlu"].sum()/d_ilk["toplam"].sum():.2%}')
print(f'16 Haziran (1 gün)        : {d_16["toplam"].sum():,} tweet | Olumlu: {d_16["olumlu"].sum()/d_16["toplam"].sum():.2%}')
print(f'17–25 Haziran ({len(d_17_25)} gün): {d_17_25["toplam"].sum():,} tweet | Olumlu: {d_17_25["olumlu"].sum()/d_17_25["toplam"].sum():.2%}')
"""
)

code(
    "Kullanıcı istatistiklerini (kullanıcı adı yazdırmadan) ve metin kalite ölçümlerini (@bahsetme, URL, HTML, >140 karakter ve boş tweet farkını) hesaplıyoruz.",
    """
user_counts_raw = df_raw['user'].value_counts()
user_counts_dedup = df_dedup_check['user'].value_counts()

print(f'Ham benzersiz kullanıcı: {len(user_counts_raw):,} | Tekrar sonrası: {len(user_counts_dedup):,}')
print(f"Ham >50 tweet kullanıcı: {(user_counts_raw > 50).sum():,} | Tekrar sonrası >50 tweet: {(user_counts_dedup > 50).sum():,}")
print(f'Maks tweet/kullanıcı (ham): {user_counts_raw.max():,} | (tekrar sonrası): {user_counts_dedup.max():,}')

txt = df_raw['text']
has_mention = txt.str.contains(r'@\\w+', regex=True)
has_url_https_www = txt.str.contains(r'https?://\\S+|www\\.\\S+', regex=True)
has_url_https_only = txt.str.contains(r'https?://\\S+', regex=True)
has_html = txt.str.contains(r'&(?:amp|quot|lt|gt|apos|#\\d+|#x[0-9a-fA-F]+);', regex=True)

unescaped = txt.map(html.unescape)
len_raw = txt.str.len()
len_unesc = unescaped.str.len()

empty_https_only = (
    unescaped.str.replace(r'https?://\\S+', '', regex=True)
             .str.replace(r'@\\w+', '', regex=True)
             .str.strip() == ''
).sum()
empty_https_www = (
    unescaped.str.replace(r'https?://\\S+|www\\.\\S+', '', regex=True)
             .str.replace(r'@\\w+', '', regex=True)
             .str.strip() == ''
).sum()
empty_no_unescape_https_www = (
    txt.str.replace(r'https?://\\S+|www\\.\\S+', '', regex=True)
       .str.replace(r'@\\w+', '', regex=True)
       .str.strip() == ''
).sum()

print(f'\\n@bahsetme oranı   : {has_mention.mean():.2%} ({has_mention.sum():,})')
print(f'URL (https/www)   : {has_url_https_www.mean():.2%} ({has_url_https_www.sum():,})')
print(f'URL (yalnız https): {has_url_https_only.mean():.2%} ({has_url_https_only.sum():,})')
print(f'HTML varlığı      : {has_html.mean():.2%} ({has_html.sum():,})')
print(f'Ham >140 karakter : {(len_raw > 140).sum():,} | HTML sonrası >140: {(len_unesc > 140).sum():,}')
print('Temizlik sonrası boş tweet doğrulama:')
print(f'  1) HTML + https?:// + @mention       -> {empty_https_only:,}')
print(f'  2) HTML + (https?://|www.) + @mention -> {empty_https_www:,} (fark: +{empty_https_www - empty_https_only})')
print(f'  3) HTML açmadan + (https|www)        -> {empty_no_unescape_https_www:,}')

df_raw['char_len_raw'] = len_raw
df_raw['char_len_unesc'] = len_unesc
df_raw['word_count'] = unescaped.str.split().str.len()
"""
)

md("""
### 2.1. Veri Sözlüğü ve Katalog Soruları

| Sütun | Ne ölçüyor? | Birim | Ölçek Türü | Eksik İşaretçisi | Rolü |
|---|---|---|---|---|---|
| `target` | Otomatik duygu etiketi (`0`: olumsuz, `4`: olumlu) | Sınıf kodu | Nominal | Boş yok | **Hedef sütun** (`y=0/1`) |
| `ids` | Tweet platform kimlik numarası | Kimlik no | Nominal (Tanımlayıcı) | Boş yok | Tekrar tespiti; modele girmez |
| `date` | Tweet zaman damgası (PDT) | Tarih-saat | Aralık (Interval) | Boş yok | Zaman ekseni ve kayma analizi |
| `flag` | Toplama sorgu etiketi (`NO_QUERY`) | Sabit metin | Sabit (Tek değer) | Boş yok | Sıfır bilgi → **dışlanır** |
| `user` | Tweet'i atan hesap adı | Kullanıcı | Nominal (Tanımlayıcı) | Boş yok | **Gizlenir**; yalnızca sıralı anonim `user_gid` ile bölmede kullanılır |
| `text` | Ham tweet metni | Serbest metin | Yapılandırılmamış Metin | Boş yok (temizlik sonrası boş kalanlar var) | **Ana öznitelik kaynağı** |
| `char_len_unesc` *(türetilen)* | HTML açılmış karakter uzunluğu | Karakter | Oran (Ratio) | Boş yok | EDA ve uzunluk kontrolü |
| `word_count` *(türetilen)* | HTML açılmış kelime sayısı | Kelime adedi | Oran (Ratio) | Boş yok | EDA |
""")

code(
    "Beş sayı özetini ve 1,5 × ÇAA aykırı değer sınırlarını hesaplıyoruz.",
    """
def bes_sayi_ozeti(s, ad):
    q1 = s.quantile(0.25)
    med = s.median()
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    alt = q1 - 1.5 * iqr
    ust = q3 + 1.5 * iqr
    aykiri = ((s < alt) | (s > ust)).sum()
    return {
        'Değişken': ad,
        'Min': round(float(s.min()), 2),
        'Q1': round(float(q1), 2),
        'Medyan': round(float(med), 2),
        'Q3': round(float(q3), 2),
        'Maks': round(float(s.max()), 2),
        'Ortalama': round(float(s.mean()), 2),
        'Std (n-1)': round(float(s.std(ddof=1)), 2),
        'ÇAA': round(float(iqr), 2),
        'Üst Sınır (1.5xÇAA)': round(float(ust), 2),
        'Aykırı Sayısı': int(aykiri),
        'Aykırı (%)': round(100 * aykiri / len(s), 2)
    }

ozet_tablo = pd.DataFrame([
    bes_sayi_ozeti(df_raw['char_len_raw'], 'Ham Karakter Uzunluğu'),
    bes_sayi_ozeti(df_raw['char_len_unesc'], 'HTML Açılmış Uzunluk'),
    bes_sayi_ozeti(df_raw['word_count'], 'Kelime Sayısı'),
    bes_sayi_ozeti(gun_ozet['toplam'], 'Günlük Tweet Hacmi (48 gün)'),
    bes_sayi_ozeti(user_counts_raw, 'Kullanıcı Başına Tweet (Ham)')
])
print(ozet_tablo.to_string(index=False))
print(f'\\nTek tweet atan kullanıcı oranı: {(user_counts_raw == 1).mean():.2%} ({(user_counts_raw == 1).sum():,} / {len(user_counts_raw):,})')
"""
)

md("""
> **Kullanıcı Başına Tweet Sayısında `1,5 × ÇAA` Yorumu:** Kullanıcıların **%61,43'ü** yalnızca `1` tweet attığı için Q1 = `1`, Medyan = `1`, Q3 = `2` ve ÇAA = `1` çıkmaktadır. Bu nedenle `1,5 × ÇAA` üst sınırı `3,5` gibi düşük bir eşikte kalır; kesikli ve ağır kuyruklu bu sayma değişkeninde `1,5 × ÇAA` yerine alan bilgisine dayalı eşikler (tekrar sonrası `> 50` tweet bot şüphesi, örneklemede kullanıcı başı **en fazla 5 tweet** tavanı) kullanılmıştır.
""")

code(
    "Adım 2 EDA dörtlü görselini çizip sonuclar/eda_4_gorsel.png olarak kaydediyoruz.",
    """
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

ax = axes[0, 0]
colors_vol = ['#d62728' if v < 1000 else '#1f77b4' for v in gun_ozet['toplam']]
ax.bar(gun_ozet['day_dt'], gun_ozet['toplam'], color=colors_vol, width=0.8)
ax.axhline(1000, color='#d62728', linestyle='--', linewidth=1, label='1.000 tweet eşiği')
ax.axhline(5000, color='#2ca02c', linestyle=':', linewidth=1.2, label='Günlük tavan (5.000)')
ax.set_title('1. Günlük Tweet Hacmi (48 Aktif Gün)')
ax.set_ylabel('Tweet Sayısı')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax.tick_params(axis='x', rotation=30)
ax.legend(fontsize=8)

ax = axes[0, 1]
ax.plot(gun_ozet['day_dt'], gun_ozet['olumlu_oran'] * 100, marker='o', markersize=4, linewidth=1.5, color='#ff7f0e')
ax.axvspan(pd.Timestamp('2009-06-17'), pd.Timestamp('2009-06-25'), color='red', alpha=0.12, label='17–25 Haz (%0 olumlu)')
ax.axhline(50, color='gray', linestyle='--', linewidth=1, label='%50 çizgisi')
ax.set_title('2. Günlere Göre Olumlu (target=4) Oranı (%)')
ax.set_ylabel('Olumlu Oranı (%)')
ax.set_ylim(-5, 105)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax.tick_params(axis='x', rotation=30)
ax.legend(fontsize=8)

ax = axes[1, 0]
ax.hist(df_raw['char_len_raw'], bins=50, alpha=0.5, label='Ham uzunluk', color='#1f77b4', range=(0, 220))
ax.hist(df_raw['char_len_unesc'], bins=50, alpha=0.5, label='HTML açılmış uzunluk', color='#2ca02c', range=(0, 220))
ax.axvline(140, color='red', linestyle='--', linewidth=1.2, label='140 karakter sınırı')
ax.set_title('3. Tweet Karakter Uzunluğu Dağılımı')
ax.set_xlabel('Karakter Sayısı')
ax.set_ylabel('Tweet Sayısı')
ax.legend(fontsize=8)

ax = axes[1, 1]
bins_u = [0, 1, 2, 5, 10, 50, 1000]
labels_u = ['1', '2', '3–5', '6–10', '11–50', '51+ (Bot şüphesi)']
user_binned = pd.cut(user_counts_raw, bins=bins_u, labels=labels_u).value_counts().sort_index()
bars = ax.bar(user_binned.index.astype(str), user_binned.values, color=['#1f77b4']*5 + ['#d62728'])
ax.set_yscale('log')
ax.set_title('4. Kullanıcı Başına Tweet Dağılımı (Log Ölçek, İsim Gizli)')
ax.set_xlabel('Kullanıcı Başına Tweet Aralığı')
ax.set_ylabel('Kullanıcı Sayısı (log)')
for b in bars:
    h = b.get_height()
    ax.text(b.get_x() + b.get_width()/2, h * 1.12, f'{int(h):,}', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'eda_4_gorsel.png'), dpi=150)
plt.show()
"""
)

md("""
### 2.2. Veri Kalitesinin Altı Boyutu (H2)
1. **Doğruluk:** Etiketler otomatik emoticon kuralıyla üretildiği için insan yargısından sapabilir; ham 140 karakter üstü değerlerin büyük kısmı (`17.174 → 687`) HTML varlık kodlamasından kaynaklanır.
2. **Bütünlük:** Boş hücre (`NaN`) yoktur (`0`), ancak temizlik sonrası `2.815` (`https?` + `www.`) tweet tamamen boş kalır ve 81 günlük takvimde yalnızca `48 gün` mevcuttur.
3. **Tutarlılık:** `flag` tek değerlidir (`NO_QUERY`), `1.685` tekrarlı `ids` ve `18.534` tekrarlı `text` vardır; 17–25 Haziran arası %100 olumsuz etiketlidir.
4. **Güncellik:** Veri Nisan–Haziran 2009 dönemine aittir.
5. **İnanılırlık:** Günlük hacimlerin 169 ile 111.676 arasında değişmesi ve son 9 günün tek sınıflı olması veri toplama artefaktına işaret eder.
6. **Yorumlanabilirlik:** Sütunlar anlaşılırdır ancak `target=0/4` kodlaması ve PDT saat dilimi dokümantasyon olmadan yanlış yorumlanabilir.
""")

# ==============================================================================
# SAMPLING & DETERMINISTIC ANONYMIZATION
# ==============================================================================
md("""
---
## Örnekleme · Tekrarların Silinmesi, Deterministik `user_gid` ve Anonim Ana Alt Küme

Veri `target`'a göre sıralı olduğu için `head(n)` kullanılmaz. Önce tekrarlar silinir, ardından **kullanıcı başına en çok 5 tweet** ve **gün başına en çok 5.000 tweet** tavanıyla ana alt küme (`213.998` satır) oluşturulur.
- **`user_gid` Üretim Kuralı (Girdi Sırasından Bağımsız):** Ham `user` sütunundaki benzersiz kullanıcı adları **alfabetik olarak sıralanır** (`sorted(df_master['user'].unique())`) ve `0 .. N-1` arası ardışık tamsayı kimliğe eşlenir (`pd.factorize(df_master['user'], sort=True)[0]` ile birebir aynıdır). Ardından ham `user` sütunu tamamen silinir. Bu sayede `user_gid` satırların veya girdinin geliş sırasından **tamamen bağımsız** ve her makinede deterministiktir.
""")

code(
    "Tekrarları siliyor, kullanıcı başı <=5 ve gün başı <=5.000 tavanıyla ana alt kümeyi (213.998) ve iç içe alt örnekleri (49.993, 14.981) üretiyor; user adlarını alfabetik sıralayıp deterministik user_gid oluşturarak user sütununu düşürüyoruz.",
    """
# 1. Satır bazlı tekrar silme
df_clean_dup = (
    df_raw
    .drop_duplicates(subset=['ids'], keep='first')
    .drop_duplicates(subset=['text'], keep='first')
    .copy()
)
df_clean_dup['y'] = (df_clean_dup['target'] == 4).astype(int)

# 2. Kullanıcı başına en fazla 5 tweet (bot baskınlığını sınırlamak için)
df_user_cap = (
    df_clean_dup.sample(frac=1.0, random_state=RANDOM_STATE)
    .groupby('user', sort=False)
    .head(5)
)

# 3. Güne göre tabakalı ve gün başına en fazla 5.000 tweet tavanı
df_master = (
    df_user_cap.sample(frac=1.0, random_state=RANDOM_STATE)
    .groupby('day', sort=False)
    .head(5000)
    .sort_values('dt')
    .reset_index(drop=True)
)

# 4. GİZLİLİK + BELİRLENİMCİLİK:
# Benzersiz kullanıcı adlarını alfabetik sıralayıp 0..N-1 numaralandır (girdi sırasından bağımsız!)
benzersiz_users = sorted(df_master['user'].astype(str).unique())
user_to_gid = {u: idx for idx, u in enumerate(benzersiz_users)}
df_master['user_gid'] = df_master['user'].astype(str).map(user_to_gid).astype(np.int64)
df_master = df_master.drop(columns=['user'])

print(f'Ana alt küme (df_master): {len(df_master):,} satır | Gün: {df_master["day"].nunique()} | Anonim user_gid: {df_master["user_gid"].nunique():,}')
print('Sütunlar:', df_master.columns.tolist())
print('Genel olumlu (y=1) oranı:', f'{df_master["y"].mean():.4%}', '| Çoğunluk taban çizgisi:', f'{max(df_master["y"].mean(), 1-df_master["y"].mean()):.4%}')

m_ilk = df_master['day'] <= pd.to_datetime('2009-06-15').date()
m_16 = df_master['day'] == pd.to_datetime('2009-06-16').date()
m_17_25 = df_master['day'] >= pd.to_datetime('2009-06-17').date()
print(f'  6 Nis–15 Haz: n={m_ilk.sum():,} | olumlu={df_master.loc[m_ilk, "y"].mean():.4%}')
print(f'  16 Haz      : n={m_16.sum():,} | olumlu={df_master.loc[m_16, "y"].mean():.4%}')
print(f'  17–25 Haz   : n={m_17_25.sum():,} | olumlu={df_master.loc[m_17_25, "y"].mean():.4%}')

# 5. İç içe alt örnekler (güne göre orantılı)
def orantili_ornek(df_in, hedef_n, seed=RANDOM_STATE):
    oran = hedef_n / len(df_in)
    parcalar = []
    for _, grp in df_in.groupby('day', sort=False):
        k = min(len(grp), max(1, int(round(len(grp) * oran))))
        parcalar.append(grp.sample(n=k, random_state=seed))
    return pd.concat(parcalar, ignore_index=True).sort_values('dt').reset_index(drop=True)

df_topic_50k = orantili_ornek(df_master, 50000, RANDOM_STATE)
df_cluster_15k = orantili_ornek(df_master, 15000, RANDOM_STATE)

print(f'Konu taraması alt örneği: {len(df_topic_50k):,} | Kümeleme alt örneği: {len(df_cluster_15k):,}')

# Gizlilik denetimi: 'user' sütunu hiçbir CSV'de yer almaz
keep_cols = ['y', 'target', 'dt', 'day', 'user_gid', 'text']
df_master[keep_cols].to_csv(os.path.join(PROC_DIR, 'master_200k.csv'), index=False)
df_topic_50k[keep_cols].to_csv(os.path.join(PROC_DIR, 'topic_50k.csv'), index=False)
df_cluster_15k[keep_cols].to_csv(os.path.join(PROC_DIR, 'cluster_15k.csv'), index=False)
print('Anonim alt kümeler data_processed/ içine kaydedildi (user sütunu düşürüldü).')
"""
)

md("""
### KARAR:
Biz tekrarları sildikten sonra kullanıcı başına en fazla 5, gün başına en fazla 5.000 tweet ile **213.998** tweet'lik ana alt kümeyi (içinden **49.993** konu taraması ve **14.981** kümeleme alt örneği) oluşturduk; `user_gid` kimliğini alfabetik sıralı benzersiz kullanıcı adlarından (`0..N-1`) türetip ham `user` sütununu kaldırdık.

### GEREKÇE:
Çünkü bu tavanlar yoğun günlerin ve bot hesapların baskınlığını önlerken tüm küçük günleri korur; alfabetik sıralamaya dayalı `user_gid` ise farklı makinelerde ve satır sıralamalarında deterministik yeniden üretilebilirlik sağlar.
""")

# ==============================================================================
# STEP 3: PREPROCESSING, SPLITTING & DATA LEAKAGE PREVENTION (H3)
# ==============================================================================
md("""
---
## Adım 3 · Veri Ön İşleme, Bölme Stratejisi ve Sızıntı Önlemi (H3)

Bu adımda üç ana işi sırayla ve **veri sızıntısına yol açmayacak** biçimde yürütüyoruz:
1. **Eksik değer envanteri**
2. **Satır bazlı metin temizliği** (`text_clean_base`, `text_clf`, `text_topic`) — bölmeden **önce** güvenli olan adımlar
3. **Kullanıcıya göre gruplu bölme (%80/%20 + 5 katlı GroupKFold)**, **zaman deneyi bölmesi**, **16–25 Haziran kayma testleri**, `(a)/(b)` **kullanıcı örtüşme bayrakları** ve **tekrar bayrakları** ile **sızıntı akış şeması**.
""")

code(
    "Ana alt küme (df_master, 213.998 satır) üzerinde satır bazlı metin temizliğini uyguluyor, boş kalan 502 satırı eleyerek temiz ana kümeyi (213.496) oluşturuyoruz.",
    """
print('=== 3.1. EKSİK DEĞER ENVANTERİ (Ana Alt Küme: 213.998 satır) ===')
print('1) Doğrudan boş (NaN) hücreler: 0 (%0.00)')
print('2) Sabit / kimlik sütunları: flag (NO_QUERY) ve ids dışlandı.')

raw_texts = df_master['text'].astype(str)
unesc_texts = raw_texts.map(html.unescape)

no_url_mention = (
    unesc_texts
    .str.replace(r'https?://\\S+|www\\.\\S+', ' ', regex=True)
    .str.replace(r'@\\w+', ' ', regex=True)
    .str.replace(r'\\s+', ' ', regex=True)
    .str.strip()
)
bos_url_mention = (no_url_mention == '')

def temizle_siniflandirma(s):
    s = s.lower()
    s = re.sub(r"\\bcan't\\b|\\bcant\\b", "can not", s)
    s = re.sub(r"\\bwon't\\b|\\bwont\\b", "will not", s)
    s = re.sub(r"([a-z]+)n't\\b", r"\\1 not", s)
    s = re.sub(r"[^a-z0-9\\s]", " ", s)
    s = re.sub(r"\\s+", " ", s).strip()
    return s

def temizle_konu(s):
    s = s.lower()
    s = re.sub(r"[^a-z\\s]", " ", s)
    s = re.sub(r"\\s+", " ", s).strip()
    return s

df_master['text_clean_base'] = no_url_mention
df_master['text_clf'] = no_url_mention.map(temizle_siniflandirma)
df_master['text_topic'] = no_url_mention.map(temizle_konu)

bos_clf = (df_master['text_clf'] == '')
bos_topic = (df_master['text_topic'] == '')

print(f'3) URL/@bahsetme temizliği sonrası boş : {bos_url_mention.sum():,} ({bos_url_mention.mean():.3%})')
print(f'4) text_clf boş                        : {bos_clf.sum():,} ({bos_clf.mean():.3%})')
print(f'5) text_topic boş                      : {bos_topic.sum():,} ({bos_topic.mean():.3%})')

if bos_clf.sum() > 0:
    print('   Elenenlerde olumlu oranı:', f"{df_master.loc[bos_clf, 'y'].mean():.2%}",
          '| Kalanlarda:', f"{df_master.loc[~bos_clf, 'y'].mean():.2%}")

df_prep = df_master[~bos_clf].copy().reset_index(drop=True)
print(f'\\nTemiz ana küme (df_prep): {len(df_prep):,} satır (elenen: {bos_clf.sum():,})')
"""
)

md("""
### 3.1. Temizlik Kararları ve Gerekçeleri (*"çünkü..."*)

| Adım | Yapılan İşlem | Gerekçe (*"çünkü..."*) | Bölmeden Önce / Sonra? |
|---|---|---|---|
| **Sütun eleme** | `ids` ve `flag` düşürüldü; `user` alfabetik sıralı `user_gid` ile değiştirildi | **Çünkü** `flag` sabit (`NO_QUERY`), `ids` kimliktir ve ham `user` mahremiyet/sızıntı riski taşır. | **Önce** (şema bazlı) |
| **HTML açma** | `html.unescape` ile çözüldü | **Çünkü** HTML kodları yapay karakter uzunluğu üretir ve kelime köklerini bozar. | **Önce** (satır bazlı) |
| **URL ve `@bahsetme` silme** | `https?://\S+\|www\.\S+` ve `@\w+` temizlendi | **Çünkü** URL'ler ve kullanıcı bahsetmeleri genellenemeyen gürültü ve kimlik bilgisidir. | **Önce** (satır bazlı) |
| **Olumsuzlama koruması** | `text_clf` içinde `n't`, `can't`, `won't` → `not` açıldı | **Çünkü** noktalama silindiğinde olumsuzlama sinyali kaybolmamalıdır. | **Önce** (satır bazlı) |
| **Boş kalan satırların silinmesi** | `text_clf == ""` satırları elendi (`502` satır) | **Çünkü** yalnızca URL/`@bahsetme`/noktalamadan oluşan satırlar sıfır sözcüksel sinyal taşır. | **Önce** (satır bazlı) |
| **TF-IDF, durak, `min_df`, SVD** | Bu aşamada **UYGULANMADI** | **Çünkü** sözlük ve ağırlıklar veri dağılımından öğrenilir; bölmeden önce uygulanırsa **veri sızıntısı** olur. | **SONRA** (`Pipeline` içi) |
""")

code(
    "6 Nisan–15 Haziran kümesini (df_clf) kullanıcıya göre %80/%20 bölüyor, 5 katlı GroupKFold katlarını atıyor, zaman deneyi (6 Nis–31 May / 1–15 Haz) ile 16 ve 17–25 Haziran kayma testlerini oluşturup kullanıcı örtüşmesi (a/b) ve tekrar bayraklarını data_processed/ içine kaydediyoruz.",
    """
day_s = pd.to_datetime(df_prep['day'])
mask_main_clf = day_s <= pd.Timestamp('2009-06-15')
mask_shift_16 = day_s == pd.Timestamp('2009-06-16')
mask_shift_17_25 = day_s >= pd.Timestamp('2009-06-17')

df_clf = df_prep[mask_main_clf].copy().reset_index(drop=True)
df_shift_16 = df_prep[mask_shift_16].copy().reset_index(drop=True)
df_shift_17_25 = df_prep[mask_shift_17_25].copy().reset_index(drop=True)

# 1) Kullanıcıya göre gruplu %80 / %20 bölme
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
train_idx, test_idx = next(gss.split(df_clf, df_clf['y'], groups=df_clf['user_gid']))

df_clf['split_user'] = 'train_val'
df_clf.loc[test_idx, 'split_user'] = 'test'

train_users = set(df_clf.loc[train_idx, 'user_gid'])
test_users = set(df_clf.loc[test_idx, 'user_gid'])
assert len(train_users & test_users) == 0, 'SIZINTI HATASI: Kullanıcı çakışması!'

# Eğitim havuzunda 5 katlı GroupKFold kat numarası
gkf = GroupKFold(n_splits=5)
df_clf['cv_fold'] = -1
df_tv_tmp = df_clf.iloc[train_idx].reset_index()
tv_folds = np.full(len(df_tv_tmp), -1, dtype=int)
for fold_i, (f_tr, f_va) in enumerate(gkf.split(df_tv_tmp, df_tv_tmp['y'], groups=df_tv_tmp['user_gid'])):
    assert len(set(df_tv_tmp.loc[f_tr, 'user_gid']) & set(df_tv_tmp.loc[f_va, 'user_gid'])) == 0
    tv_folds[f_va] = fold_i
df_clf.loc[train_idx, 'cv_fold'] = tv_folds

# 2) Zaman deneyi bölmesi (6 Nis–31 May eğitim / 1–15 Haz test)
clf_day_s = pd.to_datetime(df_clf['day'])
mask_time_tr = clf_day_s <= pd.Timestamp('2009-05-31')
mask_time_te = (clf_day_s >= pd.Timestamp('2009-06-01')) & (clf_day_s <= pd.Timestamp('2009-06-15'))
df_clf['split_time'] = np.where(mask_time_tr, 'time_train', 'time_test')

# Kullanıcı örtüşmesi bayrakları (a: tam, b: eğitimde görülen kullanıcılar hariç)
time_tr_users = set(df_clf.loc[mask_time_tr, 'user_gid'])
df_clf['in_time_train_user'] = False
df_clf.loc[mask_time_te, 'in_time_train_user'] = df_clf.loc[mask_time_te, 'user_gid'].isin(time_tr_users)

df_shift_16['in_main_train_user'] = df_shift_16['user_gid'].isin(train_users)
df_shift_17_25['in_main_train_user'] = df_shift_17_25['user_gid'].isin(train_users)

# Temizlik sonrası text_clf birebir tekrar bayrakları (metin değil yalnızca bayrak)
dup_prep = df_prep['text_clf'].duplicated(keep='first').sum()
dup_clf = df_clf['text_clf'].duplicated(keep='first').sum()

main_train_texts = set(df_clf.loc[train_idx, 'text_clf'])
time_train_texts = set(df_clf.loc[mask_time_tr, 'text_clf'])

df_clf['dup_in_main_train'] = False
df_clf.loc[test_idx, 'dup_in_main_train'] = df_clf.loc[test_idx, 'text_clf'].isin(main_train_texts)

df_clf['dup_in_time_train'] = False
df_clf.loc[mask_time_te, 'dup_in_time_train'] = df_clf.loc[mask_time_te, 'text_clf'].isin(time_train_texts)

df_shift_16['dup_in_main_train'] = df_shift_16['text_clf'].isin(main_train_texts)
df_shift_17_25['dup_in_main_train'] = df_shift_17_25['text_clf'].isin(main_train_texts)

print('=== KULLANICI ÖRTÜŞMESİ (a: Tam vs b: Yeni Kullanıcılar) ===')
for ad, sub, col in [
    ('Zaman Testi (1–15 Haz)', df_clf.loc[mask_time_te], 'in_time_train_user'),
    ('Kayma Testi A (16 Haz)', df_shift_16, 'in_main_train_user'),
    ('Kayma Testi B (17–25 Haz)', df_shift_17_25, 'in_main_train_user')
]:
    unseen = sub[~sub[col]]
    print(f"{ad:28s} | (a) Tam: {len(sub):6,} (y=1: {sub['y'].mean():.2%}) | (b) Yeni: {len(unseen):6,} (y=1: {unseen['y'].mean():.2%}) | Örtüşen: {sub[col].sum():,}")

print('\\n=== TEMİZLİK SONRASI text_clf TEKRAR BAYRAĞI ===')
print(f'Temiz ana küme ({len(df_prep):,}) içi tekrar   : {dup_prep:,} ({dup_prep/len(df_prep):.3%})')
print(f'6 Nis–15 Haz ({len(df_clf):,}) içi tekrar      : {dup_clf:,} ({dup_clf/len(df_clf):.3%})')
print(f"Ana test ({len(test_idx):,}) içinde eğitim tekrarı   : {df_clf.loc[test_idx, 'dup_in_main_train'].sum():,} ({df_clf.loc[test_idx, 'dup_in_main_train'].mean():.3%})")
print(f"Zaman testi ({mask_time_te.sum():,}) eğitim tekrarı  : {df_clf.loc[mask_time_te, 'dup_in_time_train'].sum():,} ({df_clf.loc[mask_time_te, 'dup_in_time_train'].mean():.3%})")
print(f"16 Haz ({len(df_shift_16):,}) eğitim tekrarı         : {df_shift_16['dup_in_main_train'].sum():,}")
print(f"17–25 Haz ({len(df_shift_17_25):,}) eğitim tekrarı     : {df_shift_17_25['dup_in_main_train'].sum():,}")

ozet_bolme = pd.DataFrame([
    {'Küme': 'Ana Eğitim+CV (6 Nis–15 Haz, %80)', 'Satır': len(train_idx), 'Olumlu (y=1)': f"{df_clf.loc[train_idx, 'y'].mean():.2%}", 'Benzersiz user_gid': len(train_users)},
    {'Küme': 'Ana Test Kasası (6 Nis–15 Haz, %20)', 'Satır': len(test_idx), 'Olumlu (y=1)': f"{df_clf.loc[test_idx, 'y'].mean():.2%}", 'Benzersiz user_gid': len(test_users)},
    {'Küme': 'Zaman Eğitim (6 Nis–31 May)', 'Satır': int(mask_time_tr.sum()), 'Olumlu (y=1)': f"{df_clf.loc[mask_time_tr, 'y'].mean():.2%}", 'Benzersiz user_gid': len(time_tr_users)},
    {'Küme': 'Zaman Test (a: Tam 1–15 Haz)', 'Satır': int(mask_time_te.sum()), 'Olumlu (y=1)': f"{df_clf.loc[mask_time_te, 'y'].mean():.2%}", 'Benzersiz user_gid': df_clf.loc[mask_time_te, 'user_gid'].nunique()},
    {'Küme': 'Zaman Test (b: Yeni Kullanıcı)', 'Satır': int((mask_time_te & ~df_clf['in_time_train_user']).sum()), 'Olumlu (y=1)': f"{df_clf.loc[mask_time_te & ~df_clf['in_time_train_user'], 'y'].mean():.2%}", 'Benzersiz user_gid': df_clf.loc[mask_time_te & ~df_clf['in_time_train_user'], 'user_gid'].nunique()},
    {'Küme': 'Kayma Testi A (16 Haz — İki Sınıflı)', 'Satır': len(df_shift_16), 'Olumlu (y=1)': f"{df_shift_16['y'].mean():.2%}", 'Benzersiz user_gid': df_shift_16['user_gid'].nunique()},
    {'Küme': 'Kayma Testi B (17–25 Haz — Negatif Tanıma)', 'Satır': len(df_shift_17_25), 'Olumlu (y=1)': f"{df_shift_17_25['y'].mean():.2%}", 'Benzersiz user_gid': df_shift_17_25['user_gid'].nunique()},
])
print('\\n' + ozet_bolme.to_string(index=False))

df_prep[['y', 'dt', 'day', 'user_gid', 'text_clean_base', 'text_clf', 'text_topic']].to_csv(
    os.path.join(PROC_DIR, 'prep_all_200k.csv'), index=False
)
df_clf[['y', 'dt', 'day', 'user_gid', 'split_user', 'cv_fold', 'split_time', 'in_time_train_user', 'dup_in_main_train', 'dup_in_time_train', 'text_clf', 'text_topic']].to_csv(
    os.path.join(PROC_DIR, 'clf_main_6apr_15jun.csv'), index=False
)
df_shift_16[['y', 'dt', 'day', 'user_gid', 'in_main_train_user', 'dup_in_main_train', 'text_clf']].to_csv(
    os.path.join(PROC_DIR, 'shift_jun16.csv'), index=False
)
df_shift_17_25[['y', 'dt', 'day', 'user_gid', 'in_main_train_user', 'dup_in_main_train', 'text_clf']].to_csv(
    os.path.join(PROC_DIR, 'shift_jun17_25.csv'), index=False
)
print('\\nTemiz ve bölünmüş CSV dosyaları data_processed/ içine kaydedildi.')
"""
)

code(
    "Veri sızıntısı önleme akış şemasını (her kutunun altına tek cümlelik gerekçeyle) sonuclar/sizinti_akis_semasi.png olarak çizip kaydediyoruz.",
    """
fig, ax = plt.subplots(figsize=(14.5, 6.2))
ax.set_xlim(0, 14.5)
ax.set_ylim(0, 6.2)
ax.axis('off')

def kutu(x, y, w, h, title, body, note, fc, ec):
    rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.15', facecolor=fc, edgecolor=ec, linewidth=1.8)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h - 0.28, title, ha='center', va='top', fontsize=10, fontweight='bold', color='#111111')
    ax.text(x + w/2, y + h/2 + 0.05, body, ha='center', va='center', fontsize=8.5, color='#222222', linespacing=1.35)
    ax.text(x + w/2, y - 0.30, note, ha='center', va='top', fontsize=8.0, style='italic', color='#333333',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='#f8f9fa', edgecolor='#cccccc', linewidth=0.8))

kutu(0.25, 1.45, 4.1, 4.0,
     '1. BÖLMEDEN ÖNCE\\n(Satır Bazlı · Güvenli)',
     '• ids/text tekrar silme\\n• user başı ≤5, gün başı ≤5.000\\n• user → sıralı anonim user_gid\\n• HTML açma (unescape)\\n• URL & @bahsetme silme\\n• Küçük harf & n\\'t → not\\n• Boş kalan satırları atma\\n• Tarih ayrıştırma\\n(Veriden öğrenme YOK)',
     'Bölmeden önce, çünkü satır bazlıdır ve dağılım/test bilgisi öğrenmez.',
     '#e8f5e9', '#2e7d32')

ax.annotate('', xy=(5.0, 3.45), xytext=(4.5, 3.45), arrowprops=dict(arrowstyle='->', lw=2.2, color='#333'))

kutu(5.15, 1.45, 4.1, 4.0,
     '2. BÖLME SINIRI\\n(Sızıntı Bariyeri)',
     '• 6 Nis–15 Haz: Ana Küme\\n  → GroupShuffleSplit (%80/%20)\\n     (user_gid bazlı, 0 çakışma)\\n  → %80 içinde 5-kat GroupKFold\\n• Ek Zaman Bölmesi:\\n  6 Nis–31 May vs 1–15 Haz (a/b)\\n• 16 Haz: Geçiş Kayma Testi (a/b)\\n• 17–25 Haz: Negatif Tanıma\\n  (Özgüllük) Kayma Testi (a/b)',
     'Bölme sınırı burada çizilir, çünkü testin eğitimi etkilememesi gerekir.',
     '#fff3e0', '#ef6c00')

ax.annotate('', xy=(9.9, 3.45), xytext=(9.4, 3.45), arrowprops=dict(arrowstyle='->', lw=2.2, color='#333'))

kutu(10.05, 1.45, 4.2, 4.0,
     '3. BÖLMEDEN SONRA\\n(Pipeline · Yalnız Eğitim Katında fit)',
     '• TF-IDF dağarcığı & IDF\\n• n-gram, min_df, max_df\\n• Durak kelime & kök/lemma\\n• Öznitelik seçimi (SelectKBest)\\n• TruncatedSVD (kümeleme)\\n• Model eğitimi (LR, NB, CART)\\n\\n→ Doğrulama/Test: YALNIZ transform\\n→ Kasa Testi: EN SONDA 1 KEZ',
     'Bölmeden sonra, çünkü sözlük ve ağırlıklar yalnızca eğitimden öğrenilir.',
     '#ffebee', '#c62828')

ax.set_title('Adım 3 · Veri Sızıntısı Önleme Akış Şeması ("Önce Böl, Sonra Uydur")', fontsize=12, fontweight='bold', pad=10)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'sizinti_akis_semasi.png'), dpi=150)
plt.show()
"""
)

md("""
### 3.2. Tahmin Anı Sızıntı Testi
- **Tweet metni (`text_clf`, `text_topic`):** ✅ Tahmin anında elimizdedir.
- **Zaman damgası (`dt`, `day`):** ✅ Tahmin anında bellidir (`TF-IDF` yalnızca eğitimde `fit` edilir).
- **Kullanıcı (`user_gid`):** ❌ Modele öznitelik olarak girmez; yalnızca aynı kullanıcının iki tarafa düşmesini önlemek için `GroupKFold` / `GroupShuffleSplit` grubu olarak kullanılır.
- **`target`:** ❌ Hedef değişkendir; bölme veya özellik seçimine sızdırılmaz.

### KARAR:
Biz Adım 3'te satır bazlı temizliği (`text_clf`, `text_topic`), deterministik `user_gid` üzerinden gruplu %80/%20 bölmeyi, 5 katlı `GroupKFold` katlarını, zaman ve kayma testlerindeki `(a)/(b)` kullanıcı bayraklarını ve `dup_in_*_train` tekrar bayraklarını dondurarak `data_processed/` içine kaydettik.

### GEREKÇE:
Çünkü dağılımdan öğrenen tüm adımları bölme sonrasında (`Pipeline` içine) almak veri sızıntısını önler ve kullanıcı/tekrar bayrakları sonraki sınıflandırma defterinin (`03`) başarımı dürüstçe ayrıştırmasını sağlar.
""")

nb['cells'] = cells
with open('01_veri_hazirlik_adim1-3.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print('Defter 01 oluşturuldu: 01_veri_hazirlik_adim1-3.ipynb')
