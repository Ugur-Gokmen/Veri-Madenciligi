import os
import tempfile
import subprocess
import nbformat as nbf


def _build_source_notebook(script_path, nb_filename, tmp_dir):
    """Mevcut build betiğini geçici klasörde çalıştırıp ürettiği defteri okur."""
    with open(script_path, 'r', encoding='utf-8') as f:
        src = f.read()
    orig_cwd = os.getcwd()
    os.chdir(tmp_dir)
    try:
        exec(compile(src, script_path, 'exec'), {'__name__': '__main__'})
    finally:
        os.chdir(orig_cwd)
    return nbf.read(os.path.join(tmp_dir, nb_filename), as_version=4)


def _read_partner_notebook(repo_root, nb_filename, fallback_ref='origin/yavuz-siniflandirma'):
    """03/04 defterlerini çalışma dizininden (yoksa uzak/yerel git dalından) okur."""
    local_path = os.path.join(repo_root, nb_filename)
    if os.path.exists(local_path):
        return nbf.read(local_path, as_version=4)
    raw = subprocess.check_output(
        ['git', 'show', f'{fallback_ref}:{nb_filename}'],
        cwd=repo_root,
        encoding='utf-8',
    )
    return nbf.reads(raw, as_version=4)


def _adapt_01_cell(src):
    """Defter 01 yapılandırma hücresine RUN_FULL_GRID bayrağını ekler ve boş yerel_kullanim oluşturmayı kaldırır."""
    if "LOCAL_DIR = os.path.join(BASE_DIR, 'yerel_kullanim')" in src and "os.makedirs(LOCAL_DIR, exist_ok=True)" in src:
        src = src.replace(
            "os.makedirs(LOCAL_DIR, exist_ok=True)\n",
            "# yerel_kullanim/ yalnızca klasör zaten mevcutsa yerel dışa aktarım için kullanılır\n"
        )
        src = src.replace(
            "SEED = 42\nRANDOM_STATE = SEED\nnp.random.seed(SEED)",
            "SEED = 42\nRANDOM_STATE = SEED\nnp.random.seed(SEED)\nRUN_FULL_GRID = False  # False: sonuclar/ önbelleğini kullanır; True: 36-model ve ek taramaları baştan koşar"
        )
        src = src.replace(
            "print('Ortam hazır | BASE_DIR =', os.path.abspath(BASE_DIR), '| SEED =', SEED)",
            "print('Ortam hazır | BASE_DIR =', os.path.abspath(BASE_DIR), '| SEED =', SEED, '| RUN_FULL_GRID =', RUN_FULL_GRID)"
        )
    return src


def _adapt_02_cell(src):
    """Defter 02 hücrelerini birleşik çalışma ve yerel_kullanim/powerbi_veri olmadan çalışacak biçimde uyarlar."""
    if "RUN_FULL_GRID = False" in src and "BASE_DIR = '.'" in src:
        src = src.replace(
            "BASE_DIR = '.'  # Örn. Colab Drive için: '/content/drive/MyDrive/BSM429_Proje'",
            "BASE_DIR = globals().get('BASE_DIR', '.')  # Bölüm I yapılandırmasını korur"
        )
        src = src.replace(
            "RUN_FULL_GRID = False",
            "RUN_FULL_GRID = globals().get('RUN_FULL_GRID', False)"
        )
        src = src.replace(
            "os.makedirs(LOCAL_DIR, exist_ok=True)\n",
            ""
        )

    if "NAMING_CACHE_CSV = os.path.join(LOCAL_DIR, 'adim5_isimlendirme_adaylar.csv')" in src:
        old_branch = (
            "if (not RUN_FULL_GRID) and os.path.exists(NAMING_CACHE_CSV) and os.path.exists(NMF_K30_CSV):\n"
            "    df_naming = pd.read_csv(NAMING_CACHE_CSV, keep_default_na=False)\n"
            "    print(f'İsimlendirme tablosu yerel önbellekten yüklendi: {NAMING_CACHE_CSV} ({len(df_naming)} satır)')\n"
            "else:"
        )
        new_branch = (
            "if (not RUN_FULL_GRID) and os.path.exists(NAMING_CACHE_CSV) and os.path.exists(NMF_K30_CSV):\n"
            "    df_naming = pd.read_csv(NAMING_CACHE_CSV, keep_default_na=False)\n"
            "    print(f'İsimlendirme tablosu yerel önbellekten yüklendi: {NAMING_CACHE_CSV} ({len(df_naming)} satır)')\n"
            "elif (not RUN_FULL_GRID) and os.path.exists(TOPWORDS_CACHE_CSV):\n"
            "    df_tw_cache = pd.read_csv(TOPWORDS_CACHE_CSV, keep_default_na=False)\n"
            "    df_naming = pd.DataFrame([\n"
            "        {\n"
            "            'aday_model': f\"{yontem}_k{k}\",\n"
            "            'konu_no': int(r['konu_no']),\n"
            "            'baskin_pay_pct': '-',\n"
            "            'ust_15_kelime': r['ust_15_kelime'],\n"
            "            'İsim A': '',\n"
            "            'İsim B': '',\n"
            "        }\n"
            "        for _, yontem, k in adaylar_isim\n"
            "        for _, r in df_tw_cache[(df_tw_cache['durak_listesi'] == 'Genişletilmiş Twitter') & (df_tw_cache['yontem'] == yontem) & (df_tw_cache['k'] == k)].sort_values('konu_no').iterrows()\n"
            "    ])\n"
            "    print(f'[Bilgi] yerel_kullanim/ önbelleği yok; temsilî tweet şablonu yazımı atlandı. Üst-15 kelimeler {TOPWORDS_CACHE_CSV} dosyasından yüklendi ({len(df_naming)} satır).')\n"
            "else:"
        )
        assert old_branch in src, "5.3 NAMING_CACHE_CSV kalıbı bulunamadı"
        src = src.replace(old_branch, new_branch)

        old_save_1 = "        pd.DataFrame(per_model_rows).to_csv(os.path.join(LOCAL_DIR, f'isimlendirme_{yontem}_k{k}.csv'), index=False)\n"
        new_save_1 = "        if os.path.isdir(LOCAL_DIR):\n            pd.DataFrame(per_model_rows).to_csv(os.path.join(LOCAL_DIR, f'isimlendirme_{yontem}_k{k}.csv'), index=False)\n"
        assert old_save_1 in src
        src = src.replace(old_save_1, new_save_1)

        old_save_2 = (
            "    df_naming = pd.DataFrame(naming_rows)\n"
            "    df_naming.to_csv(NAMING_CACHE_CSV, index=False)\n"
            "    print(f'İsimlendirme tabloları yerel_kullanim/ klasörüne kaydedildi: {NAMING_CACHE_CSV}')"
        )
        new_save_2 = (
            "    df_naming = pd.DataFrame(naming_rows)\n"
            "    if os.path.isdir(LOCAL_DIR):\n"
            "        df_naming.to_csv(NAMING_CACHE_CSV, index=False)\n"
            "        print(f'İsimlendirme tabloları yerel_kullanim/ klasörüne kaydedildi: {NAMING_CACHE_CSV}')\n"
            "    else:\n"
            "        print('[Bilgi] yerel_kullanim/ klasörü mevcut değil; yerel isimlendirme CSV dışa aktarımı atlandı.')"
        )
        assert old_save_2 in src
        src = src.replace(old_save_2, new_save_2)

    if "tani_ornek_path = os.path.join(LOCAL_DIR, 'tani_nmf_k20_konu3_15_ornekler.csv')" in src:
        old_tani = (
            "tani_ornek_path = os.path.join(LOCAL_DIR, 'tani_nmf_k20_konu3_15_ornekler.csv')\n"
            "pd.DataFrame(ornek_kayitlar).to_csv(tani_ornek_path, index=False)\n"
            "print(f'\\nTANI (b): Sabit tohumla (SEED={RANDOM_STATE}) seçilen 10+10={len(ornek_kayitlar)} örnek yerel klasöre kaydedildi: {tani_ornek_path} (defterde metin gösterilmez).')"
        )
        new_tani = (
            "if os.path.isdir(LOCAL_DIR):\n"
            "    tani_ornek_path = os.path.join(LOCAL_DIR, 'tani_nmf_k20_konu3_15_ornekler.csv')\n"
            "    pd.DataFrame(ornek_kayitlar).to_csv(tani_ornek_path, index=False)\n"
            "    print(f'\\nTANI (b): Sabit tohumla (SEED={RANDOM_STATE}) seçilen 10+10={len(ornek_kayitlar)} örnek yerel klasöre kaydedildi: {tani_ornek_path} (defterde metin gösterilmez).')\n"
            "else:\n"
            "    print('\\n[Bilgi] yerel_kullanim/ klasörü mevcut değil; TANI (b) yerel örnek tweet dışa aktarımı atlandı.')"
        )
        assert old_tani in src, "TANI (b) kalıbı bulunamadı"
        src = src.replace(old_tani, new_tani)

    if "PBI_DIR = os.path.join(BASE_DIR, 'powerbi_veri')" in src:
        src = src.replace("os.makedirs(PBI_DIR, exist_ok=True)\n", "")
        old_pbi = (
            "fact_tweet.to_csv(os.path.join(PBI_DIR, 'fact_tweet.csv'), index=False)\n"
            "dim_date.to_csv(os.path.join(PBI_DIR, 'dim_date.csv'), index=False)\n"
            "dim_topic.to_csv(os.path.join(PBI_DIR, 'dim_topic.csv'), index=False)\n"
            "dim_sentiment.to_csv(os.path.join(PBI_DIR, 'dim_sentiment.csv'), index=False)\n\n"
            "print(f'Power BI tabloları kaydedildi ({PBI_DIR}/):')\n"
            "print(f'  fact_tweet    : {len(fact_tweet):,} x {fact_tweet.shape[1]} -> {fact_tweet.columns.tolist()}')\n"
            "print(f'  dim_date      : {len(dim_date):,} x {dim_date.shape[1]} -> {dim_date.columns.tolist()}')\n"
            "print(f'  dim_topic     : {len(dim_topic):,} x {dim_topic.shape[1]} -> {dim_topic.columns.tolist()}')\n"
            "print(f'  dim_sentiment : {len(dim_sentiment):,} x {dim_sentiment.shape[1]} -> {dim_sentiment.columns.tolist()}')"
        )
        new_pbi = (
            "if os.path.isdir(PBI_DIR):\n"
            "    fact_tweet.to_csv(os.path.join(PBI_DIR, 'fact_tweet.csv'), index=False)\n"
            "    dim_date.to_csv(os.path.join(PBI_DIR, 'dim_date.csv'), index=False)\n"
            "    dim_topic.to_csv(os.path.join(PBI_DIR, 'dim_topic.csv'), index=False)\n"
            "    dim_sentiment.to_csv(os.path.join(PBI_DIR, 'dim_sentiment.csv'), index=False)\n"
            "    print(f'Power BI tabloları kaydedildi ({PBI_DIR}/):')\n"
            "else:\n"
            "    print(f'[Bilgi] {PBI_DIR}/ klasörü mevcut değil; Power BI CSV dışa aktarımı atlandı (tablolar bellek içi OLAP ve sonuclar/anomali_girdi/ için oluşturuldu):')\n"
            "print(f'  fact_tweet    : {len(fact_tweet):,} x {fact_tweet.shape[1]} -> {fact_tweet.columns.tolist()}')\n"
            "print(f'  dim_date      : {len(dim_date):,} x {dim_date.shape[1]} -> {dim_date.columns.tolist()}')\n"
            "print(f'  dim_topic     : {len(dim_topic):,} x {dim_topic.shape[1]} -> {dim_topic.columns.tolist()}')\n"
            "print(f'  dim_sentiment : {len(dim_sentiment):,} x {dim_sentiment.shape[1]} -> {dim_sentiment.columns.tolist()}')"
        )
        assert old_pbi in src, "PBI_DIR kaydetme kalıbı bulunamadı"
        src = src.replace(old_pbi, new_pbi)

    return src


def _adapt_03_04_cell(src):
    """Defter 03 ve 04 yapılandırma hücrelerinde Bölüm I'deki BASE_DIR ayarını korur."""
    if "BASE_DIR = '.'" in src:
        src = src.replace(
            "BASE_DIR = '.'  # Örn. Colab Drive için: '/content/drive/MyDrive/BSM429_Proje'",
            "BASE_DIR = globals().get('BASE_DIR', '.')  # Bölüm I yapılandırmasını korur"
        )
    return src


def _adapt_04_markdown(src):
    """Defter 04 Anomali KARAR hücresine (Anneler Günü K3/K15 maddesi) 5.12 terimsiz duyarlılık cümlesini ekler."""
    target = "Yani anomali, Adım 5'teki olay eşleştirmesinin gösterdiği iki konuyu gösteriyor."
    if target in src:
        addition = " Bu yükselişin olay terimli tweet'lerden geldiği 5.12 terimsiz duyarlılık bölümünde gösterilmiştir."
        if addition.strip() not in src:
            src = src.replace(target, target + addition)
    return src


def _append_clean_cells(target_cells, src_nb, adapter_fn, keep_outputs=False, md_adapter_fn=None):
    for c in src_nb.cells:
        c_dict = dict(c)
        if c_dict['cell_type'] == 'code':
            c_dict['source'] = adapter_fn(''.join(c_dict['source']))
            if not keep_outputs:
                c_dict['outputs'] = []
                c_dict['execution_count'] = None
        elif c_dict['cell_type'] == 'markdown' and md_adapter_fn is not None:
            c_dict['source'] = md_adapter_fn(''.join(c_dict['source']))
        target_cells.append(nbf.from_dict(c_dict))


def build_teslim_notebook(out_filename='BSM429_Sentiment140_g1_teslim.ipynb'):
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    s01 = os.path.join(repo_root, 'araclar', 'build_nb_01.py')
    s02 = os.path.join(repo_root, 'araclar', 'build_nb_02.py')

    with tempfile.TemporaryDirectory() as tmp_dir:
        nb01 = _build_source_notebook(s01, '01_veri_hazirlik_adim1-3.ipynb', tmp_dir)
        nb02 = _build_source_notebook(s02, '02_konu_modelleme_adim5.ipynb', tmp_dir)

    nb03 = _read_partner_notebook(repo_root, '03_siniflandirma_adim5b-6.ipynb')
    nb04 = _read_partner_notebook(repo_root, '04_anomali_adim8.ipynb')

    cells = []

    # 1) Başlık ve Kısa İçindekiler
    cells.append(nbf.v4.new_markdown_cell("""
# BSM 429 Veri Madenciliği · Proje g1 Tek Teslim Defteri (Sentiment140 Konu Kayması)
**Ders:** Sakarya Üniversitesi · BSM 429 Veri Madenciliği | **Grup / Varyant:** g — *Trend analizi ve konu modelleme* / **g1 — Konu kayması**  
**Veri Kümesi:** Kaggle Sentiment140 (`1.600.000` ham tweet, `training.1600000.processed.noemoticon.csv` / `archive.zip`)  
**Ortam:** Google Colab / Python 3 · `SEED = 42` · Varsayılan `RUN_FULL_GRID = False` *(önbellekli hızlı çalışma)*

> **Gizlilik:** Defter çıktılarında ve görsellerde ham/temsilî tweet metni, `@kullanıcı`, URL ve kullanıcı adı **gösterilmez.** `yerel_kullanim/` ve `powerbi_veri/` klasörleri repoda yer almaz; bu klasörler yoksa ilgili yerel çıktı adımları bilgilendirici mesajla atlanır.

## Kısa İçindekiler
- **Bölüm 0:** Rapor Adımı ↔ Defter Bölümü Tablosu ve Colab / Yerel Çalıştırma Talimatı
- **Bölüm I (`Defter 01` · Adım 1–3):** İş Problemi (`H1`), Ham Veri ve Tarih/Kullanıcı İncelemesi (`EDA`), Veri Kalitesi (`H2`), Örnekleme (`200k / 50k / 15k`), Metin Temizliği, Grup/Zaman Bölmeleri ve Sızıntı Önleme Şeması
- **Bölüm II (`Defter 02` · Adım 5, 4, 7, 9, 10):** Konu Modelleme (`36`-model tarama, kararlılık, `5.3c` isimlendirme, `NMF k=20`, terim izleme, olay/takvim eşleştirme, `k=50`, `5.15` ek bulgu takvim örüntüsü, `5.16` durak/`k` taraması, `5.17` konu–olay eşleşmesi sonucu), OLAP Yıldız Şeması ve Anomali Girdisi (`Adım 4`), Kümeleme (`Adım 7`), Etik (`Adım 9`) ve *"Neye Güvenmiyorum"* (`Adım 10`)
- **Bölüm III (`Defter 03` · Adım 5b, 6, 8b):** Duygu Sınıflandırması (`5`-katlı CV, Lojistik Regresyon, Multinomial NB, Budanmış Karar Ağacı), Metin Madenciliği Etkisi (`Adım 8b`: TF-IDF, n-gram, sözlük boyutu, 5 kelimelik kök/lemma testi) ve Nihai Değerlendirme (`32.751` test kasası, zaman deneyi, `16 Haz` & `17–25 Haz` kayma testleri)
- **Bölüm IV (`Defter 04` · Adım 8):** Günlük Konu Payı Anomali Tespiti (hafta günü artık medyanı + sağlam `z`, `Isolation Forest`, ön kayıtlı gün sınıflandırması ve duyarlılık kontrolleri)
""".strip()))

    # 2) Rapor Adımı <-> Defter Bölümü Tablosu (10 adımın tamamı birleştirilmiş)
    cells.append(nbf.v4.new_markdown_cell("""
## Rapor Adımı ↔ Defter Bölümü Eşleme Tablosu

| Rapor Adımı | Kapsam / İçerik | Defter Bölümü | Durum |
|---|---|---|---|
| **Adım 1–3** | İş problemi (`H1`), EDA, veri kalitesi (`H2`), örnekleme (`200k/50k/15k`), temizlik, grup/zaman bölmeleri, sızıntı akışı | **Bölüm I** (`01_veri_hazirlik_adim1-3`) | Hazır |
| **Adım 4** | OLAP yıldız şeması (`fact_tweet`, `dim_date`, `dim_topic`, `dim_sentiment`), 5 pivot ve `sonuclar/anomali_girdi/` | **Bölüm II → Adım 4** (`02_konu_modelleme_adim5`) | Hazır |
| **Adım 5** | `36`-model tarama, kararlılık, `5.3c` isimlendirme, `5.7–5.8` terim izleme, `k=20` olay eşleştirme, `5.14` `k=50`, `5.15` takvim örüntüsü (ek bulgu), `5.16` durak/`k` taraması, `5.17` eşleşme sonucu | **Bölüm II → Adım 5 (`5.1–5.17`)** | Hazır |
| **Adım 5b** | Duygu sınıflandırması model seçimi (`LR`, `MNB`, budanmış karar ağacı) ve `5`-katlı CV | **Bölüm III** (`03_siniflandirma_adim5b-6`) | Hazır |
| **Adım 6** | Nihai değerlendirme (`32.751` test kasası, bölme duyarlılığı, tekrar ayrımı, zaman deneyi, `Kayma A/B`) | **Bölüm III** (`03_siniflandirma_adim5b-6`) | Hazır |
| **Adım 7** | `cluster_15k` üzerinde SVD-100, K-Ortalamalar ve Ward kümeleme | **Bölüm II → Adım 7** | Hazır |
| **Adım 8** | Günlük konu payı anomali tespiti (`sağlam z` + `Isolation Forest`) | **Bölüm IV** (`04_anomali_adim8`) | Hazır |
| **Adım 8b** | TF-IDF, n-gram `(1–2)`, sözlük boyutu etkisi ve `5` kelimelik İngilizce kök/lemma testi | **Bölüm III → Adım 8b** (`03_siniflandirma_adim5b-6`) | Hazır |
| **Adım 9** | Etik ve mahremiyet değerlendirmesi | **Bölüm II → Adım 9** | Hazır |
| **Adım 10** | *"Neye Güvenmiyorum"* (sınırlılık ve güven değerlendirmesi) | **Bölüm II → Adım 10** | Hazır |
""".strip()))

    # 3) Colab ve Yerel Çalıştırma Talimatı
    cells.append(nbf.v4.new_markdown_cell("""
## Google Colab ve Yerel Çalıştırma Talimatı

1. **Repoyu klonlayın ve bağımlılıkları kurun:**
   ```bash
   git clone <REPO_URL>
   cd <REPO_KLASORU>
   pip install -r requirements.txt
   # Yerel ortamda Bölüm III (Adım 8b kök/lemma) için nltk gerekebilir (Colab'da hazırdır):
   pip install nltk
   ```
2. **Ham arşivi (`archive.zip`) nereye koymalısınız?**  
   Kaggle Sentiment140 arşivini (`archive.zip` veya içinden çıkarılmış `training.1600000.processed.noemoticon.csv`) doğrudan **`BASE_DIR`** kök klasörüne (varsayılan `.`) veya **`BASE_DIR/data/`** altına yerleştirin.
3. **Google Drive bağlama (Colab için):**  
   Aşağıdaki ilk yapılandırma kod hücresinde Drive satırlarının yorumunu kaldırıp `BASE_DIR` yolunu Drive klasörünüze ayarlayın:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   BASE_DIR = '/content/drive/MyDrive/BSM429_Proje'
   ```
4. **`RUN_FULL_GRID` bayrağı:**  
   - Varsayılan **`RUN_FULL_GRID = False`** ayarında Bölüm II için repodaki `sonuclar/` önbelleği kullanılır (`36`-model, kararlılık, keşif `B = 20.000`, `k=50` ve `10` yapılandırmalı durak/`k` taraması yeniden eğitilmeden yüklenir). Bölüm I, III ve IV baştan sona hesaplanır.
   - Tüm taramaları en baştan eğitmek için ilk kod hücresinde **`RUN_FULL_GRID = True`** yapın.
5. **Tahmini süre ve RAM kullanımı:**  
   - **`RUN_FULL_GRID = False` (Tüm 4 Bölüm `01+02+03+04`):** Baştan sona ~**30–35 dakika** (temiz ortam ölçümü: `1.984 sn ≈ 33 dk`; `Bölüm I+II ≈ 3,5 dk`, `Bölüm III 5b/6/8b CV & sözlük taramaları ≈ 29 dk`, `Bölüm IV ≈ 21 sn`), en yüksek bellek kullanımı ~**1,80–2,0 GB RAM** (`1,6M` ham CSV yüklenirken oluşan tepe nokta; Colab ücretsiz 12 GB RAM sınırı içinde kalır).
   - **`RUN_FULL_GRID = True`:** ~**50–65 dakika** (ek `36`-model, `3×%80` kararlılık, keşif `B = 20.000`, `k=50` ve `10` yapılandırmalı tarama eğitimleri nedeniyle).
""".strip()))

    # 4) Bölüm I (01) -> Bölüm II (02) -> Bölüm III (03) -> Bölüm IV (04)
    cells.append(nbf.v4.new_markdown_cell("---\n# BÖLÜM I · Defter 01: Veri Hazırlığı (Adım 1–3, Dondurulmuş)"))
    _append_clean_cells(cells, nb01, _adapt_01_cell, keep_outputs=False)

    cells.append(nbf.v4.new_markdown_cell("---\n# BÖLÜM II · Defter 02: Konu Modelleme, OLAP, Kümeleme, Etik ve Sınırlılıklar (Adım 5, 4, 7, 9, 10)"))
    _append_clean_cells(cells, nb02, _adapt_02_cell, keep_outputs=False)

    cells.append(nbf.v4.new_markdown_cell("---\n# BÖLÜM III · Defter 03: Duygu Sınıflandırması, Değerlendirme ve Metin Madenciliği (Adım 5b, 6, 8b)"))
    _append_clean_cells(cells, nb03, _adapt_03_04_cell, keep_outputs=False)

    cells.append(nbf.v4.new_markdown_cell("---\n# BÖLÜM IV · Defter 04: Günlük Konu Payı Anomali Tespiti (Adım 8)"))
    _append_clean_cells(cells, nb04, _adapt_03_04_cell, keep_outputs=False, md_adapter_fn=_adapt_04_markdown)

    nb_out = nbf.v4.new_notebook()
    nb_out['cells'] = cells
    nb_out['metadata'] = {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.10'},
    }

    out_path = os.path.join(repo_root, out_filename)
    with open(out_path, 'w', encoding='utf-8') as f:
        nbf.write(nb_out, f)

    print(
        f"Teslim defteri oluşturuldu: {out_filename} | Toplam hücre={len(cells)} "
        f"(Başlık=3+4 ayırıcı, 01={len(nb01.cells)}, 02={len(nb02.cells)}, 03={len(nb03.cells)}, 04={len(nb04.cells)})"
    )
    return out_path


if __name__ == '__main__':
    build_teslim_notebook()
