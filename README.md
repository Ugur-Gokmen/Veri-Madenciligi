# BSM 429 Veri Madenciliği · Proje g1 (Sentiment140 Konu Kayması)

Bu repo Sakarya Üniversitesi BSM 429 dersi Katalog g ("Trend analizi ve konu modelleme") **g1 — Konu Kayması** dönem projesi için hazırlanmıştır.
Amaç, 6 Nisan–25 Haziran 2009 tarihli Sentiment140 (`1,6M` tweet) verisinde konu dağılımlarının zaman içindeki kaymasını ve takvim olaylarıyla eşleşmesini incelemektir.
Aynı veri üzerinde sonraki dönemde görülen `16–25 Haziran` duygu rejimi kayması altında duygu sınıflandırmasının genelleme davranışı da ayrıştırılarak değerlendirilir.
Tekrar üretilebilirlik için tüm örnekleme, metin temizliği, kullanıcıya göre gruplu bölme ve sızıntı bayrakları deterministik (`SEED=42`) olarak ayrı bir hazırlık defterinde dondurulmuştur.
Analiz ve sınıflandırma defterleri ortak `data_processed/` katmanını salt okunur kullanarak paralel çalışmayı ve tek teslim defterinde birleşmeyi kolaylaştırır.

> Tüm dondurulmuş ve açık proje kararları için [KARARLAR.md](KARARLAR.md) dosyasına bakın.

---

## Klasör Yapısı

```text
├── 01_veri_hazirlik_adim1-3.ipynb   # Adım 1–3, örnekleme, bölmeler, bayraklar (DONDURULMUŞ)
├── 02_konu_modelleme_adim5.ipynb    # Adım 5: 36-model tarama, kararlılık, terim izleme (BEN)
├── 03_siniflandirma_adim5b-6.ipynb  # [AYRILMIŞ YER] Adım 5b, 6, 8b (EKİP ARKADAŞI)
├── araclar/                         # Defter üreteci ve çalıştırıcı yardımcı betikler
│   ├── build_nb_01.py
│   ├── build_nb_02.py
│   └── exec_notebook.py
├── sonuclar/                        # Repoda tutulan özet metrik CSV'leri ve grafikler (.png)
├── data_processed/                  # [GİT DIŞI] 01 tarafından üretilen ara CSV'ler
├── yerel_kullanim/                  # [GİT DIŞI] İsimlendirme CSV'leri (temsilî tweet içerir)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Kurulum ve Çalıştırma Sırası

1. **Ham veriyi yerleştirin:** Kaggle Sentiment140 dosyasını (`archive.zip` veya içindeki `training.1600000.processed.noemoticon.csv`) proje kök klasörüne (veya `data/` altına) koyun.
2. **Ortamı hazırlayın:** Yerel ortam için `pip install -r requirements.txt` çalıştırın. *(Not: Google Colab ortamında önceden kurulu paket sürümleri `requirements.txt` içindeki sabit sürümlerden küçük farklılıklar gösterebilir.)*
3. **Defter 01 (`01_veri_hazirlik_adim1-3.ipynb`):** Baştan sona çalıştırın. `data_processed/` altındaki ara CSV dosyalarını ve `sonuclar/` içindeki EDA/sızıntı görsellerini deterministik biçimde üretir.
4. **Defter 02 (`02_konu_modelleme_adim5.ipynb`):** `01` çıktılarının varlığını ve satır sayılarını başında otomatik doğrular, ardından yalnızca okuyarak Adım 5 çıktılarıyla devam eder. Varsayılan **`RUN_FULL_GRID = False`** ayarı `sonuclar/` önbelleğini kullanarak defteri hızlı çalıştırır (`True` yapılırsa 36 modelli taramayı baştan koşar).
5. **Defter 03 (ekip arkadaşı):** `data_processed/` içindeki bölünmüş CSV'leri (`clf_main_6apr_15jun.csv`, `shift_jun16.csv`, `shift_jun17_25.csv`) salt okunur kullanarak Adım 5b/6/8b sınıflandırma defterini çalıştırır.

---

## Sağlama Tablosu (`01_veri_hazirlik_adim1-3.ipynb` Beklenen Çıktıları)

Defter `02` ve `03` çalışmaya başlamadan önce `data_processed/` çıktıları aşağıdaki sayılarla birebir eşleşmelidir:

| Çıktı / Alt Küme | Dosya | Beklenen Satır Sayısı | Not |
|---|---|---:|---|
| Ana alt küme | `master_200k.csv` | **213.998** | 48 gün, `184.052` benzersiz `user_gid` |
| Konu taraması alt örneği | `topic_50k.csv` | **49.993** | Temiz `text_topic`: `49.862` (`39.889` / `9.973`) |
| Kümeleme alt örneği | `cluster_15k.csv` | **14.981** | Adım 7 için ayrılmış alt örnek |
| Temiz ana küme | `prep_all_200k.csv` | **213.496** | Boş `text_clf` (`502`) elendikten sonra |
| 6 Nis–15 Haz ana sınıflandırma | `clf_main_6apr_15jun.csv` | **163.599** | İki sınıflı ana havuz |
| └─ Ana eğitim + 5-kat CV (`%80`) | `clf_main_6apr_15jun.csv` | **130.848** | `split_user == 'train_val'`, 0 kullanıcı çakışması* |
| └─ Ana test kasası (`%20`) | `clf_main_6apr_15jun.csv` | **32.751** | `split_user == 'test'`, en sonda 1 kez* |
| └─ Zaman deneyi eğitim (`6 Nis–31 May`) | `clf_main_6apr_15jun.csv` | **118.716** | `split_time == 'time_train'` |
| └─ Zaman deneyi test (`1–15 Haz`) | `clf_main_6apr_15jun.csv` | **44.883** | `(b)` yeni kullanıcılar: `39.330` |
| Kayma testi A (`16 Haz`) | `shift_jun16.csv` | **4.989** | İki sınıflı (`%34,16` olumlu); `(b)` `4.387` |
| Kayma testi B (`17–25 Haz`) | `shift_jun17_25.csv` | **44.908** | `%100` olumsuz (negatif tanıma); `(b)` `40.086` |

> \*`user_gid` kimliği girdi sırasından bağımsız olması için **benzersiz kullanıcı adlarının alfabetik sıralanmasıyla (`0..N-1`)** deterministik üretilmiştir. Bu düzeltme `GroupShuffleSplit` sıra indeksini güncellediği için önceki `sort=False` taslak değerleri (`130.872 / 32.727`) `130.848 / 32.751` olarak kesinleşmiştir.

### Sağlama Özeti (`01` Güncel Çıktı Doğrulaması)

| Dosya (`data_processed/`) | Satır Sayısı | `sum(user_gid)` | `sum(y)` |
|---|---:|---:|---:|
| `master_200k.csv` | **213.998** | `19.710.005.322` | `97.279` |
| `topic_50k.csv` | **49.993** | `4.604.455.936` | `22.622` |
| `cluster_15k.csv` | **14.981** | `1.385.233.897` | `6.819` |
| `prep_all_200k.csv` | **213.496** | `19.661.908.223` | `97.035` |
| `clf_main_6apr_15jun.csv` | **163.599** | `15.090.440.928` | `95.331` |
| `shift_jun16.csv` | **4.989** | `457.814.876` | `1.704` |
| `shift_jun17_25.csv` | **44.908** | `4.113.652.419` | `0` |

- **Doğrulanan Çalışma Ortamı Sürümleri:** `Python 3.10.11` · `pandas 2.3.3` · `numpy 2.2.6` · `scikit-learn 1.7.2` · `scipy 1.15.3` · `matplotlib 3.10.9` (`SEED = 42`).
- **Uyarı:** Farklı sürümlerde satır sayıları tutarsa da `sum(user_gid)` tutmuyorsa durup yazın.

---

## Gizlilik ve Veri Yönetimi Kuralları

- **Repoda ham veri, tweet metni ve kullanıcı adı bulunmaz:** `archive.zip`, `*.csv`, `data/`, `data_processed/` ve `yerel_kullanim/` `.gitignore` ile hariç tutulur.
- `sonuclar/` klasörü yalnızca **sayısal metrik tabloları, üst kelimeler, günlük toplamlar ve görseller (`.png`)** içerir; hiçbir satırda kullanıcı adı, `user_gid` veya tweet metni yer almaz.
- Konu isimlendirme dosyaları temsilî temiz tweet içerdiğinden repoya kesinlikle eklenmez (`yerel_kullanim/`).

---

## Dosya Sahipliği ve İş Bölümü

| Dosya | Sorumlu | Durum / Kural |
|---|---|---|
| `01_veri_hazirlik_adim1-3.ipynb` | Ortak (Dondurulmuş) | **DONDURULMUŞ** — Grup onayı olmadan değiştirilmez |
| `02_konu_modelleme_adim5.ipynb` | Adım 5 Sahibi (**Ben**) | Konu modelleme, olay eşleştirme, OLAP hazırlığı |
| `03_siniflandirma_adim5b-6.ipynb` | Sınıflandırma Sahibi (**Ekip Arkadaşım**) | Adım 5b, 6 ve 8b çalışmaları kendi dalında yürütülür |
| `KARARLAR.md` | Proje Ekibi | Yalnızca grup kararlarıyla güncellenir |
