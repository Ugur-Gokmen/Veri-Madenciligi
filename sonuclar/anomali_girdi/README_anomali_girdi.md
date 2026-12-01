# Anomali Tespiti (Adım 8) Girdi Dosyaları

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
   - **Yöntem:** Referans saat profili $q_h^{\text{ref}}$, veri kümesinde `24/24` PDT saat kapsamına sahip **`9` tam günün** (`2009-05-30, 2009-06-01, 2009-06-02, 2009-06-06, 2009-06-15, 2009-06-16, 2009-06-17, 2009-06-19, 2009-06-20`) saat dağılımlarının ortalamasıdır. `aktif_saat_sayisi >= 6` olan günlerde her saatin ortalaması bu referans profile göre yeniden ağırlıklandırılır.
   - **Neden `< 6` saat olan günlerde `NaN` bırakıldı?** `aktif_saat_sayisi < 6` olan `15` günde günün `<%25`'i gözlenmiştir; `1–5` saatten tam 24 saatlik gün profiline kestirim yapmak aşırı örnekleme varyansı ve saatlik yanlılık üreteceğinden bu günlerin konu payları kasıtlı olarak **`NaN`** bırakılmıştır.

3. **`dim_date.csv`** (`48` gün × `14` sütun)
   - `aktif_saat_sayisi`: O gün en az 1 tweet gözlenen PDT saat sayısı (`0–23`).
   - `kismi_gun_bayragi`: `aktif_saat_sayisi <= 12` ise `1`, aksi hâlde `0`.
   - `kucuk_gun_bayragi`: `toplam_tweet < 1000` ise `1` (`23, 25, 27 Mayıs` — hepsinde `aktif_saat_sayisi = 1`).
   - `blok_17_25_bayragi`: `17–25 Haziran 2009` dönemi için `1`.
   - `olay_gunu_bayragi`, `olay_adi`: Dondurulmuş takvim olay günleri.

## Kritik Veri Kalitesi ve Artefakt Uyarıları
- **`17–25 Haziran` Rejim Kayması:** Bu `9` günlük blok **`%100 olumsuz (y=0)`** etiketlidir ve bir veri toplama artefaktıdır; anomali dedektöründe olası kırılma tespit edildiğinde veri toplama artefaktı olarak etiketlenmelidir (`blok_17_25_bayragi == 1`).
- **Saat Kapsamı Kısıtı:** Birçok günde veri toplama tüm 24 saati kapsamaz (`kismi_gun_bayragi == 1`, toplam `27/48` gün). Haftanın günü etkisi arındırması sonrası hem `ham` hem `saat_std` serileri üzerinde hassasiyet kontrolü yapılması önerilir.
- **Üretim Kaynağı:** Tüm değerler `01_veri_hazirlik_adim1-3.ipynb` (`213.496` temiz tweet) ve `02_konu_modelleme_adim5.ipynb` (`NMF k=20`, `topic_50k` eğitimli, `Genişletilmiş Twitter` durak listesi, `.transform` ile) çıktılarından türetilmiştir.
