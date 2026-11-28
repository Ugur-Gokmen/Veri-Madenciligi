# KARARLAR.md · BSM 429 g1 (Sentiment140) · Dondurulmuş ve açık kararlar

> Bu dosya sohbet/ajan oturumlarında verilen kararların tek yerde toplanmış halidir. Plan dosyasındaki öneriler ile bu dosya çelişirse **bu dosya geçerlidir.**
> Sayılar ajanın çıktısından alınmıştır (`user_gid` alfabetik deterministik düzeltmesi sonrası kesinleşen değerler). `01_veri_hazirlik_adim1-3.ipynb` çalışınca README'deki sağlama tablosuyla karşılaştırın; tutmuyorsa ilerlemeyin.
> Her karar için sunumda **kendi cümlelerinizle** "neden" demeniz gerekir. Gerekçe sütununu kendiniz doldurun/düzeltin.

---

## 0. Proje
- Ders: BSM 429 Veri Madenciliği · Katalog g "Trend analizi ve konu modelleme" · Varyant **g1 (konu kayması)** · Veri: Sentiment140 (1,6M tweet, 6 Nisan–25 Haziran 2009)
- Hedef: `target` (0 = olumsuz, 4 = olumlu; defterlerde `y`: 0/1)
- Teslim: PDF rapor, çalıştırılabilir Colab `.ipynb` (tek defter), `.pbix` Power BI, 10 dk sunum, yapay zekâ kullanım beyanı

## 1. Veri ve örnekleme (DONDURULDU)
| Karar | Değer |
|---|---|
| Tekrar silme | `ids` ve `text` tekrarları silinir: 1.600.000 → 1.581.466 satır |
| Kullanıcı sınırı | Kullanıcı başına en çok 5 tweet → 1.206.385 satır |
| Gün sınırı | Günde en çok 5.000 tweet (güne göre tabakalı) |
| **Ana alt küme** | **213.998 satır**, 48 günün tamamı, 184.052 benzersiz kullanıcı |
| İç içe alt örnekler | Konu taraması 49.993 (temiz 49.862: 39.889 eğitim / 9.973 held-out), kümeleme 14.981 |
| Çıkarılan sütunlar | `flag` (tek değerli), `ids` (kimlik), `user` (yalnızca alfabetik sıralı anonim tamsayı `user_gid` kalır) |
| Rastgelelik | `random_state=42`, tüm bölmeler yeniden üretilebilir |

**Neden:** günlük konu payı için her güne yeterli tweet, bot hesapların konuları şişirmesini engelleme, Colab süresi.

## 2. Zaman ve etiket gerçekleri (bunları bilmeden yorum yazmayın)
- Yalnızca 48 farklı gün var, 33 gün eksik (örn. 8–16 Nisan, 22–30 Nisan, 8–13 Haziran, 24 Mayıs). **Boşlukları doldurmayın.**
- 23 Mayıs, 25 Mayıs ve 27 Mayıs günlerinde 1.000'den az tweet var (169, 169, 841 ham).
- **17–25 Haziran %100 olumsuz**, 16 Haziran %34 olumlu, 6 Nisan–15 Haziran ≈ %58–60 olumlu. Etiket zamana göre dengeli değil.
- Etiket büyük olasılıkla emoticon kuralıyla otomatik üretilmiş (insan etiketi değil). Başarının tavanı vardır, raporda yazılacak.
- Saat dilimi PDT. Tarih ayrıştırması "followfriday" Cuma kontrolüyle doğrulandı (Cuma %0,667, Perşembe %0,076).

## 3. Temizlik (DONDURULDU)
- Bölmeden **önce** (satır bazlı, güvenli): HTML açma, URL (`https?://` ve `www.`) ve `@bahsetme` silme, küçük harf, tekrar silme, tarih ayrıştırma.
- İki ayrı metin: `text_clf` (sınıflandırma, olumsuzlama korunur: `n't` → `not`) ve `text_topic` (konu modeli, yalnızca harf).
- `text_clf` boş kalan 502 satır atıldı → **temiz ana küme 213.496 satır** (atılanlarda olumlu oranı %48,6, genel orana yakın).
- Bölmeden **sonra** (yalnızca eğitim katında öğrenilir): TF-IDF sözlüğü ve idf, `min_df`/`max_df`, SVD, öznitelik seçimi, ölçekleme. Hepsi `Pipeline` içinde.

## 4. Bölme stratejisi (DONDURULDU)
Sınıflandırma yalnızca **6 Nisan–15 Haziran (163.599 temiz satır)** üzerinde kurulur.

| Küme | Satır | Olumlu oranı | Not |
|---|---|---|---|
| Ana eğitim + 5 katlı GroupKFold (%80) | 130.848 | %58,27 | kullanıcıya göre gruplu |
| Ana test kasası (%20) | 32.751 | %58,29 | **en sonda, bir kez** |
| Zaman deneyi eğitim (6 Nis–31 May) | 118.716 | %58,06 | |
| Zaman deneyi test (1–15 Haz) | 44.883 | %58,84 | (b): eğitimde görünen kullanıcılar çıkarılmış 39.330 satır |
| Kayma testi A (16 Haz) | 4.989 | %34,16 | (b): yeni kullanıcılar 4.387 |
| Kayma testi B (17–25 Haz) | 44.908 | %0,00 | (b): yeni kullanıcılar 40.086 |

- Eğitim ile test arasında ortak kullanıcı **0** (kontrol edildi). Zaman deneyinde 5.553 test tweet'i eğitim döneminde de görünen kullanıcılardan; ikisini de raporlayın ((a) tam, (b) yeni kullanıcılar).
- **Kayma testi B tek sınıflıdır**: yalnızca "negatif tanıma oranı (özgüllük)" ölçer. Doğruluk, F1 veya AUC diye raporlamayın.
- Bayrak sütunları (CSV'de metin değil yalnızca bayrak): `in_time_train_user`, `in_main_train_user`, `dup_in_main_train`, `dup_in_time_train`.
- Birebir aynı `text_clf` bulunan tweet sayısı: temiz ana kümede 3.663 (%1,72). Testte eğitimde aynısı bulunan: ana test 731 (%2,23), zaman testi 844 (%1,88), kayma A 81, kayma B 535. Başarıyı "eğitimde aynısı var / yok" diye ayrı raporlayın.

**Neden:** kullanıcıya göre bölme (aynı kişinin tweet'leri iki tarafa düşmesin), zaman deneyi (geleceğe genelleme), 16–25 Haziran'ın tek sınıflı olması test kümesini bozacağı için ayrı tutulur.

## 5. SIZINTI KURALLARI (puan kaybettiren hatalar, pazarlık yok)
1. Önce böl, sonra öğren. Öğrenen her adım (TF-IDF, SVD, seçim, ölçekleme, hiperparametre) yalnızca eğitim katında, `Pipeline` içinde.
2. Test kümesine yalnızca `transform`. Test kasası en sonda, **bir kez**.
3. Her öznitelik için: "bu bilgi tahmin anında elimizde olur mu?"
4. Doğruluk tek ölçüt olarak raporlanmaz: karışıklık matrisi, makro-F1, duyarlılık/kesinlik, ROC-AUC ve çoğunluk sınıfı taban çizgisi birlikte.
5. Taban çizgisi örnekleme sonrası ölçülen sınıf oranına göre hesaplanır (6 Nis–15 Haz için ≈ %58 olumlu).
6. Her ön işleme kararı "çünkü ..." gerekçesiyle yazılır.

## 6. Sınıflandırma, değerlendirme, metin madenciliği (Adım 5b, 6, 8b)
**Sorumlu: ekip arkadaşı.** Yalnızca Adım 1–3 çıktılarına bağlıdır (konu modeline bağlı değil).
- Modeller: lojistik regresyon + çok terimli Naive Bayes (TF-IDF); isteğe bağlı budanmış karar ağacı (300–500 terimlik sınırlı sözlük, derinlik doğrulama/CV ile, `export_text` kuralı). SVM ve sinir ağı kullanılmaz (derste anlatılmadı).
- Açıklanabilirlik şartı: en az bir model için "şu durumda şunu diyor, çünkü ..." kuralı veya ağırlığı.
- Değerlendirme: gruplu 5 katlı CV (ortalama ± std), karışıklık matrisi, ROC/AUC, model karşılaştırması, bölme duyarlılığı tablosu (rastgele / kullanıcıya göre / zamana göre), en emin yanlışların incelenmesi.
- Metin madenciliği (8b): TF-IDF anlatımı, n-gram (1–2), durak/kök etkisi, sözlük boyutu ↔ başarı tablosu, İngilizce'de 5 kelimelik kök/lemma testi.
- **Karar bekleyen (sizin):** karar ağacı eklenecek mi (öneri: evet), açıklanabilir model hangisi.

## 7. Konu modelleme (Adım 5, g1) · sorumlu: siz
- 36 modelli ızgara: k = 5, 8, 10, 15, 20, 30 × LDA (batch, max_iter=20) / NMF × 3 durak listesi.
- Durak listeleri (donduruldu): minimum (34 kelime), standart (sklearn 318, aynen), genişletilmiş Twitter (412; standart − {bill, fire, system, cry, show} + yalnızca belge sıklığına/Twitter artefaktlarına göre seçilmiş dolgular, **etiket bilgisi kullanılmadı**). `min_df=10`, `max_df=0.50`, sözlük 3.282 / 3.067 / 2.980.
- LDA girdisi sayım matrisi, NMF girdisi TF-IDF. Perplexity yalnızca LDA'da, **yalnızca aynı durak listesi içinde** yorumlanır; NPMI ve perplexity listeler arasında doğrudan karşılaştırılamaz.
- Kararlılık (k=20): NMF'nin tohum (0,83) ve veri alt örneği (0,61) kararlılığı LDA'dan (0,10 / 0,36) belirgin yüksek. Konu bazında: k=20'de 18/20 konu kararlı (≥0,5); kararsız: 18 ve 19.
- **Çalışma adayı: NMF · genişletilmiş · k=20**; k=30 yedek. **Final model henüz SEÇİLMEDİ** (bağımsız isimlendirme bekleniyor).
- Konu payı: zaman serisinde birincil ölçü **yumuşak pay** (satır-normalize ağırlıkların günlük ortalaması, `topic_id != -1`); OLAP'ta **sert argmax** + `w_max` + `belirgin` bayrağı (`w_max ≥ 0,5`, eşik sabit). Boş belgeler `topic_id = -1` ("Konu Atanamadı", ayrı seri, sınıf kırılımıyla).
- İsimlendirme: iki kişi bağımsız, dört kategori (isimli konu / ruh hali-rutin / tekrar / bulgu değildir). İsimlendirme dosyaları tweet metni içerdiği için `yerel_kullanim/` klasöründe kalır.

## 8. Olay eşleştirme (DONDURULDU, değiştirilmeyecek)
- Olaylar: Anneler Günü (10 Mayıs), BGT finali (30 Mayıs), İran seçimi (yalnızca 14 Haziran ve sonrası), NBA finalleri (4–7 ve 14 Haziran), Babalar Günü (21 Haziran, komşular yalnızca 17–25 Haziran bloğundan). **Memorial Day listeden çıkarıldı** (23 Mayıs 169, 24 Mayıs 0, 25 Mayıs 169 tweet: test edilemez).
- Kriter: olay günü payının gün içi bootstrap %95 alt sınırı > komşu (±7 gün, olay günü hariç, ≥1.000 tweet'li günler) payının gün bazlı bootstrap %95 üst sınırı; oran raporlanır; komşu gün sayısı < 5 ise "güvenilmez"; konu eşleşmesinde yumuşak pay **ve** argmax tanımlarının ikisi de sağlanmalı (yalnızca biri → "tanıma duyarlı"); her olay için önceden "beklenen konu" yazılır ve konu ismi olayla anlamsal olarak ilişkili olmalı (ikimiz onaylarız); duygu karışımı kontrolü (olumlu/olumsuz ayrı).
- Keşif (listede olmayan konular, örn. "Jon & Kate"): "sonradan keşfedilen, önceden kaydedilmemiş" diye ayrı raporlanır, zorunlu iki eşleşmeye sayılmaz. Holm düzeltmesi.
- Konu modelinden bağımsız olay terimi izleme yapıldı (bootstrap B=2000: en küçük p değeri 0,0005'tir, bu bir taban değerdir, "p = 0,0005" diye yazmayın): Anneler Günü, Babalar Günü, BGT finali ve NBA 14 Haziran eşleşti; İran seçimi eşleşmedi (hacim çok düşük). Bunlar **terim** eşleşmesidir, **konu** eşleşmesi değildir.

## 9. Diğer adımlar
- Adım 4 OLAP: tane = bir tweet, yıldız şeması (olgu tweet; boyutlar tarih, konu, duygu; **kullanıcı boyutu yok**). Power BI için fact/dim CSV'leri. Final model seçilince yapılır.
- Adım 8 anomali: **uygulanacak** (günlük konu payı, haftanın günü etkisi çıkarılarak). Konu serileri temiz çıkmazsa gerekçeli "uygulamadım" paragrafına dönülebilir (karar o zaman).
- Adım 7 kümeleme: SVD'li TF-IDF üzerinde k-ortalamalar + hiyerarşik, her kümeye tek cümlelik tarif, siluet düşükse bunu yazın.
- Adım 9 etik ve Adım 10 rapor/sunum birlikte yapılır. "Neye güvenmiyorum" bölümü zorunlu.

## 10. Gizlilik ve çalışma kuralları
- **Repoda tweet metni, ham veri, kullanıcı adı yok.** `.csv`, `archive.zip`, `data_processed/`, `yerel_kullanim/` git'e girmez (`sonuclar/` altındaki özet metrik CSV'leri hariç; onlarda da tweet metni/kullanıcı yoktur).
- Rapor/sunum/defter çıktısında kullanıcı adı ve ham tweet gösterilmez; örnek gerekiyorsa kısaltılmış, `@` ve URL temizlenmiş, mümkünse parafraz.
- Her kişi **kendi defterinde** çalışır (`01` dondurulmuş, `02` Adım 5, `03` sınıflandırma). Kendi dalınızda (branch) çalışın, `main`'e yalnızca kendi dosyanızı birleştirin.
- Emin olmadığınız açıklamayı rapora kesin cümle olarak yazmayın.
- Raporun sonuna: yapay zekâ kullanım beyanı + kim hangi adımı yürüttü notu. Sunumda her hücreyi açıklayabilmelisiniz.

## 11. Açık kararlar
| # | Karar | Durum |
|---|---|---|
| 1 | Final konu modeli (NMF k=20 mi k=30 mu) | isimlendirme bekleniyor |
| 2 | Karar ağacı eklensin mi (Adım 5b) | öneri: evet, küçük sözlükle |
| 3 | Anomali (Adım 8) uygulanacak mı | uygulanacak, konu serisine göre gözden geçirilir |
| 4 | Tek teslim defterini kim birleştirecek | öneri: Adım 5 sahibi |
