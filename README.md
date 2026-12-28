# FET445 Veri Madenciliği Final Projesi — Gelir Sınıflandırması (Census-Income KDD)

**Soru:** Demografik ve istihdam bilgileri, çalışma çağındaki (≥ 16 yaş) bir kişinin yıllık gelirinin 50.000 $'ı aşıp aşmadığını öngörebilir mi; lojistik regresyon, k-NN ve karar ağacı bu görevde nasıl karşılaştırılır?

| | |
|---|---|
| **Rota** | Sınıflandırma |
| **Veri seti** | [Census-Income (KDD)](https://archive.ics.uci.edu/dataset/117/census+income+kdd), UCI ML Repository, CC BY 4.0 |
| **Ekip** | DataMiners |
| **Rapor** | `report/BeratEfeNamlı_24040301001_IsmailHakkiOruc_23040301184_DataMiners_FET445_ProjectReport.pdf` |
| **Sunum** | (https://www.youtube.com/watch?v=7vFzz5Q1TwM) · `video/BeratEfeNamlı_24040301001_IsmailHakkiOruc_23040301184_DataMiners_FET445_Presentation.pptx` |

## Ekip

| Ad Soyad | Öğrenci No | Öznitelik seçim yolu | Not defteri |
|----------|-----------|----------------------|-------------|
| Berat Efe NAMLI | 24040301001 | B: filtre (karşılıklı bilgi) + SVD | 3, 4 |
| İsmail Hakkı ORUÇ | 23040301184 | A: gömülü (L1 / Lasso) | 1, 2 |

Not defteri 1 (veri ve EDA) ortak adımdır; not defteri 4 iki yolu birleştirir.

### Kod sorumlulukları

| Dosya | Sorumlu |
|-------|---------|
| `src/ismail_secim_l1.py`, not defterleri 1 ve 2 | İsmail Hakkı ORUÇ |
| `src/berat_secim_mi.py`, not defterleri 3 ve 4 | Berat Efe NAMLI |
| `src/config.py`, `load.py`, `features.py`, `evaluate.py`, `data_dictionary.py` | Ortak: iki yol da aynı veri, ön işleme ve değerlendirme kodunu kullanır |

## Kurulum

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.13 ile test edildi. Rastgele tohum: `SEED = 42` (`src/config.py`).

## Verinin edinilmesi

Ek bir işlem gerekmez. Veri seti depoda `data/census-income-kdd.zip` olarak bulunur (UCI'nin özgün arşivi, değiştirilmemiş, CC BY 4.0). İlk not defteri çalıştığında `src/load.py` arşivi `data/raw/` altına otomatik açar (~155 MB, depoya konmaz).

Arşiv eksikse [UCI sayfasından](https://archive.ics.uci.edu/dataset/117/census+income+kdd) indirip aynı adla `data/` klasörüne koyun.

| Dosya (ZIP içinde) | İçerik |
|--------------------|--------|
| `census-income.data` | Eğitim: 199.523 satır |
| `census-income.test` | Nihai test: 99.762 satır (yalnızca en sonda kullanılır) |
| `census-income.names` | Sütun tanımları |

Veri sözlüğü: `results/tables/data_dictionary.csv` ve raporun Ek A bölümü.

## Çalıştırma sırası

Notebook'ları `notebooks/` klasöründen sırayla çalıştırın:

| # | Notebook | İçerik |
|---|----------|--------|
| 1 | `IsmailHakkiOruc_23040301184_DataMiners_FET445_1.ipynb` | Veri tanıtımı, veri sözlüğü, EDA (12 şekil), tekrar/sızıntı kontrolü, popülasyon kararı, bulgular tablosu |
| 2 | `IsmailHakkiOruc_23040301184_DataMiners_FET445_2.ipynb` | Seçim yolu A (L1): Dummy, LR, NB, AdaBoost, Voting + karşılaştırma tablosu, tek seferlik test (≈ 50–60 dk) |
| 3 | `BeratEfeNamli_24040301001_DataMiners_FET445_3.ipynb` | Seçim yolu B (karşılıklı bilgi + SVD): Dummy, k-NN, DT, RF, HistGB + karşılaştırma tablosu, tek seferlik test (≈ 75 dk) |
| 4 | `BeratEfeNamli_24040301001_DataMiners_FET445_4.ipynb` | Ekip tablosu, en iyi kombinasyon, öznitelik önemi, hata, çakışma ve adalet analizi (kayıtlı test tahminlerinden; ≈ 5 dk) |

Not defterleri, onları yazan üyenin adıyla adlandırılır. Veri sözlüğünü yeniden üretmek için: `python -m src.data_dictionary`.

Tablolar `results/tables/`, şekiller `results/figures/` altına yazılır.

## Ortak prosedür

İki üye de aynı veri temelini kullanır (`src/load.py`, `src/features.py`):

- **Popülasyon:** yaş ≥ 16; eğitimdeki birebir tekrarlar atılır, testte korunur (138.669 eğitim, 74.861 test satırı).
- **Eksik değerler:** kategoriklerde ayrı "Missing" kategorisi; "Not in universe" kendi kategorisi olarak kalır.
- **Türetilen öznitelikler:** `net_capital`, `has_capital_gain`, `has_dividends`, `full_year_worker`, `is_us_born`, `parent_foreign_born`.
- **Dönüşümler:** parasal sütunlarda işaretli log1p + standartlaştırma, diğer sayısallarda standartlaştırma, eğitimde sıralı kodlama, az düzeyli kategoriklerde one-hot, çok düzeyli 7 sütunda çapraz uydurmalı target encoding. Sonuç: 156 öznitelik.

## Değerlendirme protokolü (özet)

- Nihai test: UCI'nin hazır `census-income.test` dosyası, yalnızca en sonda **bir kez**.
- Eğitimde 5 katlı tabakalı ÇD (`src/evaluate.py: CV`); tüm modeller aynı katmanlarda.
- Eksik değer atama, ölçekleme, kodlama, boyut indirgeme ve yeniden örnekleme **Pipeline içinde**.
- `instance_weight` modelde kullanılmaz; 1995'te tamamen boş olan 4 göç sütunu çıkarılır.
- Ortak 4 ölçüt: **PR-AUC (birincil)**, ROC-AUC, F1, dengeli doğruluk (ortalama ± std); her üye farklı öznitelik seçim tekniği kullanır, seçim Pipeline içindedir.

## Depo yapısı

```
├── data/            census-income-kdd.zip (veri seti)
├── src/             ortak: config, load, features, evaluate, data_dictionary · üyeye özel: ismail_secim_l1, berat_secim_mi
├── notebooks/       numaralı notebook'lar
├── results/         tablolar ve şekiller
├── report/          ProjectOutline.pdf, ProjectReport.pdf
└── video/           Presentation.pptx (sunum), Presentation.mp4 (video)
```

## Teslim

- Dosya adları: `<ÖğrenciAdı>_<ÖğrenciNo>_<GrupAdı>_FET445_...`. Ad, teslim eden üyenin (notebook'larda yazan üyenin) adı olur; boşluksuz ve Türkçe karakter olmadan yazılır.
- Tüm teslimler GitHub'a yüklenir. Ayrıca **tek bir ZIP dosyası** olarak ekibin **her üyesi** tarafından ALMS'ye ayrı ayrı yüklenir. Yalnızca ALMS'deki dosyalar notlandırılır.

## Atıf

[1] T. Lane ve R. Kohavi, "Census-Income (KDD)," UCI Machine Learning Repository, 2000. doi: 10.24432/C5N30T.
