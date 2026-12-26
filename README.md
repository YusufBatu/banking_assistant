# Bankacılık Ücret ve Komisyon Asistanı

Resmi banka ücret ve komisyon tarifesi PDF'lerini işleyen, yapılandırılmış finansal kayıtlar çıkaran, `BILGEM-AI/Bilge-embedding-1B` ve BM25 ile hibrit arama yapan, kaynak dayanaklı ve deterministik (LLM-bağımsız) Türkçe bankacılık ücret bilgi sistemi.

> **Bilge ile geliştirilmiştir** — [Bilge lisansı ve atıf koşulları](https://bilge.gov.tr/license).

Bu depodaki proje kodu [MIT lisansı](./LICENSE) altındadır. Bilge-embedding-1B model ağırlıkları MIT kapsamına dahil değildir; model kendi resmi `bilge-community-1.0` lisansına tabidir.

## Proje Özeti

Bankacılık Ücret ve Komisyon Asistanı, yüklenen banka tarifesi PDF'lerinden finansal ücret kayıtları çıkarır; doğal dil sorgularını semantik ve anahtar kelime aramasıyla ilgili kayıtlara bağlar. Yanıtlar tutarları üretken bir dil modeline hesaplatmaz: ücret alanları yapılandırılmış kayıtlardan gelir, kaynak belge ve PDF sayfası gösterilir. Kanıt bulunamadığında sistem açıkça yanıt vermez; karşılaştırmada eşleşme koşulları doğrulanamıyorsa fark hesaplamaz.

### Öne Çıkanlar

- Türkçe doğal dil ile ücret sorgulama ve banka/tür/kanal/tarih filtreleri.
- Bilge vektör araması ile BM25 anahtar kelime aramasının Reciprocal Rank Fusion (RRF) ile birleştirilmesi.
- Sabit, asgari/azami ücret ve oran alanlarının deterministik (`Decimal`) yanıtlanması.
- Kaynak PDF, sayfa ve sorgu süresinin gösterilmesi.
- Yalnızca işlem türü, tarife tarihi ve ücret yapısı uyumlu olduğunda banka ücretlerini karşılaştırma.
- FastAPI uçları ve React + TypeScript + shadcn/ui web arayüzü.

### Teknoloji Yığını

| Alan | Teknoloji |
|---|---|
| API | Python 3.12, FastAPI, Pydantic |
| PDF işleme | pdfplumber, pandas |
| Embedding | Sentence Transformers, TÜBİTAK BİLGEM Bilge-embedding-1B |
| Vektör arama | ChromaDB |
| Anahtar kelime arama | rank-bm25 |
| Web arayüzü | React, TypeScript, Vite, Tailwind CSS, shadcn/ui |
| Test | pytest, HTTPX |

### Mimari

```mermaid
flowchart LR
    PDF["Banka tarife PDF'i"] --> INGEST["FastAPI /ingest"]
    INGEST --> PARSE["pdfplumber<br/>tablo çıkarımı"]
    PARSE --> NORMALIZE["Doğrulama ve<br/>finansal normalizasyon"]
    NORMALIZE --> JSON["İşlenmiş kayıtlar<br/>JSON"]
    JSON --> CHROMA["ChromaDB<br/>Bilge vektörleri"]
    JSON --> BM25["BM25<br/>anahtar kelime indeksi"]

    USER["Kullanıcı"] --> UI["React arayüzü"]
    UI --> API["FastAPI"]
    API --> RETRIEVE["Hibrit arama<br/>RRF"]
    RETRIEVE --> CHROMA
    RETRIEVE --> BM25
    RETRIEVE --> ANSWER["Deterministik yanıt<br/>/ask"]
    RETRIEVE --> COMPARE["Doğrulanmış kıyas<br/>/compare"]
    ANSWER --> UI
    COMPARE --> UI
    RETRIEVE --> SEARCH["Kaynaklı kayıtlar<br/>/search"]
    SEARCH --> UI
```

### Neden Bilge-embedding-1B?

Bilge-embedding-1B, TÜBİTAK BİLGEM tarafından yayımlanan Türkçe öncelikli bir metin embedding modelidir (1,3 milyar parametre, 2048 boyut). Proje sorguları `encode_query`, tarife kayıtlarını `encode_document` ile kodlar ve bunu BM25 anahtar kelime aramasıyla birleştirir.

### Donanım ve Kaynak Gereksinimleri

- Model ağırlıkları yerel `Bilge-embedding-1B` klasöründe tutulur (`model.safetensors` yaklaşık 2,54 GB).
- **Test edilen ortam:** Windows 11 Pro, AMD Ryzen 5 4600H, 16 GB RAM, NVIDIA GeForce GTX 1650 (4 GB VRAM). CPU modunda API sürecinin tepe Working Set kullanımı yaklaşık 4,97 GiB olarak ölçülmüştür.
- 4 GB VRAM sınırı nedeniyle varsayılan çalışma cihazı `cpu` olarak ayarlanmıştır; CUDA isteğe bağlıdır.

### Ekran Görüntüleri

Ekran görüntüleri arayüzü göstermek için sentetik “Banka A/B” adları ve demo verilerle hazırlanmıştır:

![Bankacılık Ücret ve Komisyon Asistanı ücret sorgulama ekranı](./docs/screenshots/fee-query.png)

![Bankacılık Ücret ve Komisyon Asistanı banka karşılaştırma ekranı](./docs/screenshots/bank-comparison.png)

## Kurulum ve Çalıştırma

### 1. Ortam ve Bağımlılıklar

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### 2. Bilge Modelini İndirme

[Bilge-embedding-1B model kartındaki](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) lisans koşullarını kabul ettikten sonra:

```powershell
hf auth login
hf download BILGEM-AI/Bilge-embedding-1B --local-dir .\Bilge-embedding-1B
```

### 3. Backend ve Frontend'i Başlatma

Backend (`http://127.0.0.1:8000`, Swagger: `/docs`):

```powershell
uvicorn app.main:app --reload
```

Frontend (ayrı terminalde, Node.js `>=20.19.0`):

```powershell
Set-Location frontend
npm install
npm run dev
```

## Tarife PDF'i Ekleme

Gerçek tarife PDF'leri depoya dahil edilmez. Resmi kaynaktan indirdiğiniz PDF'leri `/ingest` uç noktasıyla (varsayılan sınır 25 MB) sisteme ekleyebilirsiniz:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/ingest" `
  -F "file=@.\data\raw\akbank.pdf" `
  -F "bank_name=Akbank" `
  -F "document_version=v1" `
  -F "effective_date=2025-01-01"
```

## API Uçları ve Örnek Sorgular

| Uç | Kullanım |
|---|---|
| `GET /health` | Uygulama sağlık ve sürüm bilgisi |
| `GET /banks`, `GET /documents` | İndeksli bankalar ve belgeler |
| `POST /search` | Hibrit arama sonuçları ve kaynak belge/sayfa bilgisi |
| `POST /ask` | Tek bir kanıtlı tarife kaydından deterministik cevap |
| `POST /compare` | Banka başına kanıt ve uyumluysa `Decimal` ücret farkı |
| `POST /ingest` | Tarife PDF'i yükleme ve indeksleme |
| `DELETE /documents/{document_id}` | Belgeyi, işlenmiş kayıtları ve indeks girdilerini silme |

```powershell
curl.exe -X POST "http://127.0.0.1:8000/ask" `
  -H "Content-Type: application/json" `
  -d '{"query":"Akbank 8.300 TL altı EFT ücreti ne kadar?","bank":"Akbank","category":"EFT","currency":"TRY"}'
```

```powershell
curl.exe -X POST "http://127.0.0.1:8000/compare" `
  -H "Content-Type: application/json" `
  -d '{"query":"8.300 TL altı EFT","banks":["Akbank","Garanti BBVA"],"category":"EFT","currency":"TRY"}'
```

## Değerlendirme Kaynakları (Ticari Tarife PDF'leri)

Değerlendirmede **Akbank** ve **Garanti BBVA**'nın resmi **ticari müşteri** tarife PDF'leri (bireysel tarifeler değildir) kullanılmıştır. PDF dosyalarının kendileri yeniden dağıtım koşulları nedeniyle depoda paylaşılmaz; doğrulama için dosya adları, kaynak URL'leri ve SHA-256 özetleri aşağıdadır:

| Banka | Dosya Adı | Kaynak URL | SHA-256 |
|---|---|---|---|
| Akbank | `Ticari Müşteri Ücret ve Masraf Kalemleri _ Akbank.pdf` | [akbank.com](https://www.akbank.com/ticari-musterilerden-alinabilecek-ucretler-ve-alt-kalemler) | `6eb54f7f551a1e49593d18130fe979c38d57a58ed77a924fcf1a335b3af53dd7` |
| Garanti BBVA | `garantibbva-ticari-urun-hizmet-ucretleri.pdf` | [garantibbva.com.tr](https://www.garantibbva.com.tr/content/dam/public-website/pdf/urun-ve-hizmet-ucretleri/garantibbva-ticari-urun-hizmet-ucretleri.pdf) | `b0a65fd5f7e3d9d24f7ac8cf1c1212933502052e28e30a89d91c7e4916c7377a` |

## Değerlendirme Sonuçları (Baseline → `bilge-hybrid-v2`)

[`data/evaluation/benchmark.json`](./data/evaluation/benchmark.json) üzerinde [`baseline-bilge-semantic.json`](./data/evaluation/results/baseline-bilge-semantic.json), [`baseline-bilge-hybrid.json`](./data/evaluation/results/baseline-bilge-hybrid.json) ve [`bilge-hybrid-v2.json`](./data/evaluation/results/bilge-hybrid-v2.json) raporları:

- **Kapsam:** Yalnızca 2 bankanın **ticari müşteri** tarifeleri (bireysel tarifeler dahil değildir); benchmark'taki 28 benzersiz kayıt (toplam 39 hedef kayıt doğrulaması) ve 40 soru (25 tekli, 7 karşılaştırma, 8 cevapsız/kapsam dışı) üzerinden ölçülmüştür. [`data/evaluation/benchmark_holdout.json`](./data/evaluation/benchmark_holdout.json) boş şablon olarak hazırdır ve henüz doldurulup çalıştırılmamıştır.

| Metrik | `bilge-semantic` (baseline) | `bilge-hybrid` (baseline) | `bilge-hybrid-v2` |
|---|---:|---:|---:|
| Hit@5 | %94,9 (37/39) | %94,9 (37/39) | %94,9 (37/39) |
| MRR | 0,654 | **0,772** | 0,698 |
| Citation accuracy | %66,7 (26/39) | **%79,5 (31/39)** | %76,9 (30/39) |
| Structured record accuracy | %48,7 (19/39) | **%64,1 (25/39)** | %41,0 (16/39) |
| Retrieval latency | 2.293 ms | **2.034 ms** | 2.374 ms |
| Abstention accuracy | %100 (8/8) | %100 (8/8) | %100 (8/8) |
| `answered` / `not_found` / `needs_clarification` | — | — | %12,8 / %40,4 / %46,8 |

### Hata Analizi ve Sınırlar

- **Kök neden (üst başlık bağlamı kaybı):** Baseline `bilge-hybrid` raporundaki 14 hatanın 12'sinde sistem doğru dilim veya madde etiketini bulmuş, ancak kayıtta üst başlık bağlamı (`section_path`) olmadığı için yanlış bölümdeki kopyasını (ör. `4.3.1.1.1` Mobil EFT yerine `4.3.2.3.1` Diğer Kanallar Havale; `1.1.1.1` Kredi Tahsis yerine `6.1.1` Proje Finansmanı Kredi Tahsis; EFT yerine aynı sayfadaki Havale dilimi) ilk sıraya koymuştur.
- **v2 iyileştirmesi ve dürüst belirsizlik etkisi:** `section_path` çıkarımı, ayırt edici terim genişletmesi ve belirsizlik denetimi sonrasında çapraz bölüm/ürün karışıklıkları (`1.1.1.1` vs `6.1.1`, `1.3.2.2` vs `6.2.3`, gelen/gönderilen transfer, Garanti `havale-*`) giderilmiştir. Buna karşın `bilge-hybrid-v2` çalıştırmasında `structured_record_accuracy` %41,0 ölçülmüştür; çünkü benchmark'taki kanal belirtmeyen EFT/havale/FAST sorularında sistem tahmin yürütmek yerine `needs_clarification` döndürmüş (`22` answerable netleştirme) ve değerlendirme kuralı gereği answerable sorudaki `needs_clarification` başarısız sayılmıştır.
- **Genelleme sınırı:** Sonuçlar yalnızca bu iki ticari tarife PDF'ine aittir; farklı banka, bireysel tarife veya yeni PDF formatlarına doğrudan genellenemez.

Çalıştırmak için:

```powershell
python -m app.evaluation --experiment bilge-hybrid-v2 --output data/evaluation/results/bilge-hybrid-v2.json
```

## Testler

```powershell
python -m pytest -m "not integration"
```

Yerel Bilge modeliyle entegrasyon testi için:

```powershell
$env:RUN_MODEL_INTEGRATION = "1"
python -m pytest -m integration
Remove-Item Env:RUN_MODEL_INTEGRATION
```

## Docker ile Çalıştırma

```powershell
Copy-Item .env.example .env
docker compose up --build -d
docker compose ps
```

Model ağırlıkları imaja kopyalanmaz; host'taki `MODEL_DIR` (varsayılan `.\Bilge-embedding-1B`) üzerinden salt okunur bağlanır.

## Lisans ve Atıf

- Proje kaynak kodu: [MIT](./LICENSE)
- `Bilge-embedding-1B`: [TÜBİTAK Bilge Community License (`bilge-community-1.0`)](https://bilge.gov.tr/license)
