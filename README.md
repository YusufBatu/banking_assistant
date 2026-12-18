# Bankacılık Ücret ve Komisyon Asistanı

Resmi banka ücret ve komisyon tarifesi PDF'lerini işleyen, yapılandırılmış finansal kayıtlar çıkaran, `BILGEM-AI/Bilge-embedding-1B` ve BM25 ile hibrit arama yapan, kaynak dayanaklı ve deterministik (LLM-bağımsız) Türkçe bankacılık ücret bilgi sistemi.

> **Bilge ile geliştirilmiştir** — [Bilge lisansı ve atıf koşulları](https://bilge.gov.tr/license).

Bu depodaki proje kodu [MIT lisansı](./LICENSE) altındadır. Bilge-embedding-1B model ağırlıkları MIT kapsamına dahil değildir; model kendi resmi `bilge-community-1.0` lisansına tabidir.

## Proje özeti

ÜcretPusula, yüklenen banka tarifesi PDF'lerinden finansal ücret kayıtları çıkarır; doğal dil sorgularını semantik ve anahtar kelime aramasıyla ilgili kayıtlara bağlar. Yanıtlar tutarları üretken bir dil modeline hesaplatmaz: ücret alanları yapılandırılmış kayıtlardan gelir, kaynak belge ve PDF sayfası gösterilir. Kanıt bulunamadığında sistem açıkça yanıt vermez; karşılaştırmada eşleşme koşulları doğrulanamıyorsa fark hesaplamaz.

### Öne çıkanlar

- Türkçe doğal dil ile ücret sorgulama ve banka/tür/kanal/tarih filtreleri.
- Bilge vektör araması ile BM25 anahtar kelime aramasının Reciprocal Rank Fusion ile birleştirilmesi.
- Sabit, asgari/azami ücret ve oran alanlarının deterministik yanıtlanması.
- Kaynak PDF, sayfa ve sorgu süresinin gösterilmesi.
- Yalnızca işlem türü, tarife tarihi ve ücret yapısı uyumlu olduğunda banka ücretlerini karşılaştırma.
- FastAPI uçları ve React + TypeScript + shadcn/ui web arayüzü.

### Teknoloji yığını

| Alan | Teknoloji |
|---|---|
| API | Python 3.12, FastAPI, Pydantic |
| PDF işleme | pdfplumber, pandas |
| Embedding | Sentence Transformers, TÜBİTAK BİLGEM Bilge-embedding-1B |
| Vektör arama | ChromaDB |
| Anahtar kelime arama | rank-bm25 |
| Web arayüzü | React, TypeScript, Vite, Tailwind CSS, shadcn/ui bileşenleri |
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

Bilge-embedding-1B, TÜBİTAK BİLGEM tarafından yayımlanan Türkçe öncelikli bir metin embedding modelidir. Model kartı; Türkçe odaklı tokenizer, çift yönlü bağlam ve asimetrik retrieval için ayrı `query`/`document` kodlama yolları bildirmektedir. Proje sorguları `encode_query`, tarife kayıtlarını `encode_document` ile kodlar; bu, model kartındaki retrieval kullanımına uygundur. Vektör araması yine de BM25 ile birleştirilir; embedding benzerliği tek başına ücretin doğruluğunun kanıtı sayılmaz.

Kaynak: [Bilge-embedding-1B model kartı](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B). Model kartında 1,3 milyar parametre ve 2048 boyutlu embedding belirtilir.

### Donanım ve kaynak gereksinimleri

- Model ağırlıkları yerel `Bilge-embedding-1B` klasöründe tutulur; bu çalışma alanındaki `model.safetensors` dosyası yaklaşık 2,54 GB'dır. Ek disk alanı Python bağımlılıkları, Hugging Face önbelleği, işlenmiş PDF kayıtları ve ChromaDB için gerekir.
- Resmi model kartı sabit bir minimum RAM/VRAM miktarı belirtmez. Gerekli bellek; model hassasiyeti, işletim sistemi, indeks boyutu ve eşzamanlı iş yüküne bağlıdır; bu nedenle burada doğrulanmamış bir minimum değeri garanti etmiyoruz.
- **Test edilen ortam (2026-12-17):** Windows 11 Pro, AMD Ryzen 5 4600H, 16 GB RAM ve NVIDIA GeForce GTX 1650 (4 GB VRAM). Uygulama CPU ayarıyla çalışırken API Python sürecinin bu oturumdaki tepe Working Set ölçümü yaklaşık 4,97 GiB oldu. Bu, izole model belleği veya minimum sistem gereksinimi değil; uygulama sürecinin bu makinedeki gözlemidir. Ölçüm Windows `Get-Process` tepe Working Set değeriyle alınmıştır.
- GTX 1650'nin 4 GB VRAM'i fp32 ağırlıklar ve uzun bağlamlı kullanım için sınırlıdır. Bu nedenle GPU zorunlu tutulmaz ve varsayılan çalışma cihazı CPU'dur; CPU embedding üretimi yavaş olabilir. NVIDIA CUDA yalnızca desteklenen PyTorch/CUDA kurulumunda, yeterli VRAM bulunan cihazlarda isteğe bağlıdır.
- İlk başlatma modelin belleğe alınmasını, eksik PDF çıkarımını ve vektör indekslemesini içerdiğinden sonraki başlatmalardan daha uzun sürebilir.

### Ekran görüntüleri

Bu depodaki ekran görüntüleri yalnızca arayüzü göstermek için sentetik “Banka A/B” adları, örnek ücretler ve demo belge adlarıyla hazırlanmıştır; gerçek banka tarifelerini veya PDF'lerini temsil etmez. Gerçek tarifelerle yapılan yerel sorguların ekran görüntüleri depoya eklenmemelidir.

![ÜcretPusula ücret sorgulama ekranı](./docs/screenshots/fee-query.png)

![ÜcretPusula banka karşılaştırma ekranı](./docs/screenshots/bank-comparison.png)

## Kurulum (Faz 1)

Python 3.12 önerilir. Bağımlılıkları ve ortamı depo kökünde kurun:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### Bilge modelini indirme

1. [Bilge-embedding-1B model kartını](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) açın; TÜBİTAK Bilge Community License, Acceptable Use ve adlandırma koşullarını okuyup erişim şartlarını kabul edin.
2. Hugging Face CLI ile hesabınızda oturum açıp ağırlıkları beklenen yerel klasöre indirin:

```powershell
hf auth login
hf download BILGEM-AI/Bilge-embedding-1B --local-dir .\Bilge-embedding-1B
```

`.env.example` içindeki `EMBEDDING_MODEL_NAME` ve `EMBEDDING_DEVICE` ayarları model yolu ve cihazı belirler. Varsayılan model yolu `./Bilge-embedding-1B`, cihaz `cpu`'dur. Model özel kod içerdiğinden yükleyici `trust_remote_code=True` kullanır. Model ağırlıklarını, banka PDF'lerini veya erişim belirteçlerini Git'e eklemeyin.

## Çalıştırma ve Doğrulama

Model indirilip lisans şartları kabul edildikten sonra API'yi depo kökünden başlatın:

```powershell
uvicorn app.main:app --reload
pytest
```

Sağlık kontrolü: `GET http://127.0.0.1:8000/health`
Swagger arayüzü: `http://127.0.0.1:8000/docs`

## Tarife PDF'i ekleme

Gerçek tarife PDF'leri depoya dahil edilmez. Kullanıcı belgeyi bankanın resmi kaynağından indirip kullanım koşullarını kontrol etmeli; yerel kopyayı Git tarafından yok sayılan `data/raw/` altında tutmalıdır. Dosyayı bu klasöre koymak tek başına içe aktarma yapmaz: API'yi başlatın ve PDF'i `/ingest` uç noktasına gönderin. API dosyayı yerel ham veri alanına kaydeder ve indeksler; kayıtlı belgeler sonraki başlangıçlarda yeniden yüklenir. PDF'leri, gerçek ücretleri veya gerçek belge adlarını içeren ekran görüntülerini GitHub'a yüklemeyin.

API, dosyanın PDF imzasını ve `.pdf` uzantısını kontrol eder; varsayılan yükleme sınırı 25 MB'tır.

Örnek PowerShell yüklemesi:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/ingest" `
  -F "file=@.\data\raw\akbank.pdf" `
  -F "bank_name=Akbank" `
  -F "document_version=v1" `
  -F "effective_date=2025-01-01"
```

`publication_date`, `effective_date` ve `source_url` isteğe bağlıdır. Yürürlük tarihini yalnızca PDF'de açıkça belirtiliyorsa gönderin; yayın/güncelleme tarihini yürürlük tarihi yerine kullanmayın. Yüklenen PDF ve çıkarılan kayıtlar yerel veri dizinlerinde saklanır.

## API ve örnek sorgular

Swagger/OpenAPI: `http://127.0.0.1:8000/docs`. Temel uçlar:

| Uç | Kullanım |
|---|---|
| `GET /health` | Uygulama sağlık ve sürüm bilgisi |
| `GET /banks`, `GET /documents` | İndeksli bankalar ve belgeler |
| `POST /search` | Hibrit arama sonuçları ve her kaydın kaynak belgesi/sayfası |
| `POST /ask` | Tek bir kanıtlı tarife kaydından deterministik cevap |
| `POST /compare` | Banka başına kanıt ve yalnızca uyum doğrulanırsa ücret farkı |
| `POST /ingest` | Tarife PDF'i yükleme ve indeksleme |
| `DELETE /documents/{document_id}` | Belgeyi, işlenmiş kayıtları ve indeks girdilerini silme |

Ücret sorgulama örneği:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/ask" `
  -H "Content-Type: application/json" `
  -d '{"query":"Akbank mobil EFT ücreti ne kadar?","bank":"Akbank","category":"EFT","channel":"Mobile","currency":"TRY"}'
```

`/ask` yanıtı `status` (`answered`, `not_found` veya `needs_clarification`), insan tarafından okunabilir `answer`, yapılandırılmış ücret alanları, `sources` içindeki dosya/sayfa ve `duration_ms` alanlarını taşır. Tarifede doğrulanabilir kanıt yoksa `status` `not_found`; birden fazla para birimi ya da tutar dilimi arasından seçim için kullanıcı bilgisi gerekiyorsa `needs_clarification` döner. Tutar sıfır varsayılmaz.

Banka karşılaştırma örneği:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/compare" `
  -H "Content-Type: application/json" `
  -d '{"query":"8.300 TL altı EFT","banks":["Akbank","Garanti BBVA"],"category":"EFT","currency":"TRY"}'
```

`/compare` yanıtı banka başına `found`, `not_found` veya `ambiguous` kanıtı; kaynaklar ve karşılaştırılabilirlik gerekçesi döndürür. Koşullar, işlem türü, tarife tarihi veya ücret şekli uyumsuzsa sayısal fark verilmez.

Örnek doğal dil sorguları:

- `Akbank mobil EFT ücreti ne kadar?`
- `Akbank'ta 8.000 TL EFT ücreti ne kadar?`
- `Garanti BBVA'da USD SWIFT masrafı nedir?`
- `Akbank ve Garanti BBVA EFT ücretlerini karşılaştır.`
- `Akbank Bitcoin işlem ücreti` — bu sistemin kapsamı dışında olduğundan açıkça yanıtlanmamalıdır.

## Semantik vektör arama (Faz 6)

`ChromaVectorStore` normalize edilmiş `FinancialRecord` kayıtlarını yerel ChromaDB koleksiyonunda kalıcı olarak saklar. Her belgeyi `index_records(records)` ile indeksleyin; tek çağrıdaki kayıtlar aynı `document_id` değerini taşımalıdır. `search()` banka, kategori, kanal, belge kimliği ve yürürlük tarihi filtrelerini destekler; sonuçlarda kaynak dosya ve sayfa metaverisi bulunur.

Vektörler yapılandırılmış Bilge embedding modeliyle üretilir. Koleksiyon model adı ve embedding boyutunu kaydeder; uyumsuz modelle erişim reddedilir. ChromaDB dizini `CHROMA_DB_DIR` ayarıyla belirlenir (varsayılan: `db/`).

## Hibrit arama (Faz 7)

`HybridRetriever` aynı normalize edilmiş kayıtları BM25 ve ChromaDB'de indeksler; iki arama listesini Reciprocal Rank Fusion ile birleştirir. Her arama bileşeni bağımsız kullanılabilir ve aynı banka, kategori, kanal, belge ve tarih filtrelerini uygular. BM25 indeksi bellektedir ve uygulama başlangıcında işlenmiş kayıtlardan otomatik oluşturulur.

Uygulama başlangıcında kayıt defterindeki henüz işlenmemiş PDF'ler doğrulanıp yeniden işlenir ve iki arama indeksine eklenir. Bu ilk açılışta Bilge modelinin yüklenmesi ve embedding üretimi nedeniyle zaman alabilir. PDF'de bulunan güncelleme tarihi `source_updated_date` olarak saklanır; açıkça sağlanmadıkça yürürlük tarihi olarak kabul edilmez.

## İsteğe bağlı sonuç sıralama (Faz 8)

Bilge embedding tabanlı ilk semantik aramada ve ChromaDB indekslemesinde kullanılır; hibrit aramadan sonra Bilge ile ikinci bir skorlamaya tabi tutulmaz. Ek bir sıralama modeli yapılandırılmadığı için `RERANKER_ENABLED=false` kalmalıdır. `HybridRetriever` ayrı bir reranker sağlandığında bunu isteğe bağlı olarak çağırabilir; reranker kapalıyken mevcut BM25 + Bilge + RRF sıralaması değişmez. Yeni sıralama modeli ayrı bir deney olarak eklenebilir.

## Deterministik cevaplar (Faz 9)

`DeterministicAnswerService` hibrit arama sonuçlarından tek bir banka, tarife sürümü ve kaynak kaydına dayanarak cevap üretir. Banka, kategori, kanal, para birimi ve açıkça verilen tarife tarihi filtrelerini uygular; sabit tutar, alt/üst sınır, oran, koşul ve dosya/sayfa kaynağını yapılandırılmış olarak döndürür. Ücret alanları yoksa bunları sıfır varsaymaz; kategori tanınmıyorsa, kanıt yetersizse veya aynı kalem birden fazla para biriminde belirsizse “Bu bilgi mevcut tarifelerde bulunamadı.” döndürür. Hiçbir üretken model kullanılmaz.

## Banka ücretlerini karşılaştırma (Faz 10)

`FeeComparisonService.compare()` en az iki bankanın kayıtlarını ayrı ayrı getirir. Her banka için tek bir belge sürümü seçer; farkları yalnızca kategori/işlem türü, kanal, ücret yapısı, koşullar, para birimi ve doğrulanmış yürürlük tarihleri uyumluysa `Decimal` ile hesaplar. Güncelleme tarihini yürürlük tarihi yerine kullanmaz. Eşleşme veya uyumluluk doğrulanamazsa ücretleri sıfır kabul etmez ve sayısal fark üretmez; her banka kaydı için kaynak dosya/sayfa döndürür.

## Değerlendirme çerçevesi (Faz 11)

`data/evaluation/benchmark.json` iki yerel ticari tarife PDF'sine bağlı 40 soruluk, elle doğrulanmış benchmark içerir: 10 EFT/FAST/havale, 8 kart, 7 diğer ücret, 7 banka karşılaştırması ve 8 desteklenmeyen soru. Kart grubundaki iki paraphrase aynı altın kaydı hedefler. Her altın kayıt banka, kategori, kaynak belge/sayfa, açıklama ve ücret alanlarını içerir. Etiketleme ölçütü, desteklenen sorular için PDF'de aynı işlem satırını ve açık ücret alanlarını doğrulamak; karşılaştırmalarda her iki bankanın satırını ayrı ayrı etiketlemek; desteklenmeyenleri ise yalnızca sabitlenmiş kaynak PDF'lerde bulunmayan kalemlerle sınırlamaktır. Bu son etiketler tüm bankacılık ürünleri hakkında genel bir yokluk iddiası değildir. Kaynak SHA-256 değerleri sabitlenmiştir; dosya, kayıt kimliği, sayfa veya açıklama uyuşmazlığı değerlendirmeyi durdurur. Kaynağın tarife başlığı ile çıkarıcı kategorisi farklı olan kayıtlar, sistemin sınıflandırma hatasını gizlememek için tarife başlığına göre etiketlenmiştir. Arama her hedef banka için filtrelenir; altın kategori ve kanal arama filtresi olarak kullanılmaz, böylece sınıflandırma hataları hedef kaydı aday havuzundan çıkarmaz.

Benchmark şu komutla, geçici ve izole bir ChromaDB indeksinde çalıştırılır; PDF'ler yerel kayıt defterinden okunur, kullanıcı verileri değiştirilmez:

```powershell
python -m app.evaluation --experiment bilge-hybrid --output reports/bilge-hybrid.json
python -m app.evaluation --experiment bilge-semantic --output reports/bilge-semantic.csv
python -m app.evaluation --experiment baseline-semantic --model-name <model-name> --output reports/baseline.json
```

Otomatik metrikler Hit@5 ve MRR'yi altın kayıt başına; citation accuracy'yi ilk sonucun belge/sayfa eşleşmesine; structured record accuracy'yi altın etikette bulunan kaynak ve ücret alanlarının tam eşleşmesine göre hesaplar. Retrieval latency tüm arama çağrılarının ortalamasıdır. Abstention accuracy yalnızca desteklenmeyen sorularda, cevaplayıcı sağlanmışsa hesaplanır. JSON raporu metrikleri, tüm sorgu sonuçlarını ve başarısızlık örneklerini; CSV ise sorgu başına sonuçları dışa aktarır.

Experiment A için karşılaştırılacak model adı ayrıca verilmelidir. Experiment D için ayrı bir Cross-Encoder uygulaması yapılandırılmadığından çalıştırılmaz; reranking varsayılan olarak kapalıdır.

Son tamamlanan `bilge-hybrid` raporu [`data/evaluation/results/bilge-hybrid.json`](./data/evaluation/results/bilge-hybrid.json) dosyasındadır ve benchmark veri kümesi sürüm 2 ile üretilmiştir:

| Metrik | Sonuç |
|---|---:|
| Hit@5 | %94,9 (37/39 hedef kayıt) |
| MRR | 0,772 |
| Citation accuracy | %79,5 (31/39) |
| Structured record accuracy | %64,1 (25/39) |
| Retrieval latency | 2.034 ms ortalama |
| Abstention accuracy | %100 (8/8 desteklenmeyen soru) |

Ölçüm 40 vaka, 39 hedef kayıt ve 8 desteklenmeyen sorudan oluşur. Latency yalnızca `retriever.search()` süresidir; model başlatma ve indeks oluşturma süresini kapsamaz. Önceki benchmark sürümü 1 raporuna göre Hit@5 aynı kaldı; MRR 0,727'den 0,772'ye, citation accuracy 30/39'dan 31/39'a ve structured record accuracy 22/39'dan 25/39'a yükseldi. Ortalama arama süresi 1.816 ms'den 2.034 ms'ye çıktı; abstention 8/8 olarak korundu. Sürüm 1 sonuçları tarihsel kıyas içindir ve veri kümesi sürüm 2 ile doğrudan aynı koşulda değerlendirilmiş sayılmaz.

Rapor 14 hedef kaydı en az bir metrikte başarısız olarak işaretliyor. Bu vakaların tamamında beklenen kayıt ilk sırada değil; iki hedef ilk beşe de giremedi: Garanti BBVA kredi kartından yurt dışına para transferi ve karşılaştırmalı sorgudaki Akbank orta dilim EFT. Diğer hataların çoğu benzer tutar dilimindeki veya aynı işlem başlığının farklı tarife satırındaki ilk adayın seçilmesiyle ilişkili. Bu nedenle sonraki iyileştirme odağı çıkarım değil, aday sıralaması ve işlem türü ayrımı olmalıdır. Gecikme artışı da yeni optimizasyonlarda ayrıca izlenmelidir.

Akbank EFT tablosundaki tekrarlar ve açıklamadaki işlem limitlerinin ücret sanılması düzeltildi. Bu değişiklik kayıt indislerini değiştirdiği için gold kayıt kimlikleri güncellendi ve benchmark sürümü 2'ye yükseltildi. Bu sonuçlar düzeltilmiş veri kümesiyle alınan ilk ölçümdür.

### Sınırlamalar

- Değerlendirme veri kümesi iki bankanın ticari tarifelerinden seçilmiş 40 vakadır; sonuçlar diğer bankalara, ürünlere veya tüm tarife belgelerine genellenemez.
- Benchmark v2'de Hit@5 %94,9 olsa da ilk sıradaki yapılandırılmış kayıt doğruluğu %64,1'dir. 14 hedef en az bir metrikte başarısızdır; iki kayıt ilk beşe girememiştir. Yanıtı ilgili tarifede kontrol edin.
- PDF tablo çıkarımı ve kategori/işlem türü etiketleri belge biçimine bağlıdır. Kaynak gösterimi, belgenin güncel veya tüm müşteriler için geçerli olduğunu tek başına garanti etmez.
- Sistem üretken LLM kullanmaz; serbest biçimli finansal danışmanlık sağlamaz. Sonuçlar indekslenmiş belgelerle ve çıkarılabilen yapılandırılmış kayıtlarla sınırlıdır.
- Docker/Compose dosyaları mevcuttur; ancak Compose çalışma zamanı ve yeniden başlatma sonrası volume kalıcılığı bu çalışma ortamında doğrulanmamıştır.

### Gelecek geliştirmeler

- Benzer tarife satırlarını ve para/tutar dilimlerini daha iyi ayırmak için reranking ve sorgu-anlama deneylerini v2 benchmark'ında ölçmek.
- Benchmark'ı daha fazla banka, tarife sürümü, işlem türü ve kullanıcı dili varyantıyla genişletmek.
- Frontend için otomatik API/UI entegrasyon testleri ve erişilebilirlik kontrolleri eklemek.
- Docker Compose ve kalıcı volume davranışını Docker bulunan bir ortamda doğrulamak.
- Lisans, model kartı, bağımlılıklar ve örnek veriler için GitHub yayımlama kontrol listesini tamamlamak.

### Bilge lisansı ve atıf

Bilge-embedding-1B, `bilge-community-1.0` lisans tanımlayıcılı **TÜBİTAK Bilge Community License** altında sunulur. Bu lisans Apache License 2.0 koşullarına ek şartlar getirir; model yalnızca `Apache-2.0` lisanslı olarak tanımlanmamalıdır. Ağırlıklara erişmeden önce [model kartındaki koşulları](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) ve [lisans, kabul edilebilir kullanım ve marka/adlandırma politikasını](https://bilge.gov.tr/license) okuyup kabul edin.

Lisans, modeli kullanan kamuya açık ürün/hizmet ve dokümantasyonda belirgin biçimde **“Built with Bilge”** atfı ve lisans bağlantısı ister. Bu README ve web arayüzü atfı içerir. TÜBİTAK BİLGEM ile onay, sertifikasyon veya sponsorluk ilişkisi olduğu ima edilmemelidir. Model ağırlıklarının ve banka PDF'lerinin yeniden dağıtım hakları birbirinden ayrıdır; her iki kaynağın koşullarını ayrıca kontrol edin.

Proje kaynak kodunun lisansı MIT'tir; kök [`LICENSE`](./LICENSE) dosyasına bakın. Bu lisans Bilge model ağırlıklarını, banka tarifesi PDF'lerini veya diğer üçüncü taraf içerikleri kapsamaz; bunlar kendi lisans ve kullanım koşullarına tabidir.

## FastAPI backend (Faz 12)

`/docs` üzerinden OpenAPI/Swagger arayüzüyle erişilebilen API; `/search`, `/ask`, `/compare`, `/ingest`, `/banks`, `/documents`, `DELETE /documents/{document_id}` ve `/health` uç noktalarını sunar. Sorgu, deterministik cevap ve karşılaştırma uçları kaynak/kayıt verileriyle birlikte işlem süresini döndürür; PDF yükleme yalnızca `.pdf` uzantılı ve PDF imzalı dosyaları kabul eder. Varsayılan yükleme sınırı 25 MB olup `MAX_UPLOAD_SIZE_MB` ile 1–100 MB aralığında yapılandırılabilir. İndeksleme ve arama gibi eşzamanlı/ağır işler async API döngüsünü engellememek için thread pool'da çalıştırılır.

```powershell
uvicorn app.main:app --reload
```

Tarife kaydını tamamen kaldırmak için belge silme uç noktası kaynak PDF'yi, işlenmiş kayıtları, Chroma/BM25 indekslerini ve registry girdisini siler. API hata yanıtları merkezi olarak `error`, `message` ve isteğe bağlı `details` alanlarında standartlaştırılır.

## React arayüzü (Faz 15)

Arayüz React, TypeScript, Vite ve shadcn/ui bileşenleriyle `frontend/` altında bulunur. Node.js `^20.19.0` veya `>=22.12.0` ve npm gerekir. Önce API'yi yukarıdaki komutla başlatın; sonra ayrı bir terminalde:

```powershell
Set-Location frontend
npm install
npm run dev
```

Arayüz varsayılan olarak API'ye `http://127.0.0.1:8000` üzerinden Vite proxy'siyle bağlanır. Farklı bir API adresi için `frontend/.env.local` dosyasında `VITE_API_PROXY_TARGET` ayarlayın. Üretim derlemesini doğrulamak için `npm run build` çalıştırın.

Üretim build'ini ve TypeScript denetimini çalıştırmak için `npm run build` ve `npm run typecheck` kullanın. Ücret sorgulama ve banka karşılaştırma ekranlarının örnekleri [ekran görüntülerinde](./docs/screenshots/) bulunur.

## Testler (Faz 13)

Pytest kapsamı PDF sayfa/tablo çıkarımı, finansal değer ve metadata doğrulaması, mocked embedding, geçici dizindeki kalıcı ChromaDB davranışı, BM25/RRF/reranker, deterministik cevap ve karşılaştırma mantığı, API uçları ve belge silmeyi içerir. Birim testleri banka PDF'lerini internetten indirmez; model çağrıları sahte embedding'lerle sınanır.

```powershell
python -m pytest -m "not integration"
```

Gerçek yerel Bilge modelini yükleyen embedding entegrasyon testi ayrı ve açıkça etkinleştirilerek çalıştırılır; model dizini yoksa indirme yapmadan atlanır:

```powershell
$env:RUN_MODEL_INTEGRATION = "1"
python -m pytest -m integration
Remove-Item Env:RUN_MODEL_INTEGRATION
```

## Docker ve dağıtım (Faz 14)

Docker imajı Python 3.12 ve CPU PyTorch wheel'ini kullanır; GPU/Windows GPU passthrough gerektirmez. Model ağırlıkları build context'inden `.dockerignore` ile çıkarılır ve imaja kopyalanmaz. Compose modeli host'taki `MODEL_DIR` klasöründen salt okunur bağlar; varsayılan `.\Bilge-embedding-1B` klasörüdür. Model klasörünüz yoksa yerel indirme için:

```powershell
hf download BILGEM-AI/Bilge-embedding-1B --local-dir .\Bilge-embedding-1B
Copy-Item .env.example .env
docker compose up --build -d
docker compose ps
```

Model başka bir yerdeyse Compose çalıştırmadan önce `MODEL_DIR` değerini o dizine ayarlayın. İmajın healthcheck'i uygulama ilk model yüklemesi/indekslemesi sırasında 5 dakika başlangıç payı tanır. API yerel makinede `http://127.0.0.1:8000` adresinde yayınlanır; port `API_PORT` ile değiştirilebilir.

Belge/işlenmiş veri, ChromaDB ve Hugging Face önbelleği ayrı named volume'larda kalıcıdır. Model klasörü ise host'ta kalır. `docker compose down` bu verileri korur; `docker compose down -v` named volume'ları siler. Hugging Face önbellek yolu container içinde `/home/app/.cache/huggingface` (`HF_HOME`), yükleme boyutu ise `MAX_UPLOAD_SIZE_MB` ayarıyla yönetilir.
