# Bankacılık Ücret ve Komisyon Asistanı

Resmi banka ücret ve komisyon tarifesi PDF'lerini işleyen, yapılandırılmış finansal kayıtlar çıkaran, `BILGEM-AI/Bilge-embedding-1B` ve BM25 ile hibrit arama yapan, kaynak dayanaklı ve deterministik (LLM-bağımsız) Türkçe bankacılık ücret bilgi sistemi.

## Kurulum (Faz 1)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

## Çalıştırma ve Doğrulama

```powershell
uvicorn app.main:app --reload
pytest
```

Sağlık kontrolü: `GET http://127.0.0.1:8000/health`
Swagger arayüzü: `http://127.0.0.1:8000/docs`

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

Son tamamlanan `bilge-hybrid` raporu [`data/evaluation/results/bilge-hybrid.json`](./data/evaluation/results/bilge-hybrid.json) dosyasındadır; bu rapor aşağıdaki çıkarım düzeltmesinden önceki benchmark sürümüne aittir:

| Metrik | Sonuç |
|---|---:|
| Hit@5 | %94,9 (37/39 hedef kayıt) |
| MRR | 0,727 |
| Citation accuracy | %76,9 (30/39) |
| Structured record accuracy | %56,4 (22/39) |
| Retrieval latency | 1.816 ms ortalama |
| Abstention accuracy | %100 (8/8 desteklenmeyen soru) |

Ölçüm 40 vaka, 39 hedef kayıt ve 8 desteklenmeyen sorudan oluşur. Latency 47 arama çağrısının yalnızca `retriever.search()` süresidir; model başlatma ve indeks oluşturma süresini kapsamaz. Önceki çalışmaya göre Hit@5 33'ten 37'ye, citation 28'den 30'a, yapılandırılmış doğruluk 10'dan 22'ye çıktı; abstention 7/8'den 8/8'e yükseldi. Ortalama arama süresi 2.437 ms'den 1.816 ms'ye indi. Bu ölçümler benchmark sürüm 1'e aittir; güncel veri sürüm 2'dir ve yeni çalışma gerektirir.

Kaynak PDF hash'leri benchmark'taki sabit değerlerle eşleşti ve 28 benzersiz gold kaydın işaretli alanları yeni çıkarımla doğrulandı. Önceki rapordaki structured record accuracy hatalarının tamamında gold kayıt ilk sırada değildi; bu çalışmada ana sorun ilk sıradaki aday seçimiydi. İki hedef ilk beşe giremedi: Garanti BBVA kredi kartından yurt dışına gönderim ve karşılaştırmalı sorgudaki Akbank orta dilim EFT.

Akbank EFT tablosundaki tekrarlar ve açıklamadaki işlem limitlerinin ücret sanılması düzeltildi. Bu değişiklik kayıt indislerini değiştirdiği için gold kayıt kimlikleri güncellendi ve benchmark sürümü 2'ye yükseltildi. Güncel retrieval skorları henüz alınmadı; model benchmark'ı yeniden çalıştırılmalıdır.

## FastAPI backend (Faz 12)

`/docs` üzerinden OpenAPI/Swagger arayüzüyle erişilebilen API; `/search`, `/ask`, `/compare`, `/ingest`, `/banks`, `/documents`, `DELETE /documents/{document_id}` ve `/health` uç noktalarını sunar. Sorgu, deterministik cevap ve karşılaştırma uçları kaynak/kayıt verileriyle birlikte işlem süresini döndürür; PDF yükleme yalnızca `.pdf` uzantılı ve PDF imzalı dosyaları kabul eder. Varsayılan yükleme sınırı 25 MB olup `MAX_UPLOAD_SIZE_MB` ile 1–100 MB aralığında yapılandırılabilir. İndeksleme ve arama gibi eşzamanlı/ağır işler async API döngüsünü engellememek için thread pool'da çalıştırılır.

```powershell
uvicorn app.main:app --reload
```

Tarife kaydını tamamen kaldırmak için belge silme uç noktası kaynak PDF'yi, işlenmiş kayıtları, Chroma/BM25 indekslerini ve registry girdisini siler. API hata yanıtları merkezi olarak `error`, `message` ve isteğe bağlı `details` alanlarında standartlaştırılır.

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
