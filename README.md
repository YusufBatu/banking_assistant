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
