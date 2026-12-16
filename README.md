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
