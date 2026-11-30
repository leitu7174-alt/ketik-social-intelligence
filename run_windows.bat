@echo off
setlocal
cd /d "%~dp0"

if exist "ketik-social-intelligence-unified\app.py" (
    cd /d "%~dp0ketik-social-intelligence-unified"
)

echo ============================================================
echo   KETIK MEDIA CONTENT INTELLIGENCE (INSTAGRAM & TIKTOK)
echo ============================================================

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Membuat virtual environment .venv...
    python -m venv .venv
)

echo [2/3] Memastikan seluruh dependensi terpasang...
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install -r requirements.txt --quiet

echo [3/3] Menjalankan Streamlit Dashboard (Dark Obsidian UI)...
".venv\Scripts\python.exe" -m streamlit run app.py
pause
