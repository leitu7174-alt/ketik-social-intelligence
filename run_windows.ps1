$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (Test-Path ".\ketik-social-intelligence-unified\app.py") {
    Set-Location ".\ketik-social-intelligence-unified"
}

Write-Host "=== KETIK MEDIA CONTENT INTELLIGENCE (INSTAGRAM & TIKTOK) ===" -ForegroundColor Magenta

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Host "[1/3] Membuat virtual environment .venv..." -ForegroundColor Cyan
    python -m venv .venv
}

Write-Host "[2/3] Memasang dependensi dari requirements.txt..." -ForegroundColor Cyan
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt --quiet

Write-Host "[3/3] Membuka Dashboard Streamlit..." -ForegroundColor Green
& ".\.venv\Scripts\python.exe" -m streamlit run app.py
