Set-Location "C:\Users\hp\BarristerAI_Capstone"

$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:HF_HUB_OFFLINE = "1"
$env:BARRISTER_LLM_MODEL = "gemini-3.5-flash-lite"

Write-Host "Open Google AI Studio and copy your actual API key."
Read-Host "After copying the key, return here and press ENTER"

$env:GEMINI_API_KEY = (Get-Clipboard -Raw).Trim()

Write-Host "Captured key length: $($env:GEMINI_API_KEY.Length)"

try {
    Write-Host "`n=== VERIFYING API KEY ==="

    & ".\.venv_capstone\Scripts\python.exe" -u ".\precedent_search\verify_gemini.py"

    if ($LASTEXITCODE -ne 0) {
        Write-Host "Authentication failed. Stopping." -ForegroundColor Red
        return
    }

    Write-Host "`n=== STARTING M11 RAG ===" -ForegroundColor Green

    & ".\.venv_capstone\Scripts\python.exe" -u ".\precedent_search\rag_engine.py"

} finally {
    Remove-Item Env:GEMINI_API_KEY -ErrorAction SilentlyContinue
    Set-Clipboard -Value " "
}

