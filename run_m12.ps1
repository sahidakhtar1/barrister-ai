Set-Location "C:\Users\hp\BarristerAI_Capstone"

$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:HF_HUB_OFFLINE = "1"
$env:BARRISTER_LLM_MODEL = "gemini-3.5-flash-lite"

try {

    Write-Host "Copy your Gemini API key from Google AI Studio."

    Read-Host "Press ENTER after copying the key"

    $env:GEMINI_API_KEY = (Get-Clipboard -Raw).Trim()

    & ".\.venv_capstone\Scripts\python.exe" -u ".\precedent_search\verify_gemini.py"

    if ($LASTEXITCODE -ne 0) {
        throw "Gemini authentication failed"
    }

    $approval = Read-Host "Authorized to send judgment extracts to Gemini? YES/NO"

    if ($approval.Trim().ToUpper() -ne "YES") {
        throw "Cloud processing not authorized"
    }

    $securePassword = Read-Host "PostgreSQL password" -AsSecureString

    $env:PRECEDENT_DB_PASSWORD = [System.Net.NetworkCredential]::new("", $securePassword).Password

    Write-Host "`nStarting Barrister AI..." -ForegroundColor Green
    Write-Host "Open http://127.0.0.1:8085 in your browser"

    & ".\.venv_capstone\Scripts\python.exe" -m uvicorn web_app:app --app-dir precedent_search --host 127.0.0.1 --port 8085

} finally {

    Remove-Item Env:GEMINI_API_KEY -ErrorAction SilentlyContinue
    Remove-Item Env:PRECEDENT_DB_PASSWORD -ErrorAction SilentlyContinue
    Set-Clipboard -Value " "
}
