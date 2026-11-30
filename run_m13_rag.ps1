Set-Location "C:\Users\hp\BarristerAI_Capstone"

try {

    Write-Host "Copy your actual Gemini API key."

    Read-Host "Press ENTER after copying"

    $env:GEMINI_API_KEY = (Get-Clipboard -Raw).Trim()

    $env:BARRISTER_LLM_MODEL = "gemini-3.5-flash-lite"

    & ".\.venv_capstone\Scripts\python.exe" -u ".\precedent_search\verify_gemini.py"

    if ($LASTEXITCODE -ne 0) {
        throw "Gemini authentication failed"
    }

    $approval = Read-Host "Authorized to send evaluation extracts to Gemini? YES/NO"

    if ($approval.Trim().ToUpper() -ne "YES") {
        throw "Cloud processing not authorized"
    }

    & ".\.venv_capstone\Scripts\python.exe" -u ".\evaluation\evaluate_rag.py"

} finally {

    Remove-Item Env:GEMINI_API_KEY -ErrorAction SilentlyContinue
    Set-Clipboard -Value " "
}
