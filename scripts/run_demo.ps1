# Task 4 demo: reproducible part (run from the project root, venv active, Ollama running).
#   .\scripts\run_demo.ps1
# Shows: (1) a ReAct cycle with a tool call and an evidence-based answer with sources,
#        (2) an unanswerable question answered with "insufficient evidence".
# The memory follow-up (3) is interactive; see docs/DEMO.md.
# Questions were fixed before recording; transcripts are saved to docs/demo/.

$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
New-Item -ItemType Directory -Force -Path "docs\demo" | Out-Null

$demos = @(
    @{ File = "01_tool_call_evidence_answer.txt";
       Question = "Who decides whether an incident is a personal data breach that must be notified, according to the AIT Incident Communications Plan (AIT-IR-PLN-012)?" },
    @{ File = "02_unanswerable.txt";
       Question = "Which commercial EDR product does the NSA recommend for detecting web shells?" }
)

foreach ($d in $demos) {
    $out = Join-Path "docs\demo" $d.File
    Write-Host ""
    Write-Host "=== $($d.Question)" -ForegroundColor Cyan
    "QUESTION: $($d.Question)" | Out-File -FilePath $out -Encoding utf8
    "COMMAND:  python scripts\ask.py --question ""..."" --trace" | Out-File -FilePath $out -Encoding utf8 -Append
    "" | Out-File -FilePath $out -Encoding utf8 -Append
    Write-Host "(running, about one minute on this CPU ...)"
    $text = python scripts\ask.py --question $d.Question --trace
    $text | Out-File -FilePath $out -Encoding utf8 -Append
    $text | ForEach-Object { Write-Host $_ }
}

Write-Host ""
Write-Host "Transcripts saved in docs\demo\. Next: the memory follow-up, see docs\DEMO.md (step 3)." -ForegroundColor Green
