# Biên dịch báo cáo dạng bài báo IEEE (TinyTeX). Chạy trong thư mục report_ieee:  .\build.ps1   hoặc  .\build.ps1 -SkipFigures
# TinyTeX thiếu gói thì cài một lần: tlmgr install ieeetran algorithms algorithmicx pbalance cite microtype newtx tex-gyre pgfplots standalone
param([switch]$SkipFigures)
# Không dùng 'Stop': latexmk ghi thông báo bình thường ra stderr; kiểm tra bằng LASTEXITCODE
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot

if (-not $SkipFigures) {
    # 1) Chép số liệu nguồn vào data/ (không lưu trong git; bản gốc luôn ở ../results)
    New-Item -ItemType Directory -Force data | Out-Null
    $csv = 'sqnr_pcm', 'sqnr_vq_D8', 'sqnr_rvq_D8_K256', 'snqr', 'snqr_v4_c16', 'snqr_v5b', 'error_budget', 'ltas',
           'wave_excerpt', 'train_C32_v5_100k', 'eval_codec_mean', 'eval_baselines_mean'
    foreach ($c in $csv) { Copy-Item -Force -ErrorAction Stop "../results/$c.csv" data/ }
    # 2) Mỗi hình là một tệp riêng trong figures/src, ra figures/<tên>.pdf
    foreach ($f in Get-ChildItem figures/src/fig_*.tex) {
        pdflatex -interaction=nonstopmode -halt-on-error -output-directory=figures "figures/src/$($f.Name)" | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Lỗi biên dịch hình: xem figures/$($f.BaseName).log" }
    }
}

# 3) Biên dịch báo cáo (latexmk tự chạy bibtex và lặp đủ số lượt)
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
if ($LASTEXITCODE -ne 0) { throw 'Lỗi biên dịch báo cáo: xem main.log' }
Write-Host 'Xong: main.pdf'
