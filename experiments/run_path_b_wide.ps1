param(
    [string]$RunName = "path_b_wide_w192_d4",
    [string]$PythonExe = ".venv\Scripts\python.exe",
    [string]$LibraDir = "hf",
    [string]$LibraExtraSite = "",
    [int]$BatchSize = 64,
    [int]$Limit = 0,
    [string[]]$Manifests = @(
        "experiments/text/extra_req_id.jsonl",
        "experiments/text/extra_id_v6.jsonl",
        "experiments/text/domain_manifest.jsonl",
        "experiments/text/extra_v10_id.jsonl",
        "experiments/text/extra_v11_id.jsonl",
        "experiments/text/extra_v8_id.jsonl",
        "experiments/text/extra_v9_id.jsonl",
        "experiments/text/extra_id_time_v6.jsonl"
    ),
    [string[]]$Voices = @("nina:0", "omar:1"),
    [string]$AlignerDir = "",
    [int]$TrainSteps = 60000,
    [int]$TrainBatchSize = 24,
    [double]$LearningRate = 3e-4,
    [double]$MinLr = 3e-5,
    [int]$Warmup = 1000,
    [string]$Amp = "bf16",
    [int]$Seed = 42,
    [switch]$SkipGenerate,
    [switch]$SkipExtract,
    [switch]$SkipTrain
)

$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $Root
try {
    $Py = if ([System.IO.Path]::IsPathRooted($PythonExe)) { $PythonExe } else { Join-Path $Root $PythonExe }
    if (-not (Test-Path $Py)) {
        throw "Python executable not found: $Py"
    }

    if (-not $AlignerDir) {
        $LocalAligner = Join-Path $Root "models\hf\hub\models--indonesian-nlp--wav2vec2-indonesian-javanese-sundanese\snapshots\e5e699fa5aa5bdce999276a90a29589587b58ac9"
        if (Test-Path $LocalAligner) {
            $AlignerDir = $LocalAligner
        } else {
            $AlignerDir = "indonesian-nlp/wav2vec2-indonesian-javanese-sundanese"
        }
    }

    $RawDir = Join-Path $Root "experiments\data\${RunName}_libra_raw"
    $CorpusDir = Join-Path $Root "experiments\data\${RunName}_corpus"
    $RunDir = Join-Path $Root "experiments\runs\$RunName"
    $ModelDir = Join-Path $Root "experiments\models\$RunName"
    $EvalDir = Join-Path $Root "experiments\eval\$RunName"
    $GateDir = Join-Path $EvalDir "gate"
    $UtmosDir = Join-Path $EvalDir "utmos_wavs"

    function Invoke-Step {
        param([string]$Label, [string[]]$ArgsList)
        Write-Host "`n=== $Label ===" -ForegroundColor Cyan
        & $Py -I @ArgsList
        if ($LASTEXITCODE -ne 0) {
            throw "$Label failed with exit code $LASTEXITCODE"
        }
    }

    if (-not $SkipGenerate) {
        $GenArgs = @(
            "experiments/build_libra_corpus.py",
            "--libra-dir", $LibraDir,
            "--backend", "cuda",
            "--batch-size", "$BatchSize",
            "--out", $RawDir,
            "--limit", "$Limit",
            "--seed", "$Seed",
            "--voices"
        ) + $Voices + @("--manifests") + $Manifests
        if ($LibraExtraSite) {
            $GenArgs += @("--extra-site", $LibraExtraSite)
        }
        Invoke-Step "1/6 Generate Libra-TTS GPU corpus (target 4-6h)" $GenArgs
    }

    if (-not $SkipExtract) {
        $ExtractArgs = @(
            "experiments/prepare_human_corpus.py",
            "--input", (Join-Path $RawDir "libra_meta.jsonl"),
            "--out", $CorpusDir,
            "--aligner-dir", $AlignerDir,
            "--min-match", "0.95",
            "--overwrite"
        )
        Invoke-Step "2/6 Extract FARGAN features + CUDA CTC alignment (--min-match 0.95)" $ExtractArgs
    }

    if (-not $SkipTrain) {
        $TrainArgs = @(
            "src_id/train.py",
            "--data", (Join-Path $CorpusDir "manifest.jsonl"),
            "--out", $RunDir,
            "--from-scratch",
            "--width", "192",
            "--decoder-layers", "4",
            "--channel-weights", "fargan-clean",
            "--std-weight", "0.35",
            "--delta-weight", "0.25",
            "--steps", "$TrainSteps",
            "--batch-size", "$TrainBatchSize",
            "--lr", "$LearningRate",
            "--min-lr", "$MinLr",
            "--warmup", "$Warmup",
            "--amp", $Amp,
            "--device", "cuda",
            "--seed", "$Seed"
        )
        Invoke-Step "3/6 Train Path B wide PiVo acoustic (width=192, decoder_layers=4)" $TrainArgs
    }

    $ExportArgs = @(
        "experiments/export_onnx.py",
        "--ckpt", (Join-Path $RunDir "best.pt"),
        "--pivo-dir", "PiVo-1.4M",
        "--out", $ModelDir,
        "--name", "PiVo-ID-Wide-3.5M"
    )
    Invoke-Step "4/6 Export ONNX + verify PyTorch/ONNX parity" $ExportArgs

    New-Item -ItemType Directory -Force -Path $GateDir | Out-Null
    $GateProbes = @(
        @{ Name = "pi_id.wav"; Lang = "id"; Voice = 0; Text = "Selamat pagi, layanan administrasi kampus dibuka pada hari Senin pukul delapan pagi." },
        @{ Name = "vo_id.wav"; Lang = "id"; Voice = 1; Text = "Kereta api ekspres menuju Bandung berangkat tepat waktu dari stasiun utama." }
    )
    foreach ($Probe in $GateProbes) {
        $OutWav = Join-Path $GateDir $Probe.Name
        if (Test-Path $OutWav) { Remove-Item $OutWav -Force }
        $VerifyArgs = @(
            "experiments/verify_onnx_release.py",
            "--model", $ModelDir,
            "--lang", $Probe.Lang,
            "--voice-id", "$($Probe.Voice)",
            "--aligner-dir", $AlignerDir,
            "--text", $Probe.Text,
            "--out", $OutWav
        )
        Invoke-Step "5/6 Verify ONNX release gate ($($Probe.Name))" $VerifyArgs
    }

    New-Item -ItemType Directory -Force -Path $UtmosDir | Out-Null
    $UtmosSentences = @(
        "Selamat pagi, apa kabar? Semoga hari ini berjalan lancar dan menyenangkan.",
        "Layanan administrasi kampus dibuka pada hari Senin hingga Jumat pukul delapan pagi.",
        "Pemerintah daerah menyiapkan jalur transportasi umum yang lebih cepat dan nyaman.",
        "Hujan deras yang turun sejak sore membuat beberapa ruas jalan utama tergenang air."
    )
    $Idx = 0
    foreach ($Sent in $UtmosSentences) {
        foreach ($VoiceId in @(0, 1)) {
            $OutWav = Join-Path $UtmosDir ("sample_{0:D2}_v{1}.wav" -f $Idx, $VoiceId)
            if (Test-Path $OutWav) { Remove-Item $OutWav -Force }
            Invoke-Step "6a/6 Render UTMOS sample ($($OutWav | Split-Path -Leaf))" @(
                "experiments/render_narration.py",
                "--model", $ModelDir,
                "--lang", "id",
                "--voice-id", "$VoiceId",
                "--text", $Sent,
                "--out", $OutWav
            )
        }
        $Idx++
    }

    Invoke-Step "6b/6 Score UTMOS" @(
        "experiments/eval_utmos.py",
        $UtmosDir,
        "--device", "cuda",
        "--out-json", (Join-Path $EvalDir "utmos.json")
    )

    Write-Host "`nPath B wide pipeline complete: $ModelDir" -ForegroundColor Green
} finally {
    Pop-Location
}
