#Requires -Version 5.1
$ErrorActionPreference = "Stop"

# q4z native Windows installer: installs Zig 0.17.1 locally (Zig + C23 Clang + ASM + linker),
# compiles q4z.exe with -Dcpu=native --release=fast, and prints coding-agent commands.

$Q4ZHome = if ($env:Q4Z_HOME) { $env:Q4Z_HOME } else { Join-Path $HOME ".q4z" }
$BinDir  = Join-Path $Q4ZHome "bin"
$ToolDir = Join-Path $Q4ZHome "toolchain"
$ZigVer  = "0.17.1"
$ModelRepo = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"

New-Item -ItemType Directory -Force -Path $BinDir, $ToolDir, (Join-Path $Q4ZHome "models") | Out-Null

Write-Host "`n==> 1/3 Checking Zig $ZigVer toolchain" -ForegroundColor Cyan
$ZigCmd = Get-Command zig -ErrorAction SilentlyContinue
if ($ZigCmd) {
    $ZigBin = $ZigCmd.Source
} else {
    $ZigDir = Join-Path $ToolDir "zig-x86_64-windows-$ZigVer"
    $ZigBin = Join-Path $ZigDir "zig.exe"
    if (-not (Test-Path $ZigBin)) {
        $ZipPath = Join-Path $ToolDir "zig.zip"
        $ZigUrl  = "https://ziglang.org/download/$ZigVer/zig-x86_64-windows-$ZigVer.zip"
        Write-Host "Downloading Zig $ZigVer ..."
        Invoke-WebRequest -Uri $ZigUrl -OutFile $ZipPath
        Expand-Archive -Path $ZipPath -DestinationPath $ToolDir -Force
        Remove-Item $ZipPath -Force
    }
}
Write-Host "Using: $(& $ZigBin version) ($ZigBin)"

Write-Host "`n==> 2/3 Building q4z.exe with -Dcpu=native --release=fast" -ForegroundColor Cyan
$SrcDir = Get-Location
if (-not (Test-Path (Join-Path $SrcDir "build.zig"))) {
    $SrcDir = Join-Path $Q4ZHome "src"
    if (Test-Path (Join-Path $SrcDir ".git")) {
        git -C $SrcDir pull --ff-only
    } else {
        git clone --depth 1 https://github.com/bybrooklyn/qwen4.zig.git $SrcDir
    }
}
Push-Location $SrcDir
& $ZigBin build -Dcpu=native --release=fast
Copy-Item "zig-out\bin\q4z.exe" (Join-Path $BinDir "q4z.exe") -Force
Pop-Location
Write-Host "Installed: $(Join-Path $BinDir 'q4z.exe')"

Write-Host "`n==> 3/3 Model & Coding Agent Setup" -ForegroundColor Cyan
Write-Host "Target model: $ModelRepo"
Write-Host "  1) Pull & pack model:   q4z pull"
Write-Host "  2) Start local server:  q4z serve --model $Q4ZHome\models\qwen4.qpk --tokenizer $Q4ZHome\models\tokenizer.json"
Write-Host "  3) Launch your agent:   q4z claude | q4z codex | q4z pi --persist | q4z hermes"
Write-Host "`nq4z install complete." -ForegroundColor Green
