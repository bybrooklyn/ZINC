#Requires -Version 5.1
$ErrorActionPreference = "Stop"

# zinc Windows installer. zinc does NOT build on Windows yet: the code is Linux only (a cross
# build for x86_64-windows fails, e.g. no libdl). This script will fail at the build step;
# use install.sh on Linux.

Write-Warning "zinc does not build on Windows yet: expect the build step to fail. Use install.sh on Linux."

$ZincHome = if (!(Test-Path (Join-Path $HOME ".zinc")) -and (Test-Path (Join-Path $HOME ".q4z"))) {
    Join-Path $HOME ".q4z"
} else { Join-Path $HOME ".zinc" }
$BinDir  = Join-Path $ZincHome "bin"
$ToolDir = Join-Path $ZincHome "toolchain"
$ZigVer  = "0.17.1"
$ModelRepo = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"

New-Item -ItemType Directory -Force -Path $BinDir, $ToolDir, (Join-Path $ZincHome "models") | Out-Null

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

Write-Host "`n==> 2/3 Building zinc.exe with -Dcpu=native --release=fast" -ForegroundColor Cyan
$SrcDir = Get-Location
if (-not (Test-Path (Join-Path $SrcDir "build.zig"))) {
    $SrcDir = Join-Path $ZincHome "src"
    if (Test-Path (Join-Path $SrcDir ".git")) {
        git -C $SrcDir pull --ff-only
    } else {
        git clone --depth 1 https://github.com/bybrooklyn/zinc.git $SrcDir
    }
}
Push-Location $SrcDir
& $ZigBin build -Dcpu=native --release=fast
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "zinc: the build failed (zinc does not build on Windows yet)" }
Copy-Item "zig-out\bin\zinc.exe" (Join-Path $BinDir "zinc.exe") -Force
Pop-Location
Write-Host "Installed: $(Join-Path $BinDir 'zinc.exe')"

Write-Host "`n==> 3/3 Model & Coding Agent Setup" -ForegroundColor Cyan
Write-Host "Target model: $ModelRepo"
Write-Host "  1) Download the model:  zinc pull --run   (~104 GiB)"
Write-Host "  2) Build the experts:   zinc quant --bitplane --model $ZincHome\models\raw --out $ZincHome\models\experts.q4x"
Write-Host "  3) Start local server:  zinc serve --model $ZincHome\models\raw"
Write-Host "  4) Launch your agent:   zinc claude | zinc codex | zinc pi --persist | zinc hermes"
Write-Host "`nzinc install complete." -ForegroundColor Green
