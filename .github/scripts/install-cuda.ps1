# Нативные компоненты CUDA для сборки whisper.cpp без драйвера и GPU.
$ErrorActionPreference = 'Stop'
$arch = switch ($env:RUNNER_ARCH) {
    'X64'   { 'x64' }
    'ARM64' { 'arm64' }
    default { throw "Unsupported Windows runner: $env:RUNNER_ARCH" }
}
$platform = if ($arch -eq 'x64') { 'windows-x86_64' } else { 'windows-arm64' }
$base = 'https://developer.download.nvidia.com/compute/cuda/redist'
$manifest = Invoke-RestMethod "$base/redistrib_13.5.0.json"
$root = Join-Path $env:RUNNER_TEMP 'cuda'
New-Item -ItemType Directory -Force -Path $root | Out-Null

foreach ($component in 'cccl', 'cuda_crt', 'cuda_cudart', 'cuda_nvcc', 'libnvvm', 'libcublas') {
    $package = $manifest.$component.$platform
    if (!$package) { throw "Missing $component for $platform" }
    $archive = Join-Path $env:RUNNER_TEMP "$component.zip"
    curl.exe -fsSL --retry 3 -o $archive "$base/$($package.relative_path)"
    if ($LASTEXITCODE -ne 0) { throw "Failed to download $component" }
    if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne $package.sha256) {
        throw "SHA-256 mismatch for $component"
    }
    tar.exe -xf $archive -C $root --strip-components 1
    if ($LASTEXITCODE -ne 0) { throw "Failed to extract $component" }
    Remove-Item -LiteralPath $archive
}

# whisper-rs-sys 0.15 ищет lib/x64 даже на ARM64. MSVC также читает LIB.
"LIB=$root\lib\$arch;$env:LIB" >> $env:GITHUB_ENV
"CUDA_PATH=$root" >> $env:GITHUB_ENV
"$root\bin" >> $env:GITHUB_PATH
"$root\bin\$arch" >> $env:GITHUB_PATH
& "$root\bin\nvcc.exe" --version
if ($LASTEXITCODE -ne 0) { throw 'nvcc failed' }
