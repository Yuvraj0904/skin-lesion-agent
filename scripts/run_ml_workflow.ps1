# Run from any working directory. DriveRoot is the existing DermaGuard directory.
[CmdletBinding()]
param(
    [string]$DriveRoot = $env:DG_DRIVE_ROOT,
    [ValidateRange(5,86400)][int]$PollSeconds = 120,
    [switch]$Once,
    [switch]$StatusOnly,
    [switch]$SyncOnly,
    [switch]$NoNotification
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv-ml\Scripts\python.exe'
if ($StatusOnly -and $SyncOnly) { throw 'Choose either -StatusOnly or -SyncOnly.' }

function Find-DermaGuardRoot {
    if ($DriveRoot) {
        $paths = @($DriveRoot)
    } else {
        $paths = @("$HOME\Google Drive\DermaGuard", "$HOME\Google Drive\My Drive\DermaGuard",
                   "$HOME\My Drive\DermaGuard")
        foreach ($disk in Get-PSDrive -PSProvider FileSystem) {
            foreach ($name in 'My Drive','MyDrive','Google Drive','Google Drive\My Drive') {
                $paths += Join-Path $disk.Root "$name\DermaGuard"
            }
        }
        foreach ($dir in Get-ChildItem -LiteralPath $HOME -Filter 'Google Drive*' -Directory) {
            $paths += Join-Path $dir.FullName 'My Drive\DermaGuard'
            $paths += Join-Path $dir.FullName 'DermaGuard'
        }
    }
    $found = @(foreach ($path in $paths) {
        if ((Test-Path -LiteralPath "$path\skin-lesion-agent\ml" -PathType Container) -and
            (Test-Path -LiteralPath "$path\training artifacts" -PathType Container)) {
            (Get-Item -LiteralPath $path).FullName
        }
    })
    $found = @($found | Sort-Object -Unique)
    if ($found.Count -gt 1) { throw "Multiple projects found. Specify -DriveRoot from $found" }
    if (!$found.Count) {
        throw 'DermaGuard is not mounted. Install/start Google Drive for desktop, sign in to the account containing My Drive\DermaGuard and enable streaming or mirroring. For a custom location pass -DriveRoot "G:\My Drive\DermaGuard". No API credentials needed.'
    }
    return $found[0]
}

function Sync-DermaGuardM4([string]$root) {
    $ml = Join-Path $root 'skin-lesion-agent\ml'
    foreach ($name in 'data_loading.py','train_efficientnet.py','requirements-colab.txt') {
        if (!(Test-Path -LiteralPath "$ml\$name" -PathType Leaf)) {
            throw "Missing M3 prerequisite $name. Check the Drive project or wait for sync."
        }
    }
    foreach ($name in 'artifacts.py','evaluate.py','requirements-m4.txt','notebooks\m4_development.ipynb') {
        $source = Join-Path $repo "ml\$name"
        $target = Join-Path $ml $name
        $digest = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
        [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target))
        if (Test-Path -LiteralPath $target) {
            if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -eq $digest) {
                Write-Host "Unchanged $name"
                continue
            }
            # Replace a directory entry, never truncate a linked file in place.
            $temp = "$target.$([guid]::NewGuid()).tmp"
            [IO.File]::Copy($source, $temp)
            [IO.File]::Replace($temp, $target, [System.Management.Automation.Language.NullString]::Value)
        } else {
            [IO.File]::Copy($source, $target)
        }
        if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $digest) {
            throw "Drive copy verification failed for $name"
        }
        Write-Host "Synced $name"
    }
}

$root = Find-DermaGuardRoot
Write-Host "Drive project $root"
if (!$StatusOnly) { Sync-DermaGuardM4 $root }
if ($SyncOnly) { return }
if (!(Test-Path -LiteralPath $python)) { throw 'Missing .venv-ml. See docs/PROJECT_STATUS.md.' }
$options = @('-u','-m','ml.workflow',"$root\training artifacts\m3_full_cv",'--interval',$PollSeconds)
if ($StatusOnly) { $options += '--status' }
if ($Once) { $options += '--once' }
Push-Location -LiteralPath $repo
try {
    & $python @options
    $result = $LASTEXITCODE
} finally { Pop-Location }
if ($result -eq 10) { return } # Waiting or read-only status
if ($result -ne 0) { throw "Workflow failed ($result). No evaluation success reported." }
if (!$NoNotification) {
    try {
        Add-Type -AssemblyName System.Windows.Forms
        Add-Type -AssemblyName System.Drawing
        $icon = New-Object System.Windows.Forms.NotifyIcon
        try {
            $icon.Icon = [Drawing.SystemIcons]::Information
            $icon.Visible = $true
            $icon.ShowBalloonTip(8000, 'DermaGuard M4 complete', "Review $repo\artifacts\workflow\latest.json", 'Info')
            Start-Sleep -Seconds 9
        } finally { $icon.Dispose() }
    } catch { Write-Warning 'Desktop notifications unavailable. See the report path above.' }
}
