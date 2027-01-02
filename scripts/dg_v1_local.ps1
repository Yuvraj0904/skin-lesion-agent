[CmdletBinding(DefaultParameterSetName='Verify')]
param(
    [Parameter(Mandatory,ParameterSetName='Activate')]
    [switch]$Activate,
    [Parameter(Mandatory,ParameterSetName='Rollback')]
    [switch]$Rollback
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$pin = '2056833771a5527f4a59e539980c37cb70f37910eaff3f151acf315219626690'
$previous = @{}
foreach ($name in 'ML_MODEL_DIR','ML_METADATA_SHA256','ML_GEMINI_EXPLANATIONS') {
    $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
Push-Location $repo
try {
    if (!$Rollback) {
        $target = if ($Activate) { 'artifacts/approved/dg-v1' } else { 'artifacts/staging/dg-v1' }
        & .\.venv-ml\Scripts\python.exe -c "import sys; from ml.verified_bundle import stage; p=stage('artifacts/dg-v1-verified.zip',sys.argv[1]); print(p.version,p.digest)" $target
        if ($LASTEXITCODE -ne 0) { throw 'Bundle verification failed' }
        if (!$Activate) { return }
        $env:ML_MODEL_DIR = (Resolve-Path "$target/bundle").Path
        $env:ML_METADATA_SHA256 = $pin
    } else {
        $env:ML_MODEL_DIR = './artifacts/approved'
        $env:ML_METADATA_SHA256 = ''
    }
    $env:ML_GEMINI_EXPLANATIONS = 'false'
    docker compose config --quiet
    if ($LASTEXITCODE -ne 0) { throw 'Invalid Compose configuration' }
    docker compose up -d --build --wait
    if ($LASTEXITCODE -ne 0) { throw 'Compose startup failed' }
    $check = @'
import os, json, urllib.request
request = urllib.request.Request("http://127.0.0.1:8000/api/v1/ml/status",
    headers={"X-Internal-Service-Token": os.environ["INTERNAL_SERVICE_TOKEN"]})
with urllib.request.urlopen(request, timeout=10) as response:
    status = json.load(response)["data"]
pin = os.environ.get("ML_METADATA_SHA256")
expected = {"available": bool(pin), "version": "dg-v1" if pin else None,
            "artifact_sha256": pin or None}
if status != expected:
    raise RuntimeError("Unexpected local model status")
print("Verified service status", status["available"], status["version"])
'@
    $check | docker compose exec -T agent-service python -
    if ($LASTEXITCODE -ne 0) { throw 'Model status verification failed. Use -Rollback.' }
    $rw = docker inspect skin-lesion-agent-service --format '{{range .Mounts}}{{if eq .Destination "/models"}}{{.RW}}{{end}}{{end}}'
    if ($LASTEXITCODE -ne 0 -or $rw -ne 'false') { throw 'Expected a read-only model mount' }
} finally {
    foreach ($name in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
    }
    Pop-Location
}
