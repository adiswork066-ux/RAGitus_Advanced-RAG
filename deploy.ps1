<#
.SYNOPSIS
    Build, load into Kind, roll out to Kubernetes, prune old tags, and port-forward RAGitus.

.EXAMPLE
    .\deploy.ps1
    .\deploy.ps1 -Tag v6
    .\deploy.ps1 -Tag v6 -UiOnly
    .\deploy.ps1 -NoPortForward
#>
param(
    [string]$Tag = ("dev-" + (Get-Date -Format "yyyyMMdd-HHmmss")),
    [string]$Cluster = "ragitus",
    [string]$Namespace = "ragitus",
    [switch]$UiOnly,
    [switch]$ApiOnly,
    [switch]$KeepOldImages,
    [switch]$NoPortForward
)

$ErrorActionPreference = "Stop"
$Image = "ragitus:$Tag"

function Assert-Ok($Step) {
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed ($LASTEXITCODE): $Step"
    }
}

Write-Host "`n[1/5] Building Docker image $Image ..." -ForegroundColor Cyan
docker build -t $Image .
Assert-Ok "docker build"

Write-Host "`n[2/5] Loading $Image into Kind cluster '$Cluster' ..." -ForegroundColor Cyan
kind load docker-image $Image --name $Cluster
Assert-Ok "kind load"

# Capture currently running image tags before updating so unused ones can be cleaned up safely afterward
$CandidateOld = @()
if (-not $KeepOldImages) {
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $CandidateOld = (kubectl -n $Namespace get deployments -o jsonpath="{.items[*].spec.template.spec.containers[*].image}" 2>$null) -split "\s+" |
        Where-Object { $_ -and $_ -like "ragitus:*" -and $_ -ne $Image } |
        Select-Object -Unique
    $ErrorActionPreference = $prevEAP
}

Write-Host "`n[3/5] Updating Kubernetes deployment(s) ..." -ForegroundColor Cyan
if (-not $ApiOnly) {
    kubectl -n $Namespace set image deployment/ragitus-ui ui=$Image
    Assert-Ok "set image ragitus-ui"
}
if (-not $UiOnly) {
    kubectl -n $Namespace set image deployment/ragitus-api api=$Image
    Assert-Ok "set image ragitus-api"
}

if (-not $ApiOnly) {
    kubectl -n $Namespace rollout status deployment/ragitus-ui
    Assert-Ok "rollout status ragitus-ui"
}
if (-not $UiOnly) {
    kubectl -n $Namespace rollout status deployment/ragitus-api
    Assert-Ok "rollout status ragitus-api"
}

Write-Host "`n[4/5] Cleaning up previous unused ragitus image tags ..." -ForegroundColor Cyan
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$StillInUse = (kubectl -n $Namespace get deployments -o jsonpath="{.items[*].spec.template.spec.containers[*].image}" 2>$null) -split "\s+" |
    Where-Object { $_ } |
    Select-Object -Unique
$ToDelete = @($CandidateOld | Where-Object { $_ -notin $StillInUse })
if (-not $KeepOldImages -and $ToDelete.Count -gt 0) {
    foreach ($Old in $ToDelete) {
        Write-Host "  Removing old image $Old ..." -ForegroundColor DarkGray
        docker rmi $Old 2>$null | Out-Null
        docker exec "$Cluster-control-plane" crictl rmi "docker.io/library/$Old" 2>$null | Out-Null
    }
} else {
    Write-Host "  Skipped (no unused old tags or -KeepOldImages set)." -ForegroundColor DarkGray
}
$ErrorActionPreference = $prevEAP

if (-not $NoPortForward) {
    Write-Host "`n[5/5] Starting port-forward -> http://localhost:8501 (Ctrl+C to stop)" -ForegroundColor Green
    kubectl port-forward -n $Namespace svc/ragitus-ui 8501:8501
} else {
    Write-Host "`n[5/5] Done! Image deployed: $Image" -ForegroundColor Green
}
