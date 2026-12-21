param(
    [string]$TargetDir = "$HOME\.agents\skills\hd2d-art-pipeline",
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$SourceSkill = Join-Path $RepoRoot "skills\hd2d-art-pipeline"

function Test-IsHd2dSkillFrontmatter {
    param([string]$SkillMdPath)
    if (-not (Test-Path -LiteralPath $SkillMdPath)) {
        return $false
    }
    $Lines = Get-Content -LiteralPath $SkillMdPath -Encoding UTF8
    if ($Lines.Count -lt 3 -or $Lines[0].Trim() -ne '---') {
        return $false
    }
    for ($i = 1; $i -lt $Lines.Count; $i++) {
        $Line = $Lines[$i].Trim()
        if ($Line -eq '---') {
            return $false
        }
        if ($Line -match '^name:\s*hd2d-art-pipeline\s*$') {
            return $true
        }
    }
    return $false
}

if (-not (Test-Path -LiteralPath (Join-Path $SourceSkill "SKILL.md")) -or -not (Test-Path -LiteralPath (Join-Path $SourceSkill "scripts\hd2d_art.py"))) {
    throw "Source skill directory is incomplete or missing: $SourceSkill"
}

if ([string]::IsNullOrWhiteSpace($TargetDir)) {
    throw "Refusing empty target path."
}

$FullTarget = [System.IO.Path]::GetFullPath($TargetDir).TrimEnd('\', '/')
$FullHome = [System.IO.Path]::GetFullPath($HOME).TrimEnd('\', '/')
$RootPath = [System.IO.Path]::GetPathRoot($FullTarget).TrimEnd('\', '/')
if ($FullTarget -eq $RootPath -or $FullTarget -eq $FullHome) {
    throw "Refusing unsafe target path: $FullTarget"
}

$Existing = $false
if (Test-Path -LiteralPath $FullTarget) {
    $Item = Get-Item -LiteralPath $FullTarget -Force
    if ($Item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
        throw "Refusing to operate on symlink/junction target: $FullTarget"
    }
    if (-not $Force) {
        throw "Target already exists: $FullTarget. Re-run with -Force to replace an existing hd2d-art-pipeline install."
    }
    if (-not $Item.PSIsContainer) {
        throw "Refusing to overwrite non-directory target: $FullTarget"
    }
    $TargetSkillMd = Join-Path $FullTarget "SKILL.md"
    if (-not (Test-IsHd2dSkillFrontmatter -SkillMdPath $TargetSkillMd)) {
        throw "Refusing -Force overwrite: target SKILL.md YAML frontmatter does not declare 'name: hd2d-art-pipeline'."
    }
    $Existing = $true
}

$Parent = Split-Path -Parent $FullTarget
$Leaf = Split-Path -Leaf $FullTarget
if (-not (Test-Path -LiteralPath $Parent)) {
    New-Item -ItemType Directory -Force -Path $Parent | Out-Null
}

$StagingDir = Join-Path $Parent (".$Leaf.staging.$PID")
$BackupDir = Join-Path $Parent (".$Leaf.bak.$PID")

try {
    if (Test-Path -LiteralPath $StagingDir) {
        Remove-Item -LiteralPath $StagingDir -Recurse -Force
    }
    Copy-Item -LiteralPath $SourceSkill -Destination $StagingDir -Recurse -Force

    if (-not (Test-Path -LiteralPath (Join-Path $StagingDir "SKILL.md")) -or -not (Test-Path -LiteralPath (Join-Path $StagingDir "scripts\hd2d_art.py"))) {
        throw "Staged copy verification failed; aborting without modifying target."
    }

    if ($Existing) {
        if (Test-Path -LiteralPath $BackupDir) {
            Remove-Item -LiteralPath $BackupDir -Recurse -Force
        }
        Move-Item -LiteralPath $FullTarget -Destination $BackupDir
        try {
            Move-Item -LiteralPath $StagingDir -Destination $FullTarget
        }
        catch {
            $SwapErr = $_
            if ((Test-Path -LiteralPath $BackupDir) -and (-not (Test-Path -LiteralPath $FullTarget))) {
                Move-Item -LiteralPath $BackupDir -Destination $FullTarget
                if (-not (Test-IsHd2dSkillFrontmatter -SkillMdPath (Join-Path $FullTarget "SKILL.md"))) {
                    throw "Swap failed and restored target failed frontmatter check."
                }
            }
            throw $SwapErr
        }
        Remove-Item -LiteralPath $BackupDir -Recurse -Force
    }
    else {
        Move-Item -LiteralPath $StagingDir -Destination $FullTarget
    }
}
finally {
    if (Test-Path -LiteralPath $StagingDir) {
        Remove-Item -LiteralPath $StagingDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "Installed hd2d-art-pipeline skill to: $FullTarget"
Write-Host "Verify dependencies with: python -B `"$FullTarget\scripts\hd2d_art.py`" doctor"
