<#
.SYNOPSIS
Play against an exported model in crforge's visualizer.

.DESCRIPTION
Opens crforge's debug visualizer with the model on the top (red) side and you on the bottom
(blue). The model draws its moves as the exit test does: card 0.7 (the chance to play at all kept
as the model gives it), tile 0.3. R starts a new battle (the next seed); J shows the model's odds
and win estimate, K its tile heatmap.

Export the model first (a recurrent model is checked against a battle played in PyTorch):
    python -m clashai.export.onnx --checkpoint <run>\best.pt --check-battle

.EXAMPLE
scripts\play.ps1 -Run ppo5
Piggies EQ mirror against ppo5's best.

.EXAMPLE
scripts\play.ps1 -Run ppo6 -MyDeck hog_26
Your deck from clashai.decks.REFERENCE_DECKS or EXTRA_DECKS by name (mk_hero_balloon: Evo Mega
Knight, Hero Balloon, Evo Lumberjack...), or eight card row names separated by commas (with
-MySlots, the slot flags: evolution 1, hero 2).
#>
param(
    [string]$Run,
    [string]$Model,
    [string]$MyDeck = "piggies_eq",
    [string]$MySlots,
    [double]$CardTemperature = 0.7,
    [double]$TileTemperature = 0.3,
    [int]$Seed = 0,
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$data = "D:\ml-data\clash-ai"
$python = "$data\venv\Scripts\python.exe"

if (-not $Model) {
    if (-not $Run) { throw "give -Run <run> (its export under $data\runs\onnx) or -Model <file.onnx>" }
    $Model = "$data\runs\onnx\$Run.onnx"
}
if (-not (Test-Path $Model)) {
    throw "no model at $Model; export it: python -m clashai.export.onnx --checkpoint <run>\best.pt --check-battle"
}
$Model = (Resolve-Path $Model).Path -replace '\\', '/'

if ($MyDeck -notmatch ",") {
    # A deck of clashai.decks by name: its cards and slot flags.
    $env:CLASHAI_NO_ENGINE_BUILD = "1"
    $line = & $python -c "import sys; from clashai.decks import REFERENCE_DECKS as R, EXTRA_DECKS as E; d = {**R, **E}.get(sys.argv[1]); print(','.join(d.cards) + ' ' + ','.join(map(str, d.slots(1))) if d else '')" $MyDeck
    if (-not $line) { throw "no deck $MyDeck in clashai.decks.REFERENCE_DECKS or EXTRA_DECKS" }
    $MyDeck, $MySlots = $line.Trim() -split " "
}

$modelArgs = @("--model", $Model, "--my-deck", $MyDeck)
if ($MySlots) { $modelArgs += @("--my-slots", $MySlots) }
$modelArgs += @("--model-temperature", "$CardTemperature", "--model-temperature-mode", "inner",
                "--model-tile-temperature", "$TileTemperature", "--seed", "$Seed")
$gradleArgs = @("--no-daemon", ":desktop:run", "-Pcrforge.dataVersion=16.635.8",
                "-Pcrforge.assetSource=cdn", "-Pcrforge.cache=D:/ml-data/clash-ai/crforge-cache",
                "--args=$($modelArgs -join ' ')")
if ($DryRun) {
    Write-Output "gradlew.bat $($gradleArgs -join ' ')"
    return
}
$env:GRADLE_USER_HOME = "$data\gradle-home"
$env:JAVA_HOME = (Get-ChildItem "C:\Program Files\Eclipse Adoptium" -Directory -Filter "jdk-21*" |
    Sort-Object Name | Select-Object -Last 1).FullName
Push-Location "$repo\third_party\crforge"
try { & .\gradlew.bat @gradleArgs } finally { Pop-Location }
