param(
    [Parameter(Mandatory=$true)]
    [string]$BoardIp,
    [string]$BoardUser = "mendel",
    [string]$VideoPath = "videos/classroom_test.mp4"
)

$ErrorActionPreference = "Stop"

function Invoke-External {
    param(
        [Parameter(Mandatory=$true)]
        [scriptblock]$Command,
        [Parameter(Mandatory=$true)]
        [string]$Step
    )

    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed: $Step (exit code $LASTEXITCODE)"
    }
}

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$modelPath = Join-Path $root "local_artifacts\student_behavior_int8.tflite"
$labelsPath = Join-Path $root "local_artifacts\labels.txt"
$runtimeScript = Join-Path $root "attention_system_dataset_tflite.py"

if (!(Test-Path $modelPath)) {
    throw "Missing model file: $modelPath"
}
if (!(Test-Path $labelsPath)) {
    throw "Missing labels file: $labelsPath"
}
if (!(Test-Path $runtimeScript)) {
    throw "Missing runtime script: $runtimeScript"
}

$target = "$BoardUser@$BoardIp"
Write-Host "Checking SSH to $target ..."
Invoke-External -Step "SSH connectivity check" -Command {
    ssh -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new -o BatchMode=yes $target "echo SSH_OK"
}

Write-Host "Creating directories on board ..."
Invoke-External -Step "Create remote directories" -Command {
    ssh -o StrictHostKeyChecking=accept-new -o BatchMode=yes $target "mkdir -p ~/student_attention/models ~/student_attention/videos ~/student_attention/frames"
}

Write-Host "Uploading model and scripts ..."
Invoke-External -Step "Upload model" -Command {
    scp -o StrictHostKeyChecking=accept-new -o BatchMode=yes $modelPath "$target`:~/student_attention/models/student_behavior_int8.tflite"
}
Invoke-External -Step "Upload labels" -Command {
    scp -o StrictHostKeyChecking=accept-new -o BatchMode=yes $labelsPath "$target`:~/student_attention/models/labels.txt"
}
Invoke-External -Step "Upload runtime script" -Command {
    scp -o StrictHostKeyChecking=accept-new -o BatchMode=yes $runtimeScript "$target`:~/student_attention/attention_system_dataset_tflite.py"
}

Write-Host "Downloading face detector on board ..."
Invoke-External -Step "Download face detector" -Command {
    ssh -o StrictHostKeyChecking=accept-new -o BatchMode=yes $target "cd ~/student_attention/models && wget -nc https://github.com/google-coral/test_data/raw/master/ssd_mobilenet_v2_face_quant_postprocess_edgetpu.tflite -O face_detector_edgetpu.tflite"
}

Write-Host "Installing required packages on board ..."
Invoke-External -Step "Install remote packages" -Command {
    ssh -o StrictHostKeyChecking=accept-new -o BatchMode=yes $target "sudo apt update && sudo apt install -y python3-opencv opencv-data"
}

Write-Host "Starting attention system ..."
Invoke-External -Step "Run attention system" -Command {
    ssh -o StrictHostKeyChecking=accept-new -o BatchMode=yes $target "cd ~/student_attention && python3 attention_system_dataset_tflite.py --video $VideoPath --face_model models/face_detector_edgetpu.tflite --behavior_model models/student_behavior_int8.tflite --labels models/labels.txt --face_threshold 0.05"
}
