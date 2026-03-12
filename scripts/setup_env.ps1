param(
    [string]$VenvDir = ".venv"
)

Write-Output "Setting up virtual environment in '$VenvDir'..."

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "Python not found. Please install Python 3.8+ and ensure 'python' is on PATH."
    exit 1
}

python -m venv $VenvDir
Write-Output "Virtual environment created at: $VenvDir"

$activate = Join-Path $VenvDir "Scripts\Activate.ps1"
if (Test-Path $activate) {
    Write-Output "Activating virtual environment..."
    & $activate
} else {
    Write-Warning "Activation script not found. Activate manually: & $VenvDir\Scripts\Activate.ps1"
}

python -m pip install --upgrade pip setuptools
pip install -r requirements.txt

Write-Output "Installation complete. To activate the venv in a new PowerShell session run:`n& $VenvDir\Scripts\Activate.ps1"