@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Create the virtual environment first:
  echo py -3.11 -m venv .venv
  echo .venv\Scripts\activate
  echo pip install -r requirements.txt
  exit /b 1
)

if not exist "models\detector\scrfd_500m.onnx" (
  echo Missing SCRFD model. Run: python tools\download_models.py
  exit /b 1
)
if not exist "models\face_parser\resnet18_v2.onnx" (
  echo Missing BiSeNet parser model. Run: python tools\download_models.py
  exit /b 1
)

call ".venv\Scripts\activate.bat"
python -m PyInstaller --noconfirm --clean retouch.spec
if errorlevel 1 exit /b 1

if not exist "dist\RetouchStudio\RetouchStudio.exe" (
  echo ERROR: executable missing.
  exit /b 1
)
if not exist "dist\RetouchStudio\_internal\models\detector\scrfd_500m.onnx" (
  echo ERROR: SCRFD model was not bundled.
  exit /b 1
)
if not exist "dist\RetouchStudio\_internal\models\face_parser\resnet18_v2.onnx" (
  echo ERROR: BiSeNet model was not bundled.
  exit /b 1
)

echo.
echo Build finished. Offline distribution: dist\RetouchStudio\
endlocal
