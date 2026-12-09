@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Create the virtual environment and install requirements first.
  exit /b 1
)
call ".venv\Scripts\activate.bat"
python tools\download_models.py
if errorlevel 1 exit /b 1
echo Models downloaded and SHA-256 verified.
echo This is a developer setup step; the application itself never downloads models.
endlocal
