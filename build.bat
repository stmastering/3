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

call ".venv\Scripts\activate.bat"
python -m PyInstaller --noconfirm --clean retouch.spec
if errorlevel 1 exit /b 1

echo.
echo Build finished. Distribution: dist\RetouchStudio\
echo Copy verified model files into dist\RetouchStudio\models\ before testing.
endlocal
