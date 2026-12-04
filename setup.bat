@echo off
setlocal
cd /d "%~dp0"
echo Checking Python 3.11 or 3.12...
set "PY="
py -3.12 -c "import sys; assert sys.maxsize > 2**32" >nul 2>&1 && set "PY=py -3.12"
if not defined PY py -3.11 -c "import sys; assert sys.maxsize > 2**32" >nul 2>&1 && set "PY=py -3.11"
if not defined PY python -c "import sys; assert sys.version_info[:2] in ((3,11),(3,12)) and sys.maxsize > 2**32" >nul 2>&1 && set "PY=python"
if not defined PY (
 echo ERROR: Install 64-bit Python 3.11 or 3.12 from python.org and enable the Python launcher or PATH.
 goto fail
)
if not exist ".venv\Scripts\python.exe" (
 echo Creating virtual environment...
 %PY% -m venv ".venv"
 if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -c "import sys; assert sys.version_info[:2] in ((3,11),(3,12)) and sys.maxsize > 2**32" || goto fail
echo Installing CPU PyTorch and dependencies. This can take several minutes...
".venv\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu torchvision==0.22.1+cpu
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -c "import torch; assert torch.version.cuda is None" || goto fail
echo Downloading model weights...
".venv\Scripts\python.exe" -m src.download_models
if errorlevel 1 goto fail
echo Running tests...
".venv\Scripts\python.exe" -m pytest -q
if errorlevel 1 goto fail
echo Setup completed successfully. Run run.bat to start.
pause
exit /b 0
:fail
echo Setup failed. Review the error above.
echo Check internet access and disk space. If the virtual environment is broken,
echo delete the .venv folder and run setup.bat again. See README troubleshooting.
pause
exit /b 1
