@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo ERROR: Virtual environment not found. Run setup.bat first.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" -m pytest -q
if errorlevel 1 (
 echo Tests failed. Review the output above.
 pause
 exit /b 1
)
echo Tests passed.
pause
exit /b 0
