@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto missing
if not exist "models\pose_landmarker_lite.task" goto missing
if not exist "models\yolo11n-pose.pt" goto missing
".venv\Scripts\python.exe" -c "import cv2, mediapipe, ultralytics, numpy, pandas, matplotlib, streamlit, imageio_ffmpeg, torch; assert torch.version.cuda is None" 
if errorlevel 1 goto missing
echo Starting Streamlit. Stop it with Ctrl+C in this window.
echo Opening http://localhost:8501 in your default browser...
start "" "http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
if errorlevel 1 (
 echo ERROR: Streamlit stopped with an error. Check the message above and README.
 pause
 exit /b 1
)
echo Streamlit stopped.
pause
exit /b 0
:missing
echo ERROR: Environment, CPU libraries, or model files are missing. Run setup.bat first.
pause
exit /b 1
