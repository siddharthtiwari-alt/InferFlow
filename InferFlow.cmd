@echo off
setlocal
cd /d "%~dp0"
echo InferFlow Studio
echo [1] View offline comparisons
echo [2] Start or reopen live monitor
echo [3] Rebuild overview from recordings
echo [4] Run tests
choice /c 1234 /n /m "Choose: "
set opt=%errorlevel%
if "%opt%"=="1" goto replay
if not exist ".venv\Scripts\python.exe" python -m venv .venv
.venv\Scripts\python.exe -c "import fastapi,httpx,uvicorn" >nul 2>&1
if errorlevel 1 .venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto end
if "%opt%"=="2" goto live
if "%opt%"=="4" goto tests
.venv\Scripts\python.exe build_studio.py
if errorlevel 1 goto end
:replay
start "" "%~dp0index.html"
exit /b
:live
echo Open http://127.0.0.1:8100/ when ready. Ctrl+C stops a foreground server.
.venv\Scripts\python.exe open_lab.py
if errorlevel 1 goto end
exit /b
:tests
.venv\Scripts\python.exe -m unittest discover -v
:end
pause
