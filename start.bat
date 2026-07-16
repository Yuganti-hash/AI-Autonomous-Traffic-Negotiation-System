@echo off
echo ===========================================
echo   AI Traffic Negotiation System
echo ===========================================

:: Kill any process already using port 8000
echo Checking for existing server on port 8000...
for /f "tokens=5" %%a in ('netstat -ano 2^>nul ^| findstr ":8000 "') do (
    echo Stopping old server (PID %%a)...
    taskkill /PID %%a /F >nul 2>&1
)
timeout /t 1 /noisy >nul

:: Activate venv and start
cd /d "%~dp0backend"
call "%~dp0venv\Scripts\activate.bat"
echo Starting server at http://localhost:8000 ...
echo.
python main.py
pause
