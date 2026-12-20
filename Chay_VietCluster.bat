@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -X utf8 app\app.py --port 8501 --open
) else (
    python -X utf8 app\app.py --port 8501 --open
)
if errorlevel 1 (
    echo.
    echo Xem loi phia tren va huong dan trong docs\APP_GUIDE.md.
    echo Neu thieu thu vien, cai requirements-app.txt trong dung moi truong Python.
    pause
    exit /b 1
)
endlocal
