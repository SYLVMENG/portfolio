@echo off
rem Green P demo. Double-click to start. First run installs packages (needs internet, 1-2 min).
cd /d "%~dp0"

if not exist ".venv\Scripts\streamlit.exe" (
    echo First run: installing packages. This takes 1-2 minutes...
    python -m venv .venv || goto :error
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt || goto :error
)

echo Starting the demo. The browser opens at http://localhost:8501
echo Keep this window open during the demo. Close it to stop.
start "" cmd /c "timeout /t 5 >nul & start http://localhost:8501"
".venv\Scripts\streamlit.exe" run app.py
pause
exit /b

:error
echo.
echo Setup failed. Check that Python 3.14 is installed and "python" works in a terminal.
pause
