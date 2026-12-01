@echo off
REM One-time setup for Windows. Run from the project folder: setup.bat
python -m venv .venv
if errorlevel 1 (
    echo Could not create the virtual environment. Is Python 3.11 or 3.12 installed and on PATH?
    exit /b 1
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
echo.
echo Setup complete. Start the app with:
echo     .venv\Scripts\activate
echo     streamlit run app.py
