@echo off
REM One-time setup for Windows. Run from the project folder:  setup.bat
REM Creates a virtual environment with Python 3.12 (or 3.11) and installs everything.

set PY=
py -3.12 --version >nul 2>&1 && set PY=py -3.12
if not defined PY py -3.11 --version >nul 2>&1 && set PY=py -3.11
if not defined PY (
    echo Python 3.12 or 3.11 was not found.
    echo Install it with:  winget install -e --id Python.Python.3.12
    echo Then close and reopen this terminal and run setup.bat again.
    exit /b 1
)

echo Using:
%PY% --version
%PY% -m venv .venv
if errorlevel 1 (
    echo Could not create the virtual environment.
    exit /b 1
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
if errorlevel 1 (
    echo Installing the libraries failed. Check your internet connection and try again.
    exit /b 1
)
echo.
echo Setup complete. Start the app with:
echo     .venv\Scripts\activate
echo     streamlit run app.py
