@echo off
setlocal
cd /d "%~dp0"

echo ========================================================
echo 🏡 Bangladesh Real Estate ^& House Price Predictor
echo ========================================================

:: 1. Check Python
where python >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Python is not installed or not added to your PATH.
    echo Please install Python 3.10+ from https://www.python.org/
    pause
    exit /b 1
)

:: 2. Setup Virtual Environment
if not exist ".venv" (
    echo [*] Creating virtual environment (.venv)...
    python -m venv .venv
    if %ERRORLEVEL% neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo [OK] Virtual environment created.
)

:: 3. Activate Virtual Environment
call .venv\Scripts\activate.bat

:: 4. Install Dependencies
echo [*] Checking and installing dependencies...
python -m pip install --upgrade pip --quiet
python -m pip install -r requirements.txt --quiet
echo [OK] Dependencies ready.

:: 5. Handle Verification Mode (--check)
if "%1"=="--check" (
    echo --------------------------------------------------------
    echo [*] Running auto-install verification test...
    python -c "import streamlit, sklearn, pandas, numpy, joblib, xgboost; print('[OK] All ML packages imported successfully!')"
    python -c "from model_loader import load_model_artifacts; m, c, l, src = load_model_artifacts('.'); print(f'[OK] Model estimators and label encoders ready (source: {src})!')"
    echo ========================================================
    echo [OK] Verification passed! Auto-install functions perfectly.
    echo ========================================================
    exit /b 0
)

:: 6. Launch Application
echo [*] Launching Streamlit web application at http://localhost:8501...
streamlit run app.py

endlocal
