#!/usr/bin/env bash
# Bangladesh Real Estate & House Price Predictor - Automated Launch Script
set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "========================================================"
echo "🏡 Bangladesh Real Estate & House Price Predictor"
echo "========================================================"

# 1. Detect Python 3
if command -v python3 &>/dev/null; then
    PY_BIN="python3"
elif command -v python &>/dev/null; then
    PY_BIN="python"
else
    echo "❌ Error: Python 3 is not installed or not in your PATH."
    echo "   Please install Python 3.10+ to continue."
    exit 1
fi

PY_VER=$($PY_BIN -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "✔ Detected Python $PY_VER ($($PY_BIN -c "import sys; print(sys.executable)"))"

# 2. Setup Virtual Environment (Safe from PEP 668 on modern Linux)
VENV_DIR="$PROJECT_DIR/.venv"

if [ ! -d "$VENV_DIR" ]; then
    echo "⚙ Creating isolated virtual environment in .venv..."
    if ! $PY_BIN -m venv "$VENV_DIR" 2>/dev/null; then
        echo "❌ Error: Could not create virtual environment (.venv)."
        echo "   On Debian / Ubuntu / Linux Mint, run:"
        echo "      sudo apt update && sudo apt install -y python3-venv"
        echo "   On Fedora, run:"
        echo "      sudo dnf install -y python3"
        echo "   On Arch Linux, run:"
        echo "      sudo pacman -Syu python"
        exit 1
    fi
    echo "✔ Virtual environment created successfully."
fi

# 3. Activate Virtual Environment
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

# 4. Install / Update Dependencies
echo "📦 Checking and installing dependencies..."
python -m pip install --upgrade pip --quiet
python -m pip install -r requirements.txt --quiet
echo "✔ Dependencies are up to date."

# 5. Handle Verification Mode (--check / --dry-run)
if [ "$1" == "--check" ] || [ "$1" == "--dry-run" ]; then
    echo "--------------------------------------------------------"
    echo "🔍 Running auto-install verification test..."
    python -c "
import streamlit, sklearn, pandas, numpy, joblib, xgboost
print('✔ All core ML packages (streamlit, scikit-learn, xgboost, pandas, numpy, joblib) imported successfully!')
"
    python -c "
import joblib, json, os
base = '.'
model = joblib.load(os.path.join(base, 'models', 'model.pkl'))
city = joblib.load(os.path.join(base, 'models', 'label_encoder_city.pkl'))
loc = joblib.load(os.path.join(base, 'models', 'label_encoder_location.pkl'))
print('✔ Pre-trained model estimators and label encoders loaded successfully!')
"
    echo "========================================================"
    echo "🎉 Verification passed! Auto-install functions perfectly."
    echo "========================================================"
    exit 0
fi

# 6. Launch Streamlit Application
echo "🚀 Launching application at http://localhost:8501..."
exec streamlit run app.py
