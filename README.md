# 🏡 Bangladesh Real Estate & House Price Predictor

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://bd-real-estate-price-predictor.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Docker Ready](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat&logo=docker&logoColor=white)](https://www.docker.com/)

An interactive Machine Learning web app predicting fair residential property valuations across Bangladesh (Dhaka, Chattogram, Cumilla, Gazipur, Narayanganj) using Random Forest regression ($R^2 = 0.86$) and multi-year macroeconomic inflation compounding.

---

## 🎬 Demo

<p align="center">
  <a href="assets/demo.mp4">
    <img src="assets/demo_preview.gif" alt="Bangladesh House Price Predictor Demo" width="100%" style="max-width: 800px; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15);"/>
  </a>
</p>
<p align="center">
  <sub>▶ <b>Click preview to watch the full 720p HD walkthrough (<a href="assets/demo.mp4">assets/demo.mp4</a>)</b></sub>
</p>

---

## 🌐 Live Web Application

Experience the property valuation predictor directly in your browser:

👉 **[Launch Live Web App on Streamlit Cloud](https://bd-real-estate-price-predictor.streamlit.app/)**

---

## 🛠️ Quickstart & Installation

### ⚡ 1-Click Startup (Recommended)
Clones the repo and automatically configures an isolated environment, installs dependencies, and launches the app.

**Linux & macOS:**
```bash
git clone https://github.com/mdmrsanto/BD-Real-Estate-Price-Predictor.git
cd BD-Real-Estate-Price-Predictor
chmod +x run.sh && ./run.sh
```
*(Optional self-test: `./run.sh --check`)*

**Windows:**
```cmd
git clone https://github.com/mdmrsanto/BD-Real-Estate-Price-Predictor.git
cd BD-Real-Estate-Price-Predictor
run.bat
```
*(Optional self-test: `run.bat --check`)*

---

### 🐳 Docker
```bash
docker build -t bd-house-price-predictor .
docker run -d -p 8501:8501 bd-house-price-predictor
```
Open `http://localhost:8501`.

---

### 🐍 Conda / Miniconda
```bash
conda create -n bd-house python=3.10 -y && conda activate bd-house
pip install -r requirements.txt
streamlit run app.py
```

---

### 🐧 Manual Linux (Debian, Mint, Fedora, Arch)
*Note: Uses `.venv` to comply with PEP 668 on modern distros.*

- **Debian / Ubuntu / Linux Mint**:
  ```bash
  sudo apt install -y python3-venv python3-pip git
  python3 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt && streamlit run app.py
  ```
- **Fedora**:
  ```bash
  sudo dnf install -y python3-pip git
  python3 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt && streamlit run app.py
  ```
- **Arch Linux**:
  ```bash
  sudo pacman -Syu --needed python python-pip git
  python -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt && streamlit run app.py
  ```

---

### 🪟 Manual Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
