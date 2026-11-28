@echo off
REM İSPARK Plaka Tanıma - Windows hızlı başlatma
cd /d %~dp0
if not exist .venv (
    python -m venv .venv
    call .venv\Scripts\activate
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate
)
if not exist data\synthetic\labels.csv python -m plaka.synth --n 1000
streamlit run app.py
