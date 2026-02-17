@echo off
echo Starting Real Estate AI Application...
timeout /t 2 >nul
start http://localhost:8501
python -m streamlit run app.py
pause
