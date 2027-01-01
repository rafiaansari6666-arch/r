@echo off
cd /d "%~dp0"
echo Starting Rainfall Intelligence - Lahore...
echo Keep this window open while using http://localhost:8501
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
pause
