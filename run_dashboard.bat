@echo off
title GPU-Accelerated Forecasting Engine Dashboard
echo Launching Streamlit dashboard...
"%~dp0.venv\Scripts\streamlit.exe" run "%~dp0app.py"
pause
