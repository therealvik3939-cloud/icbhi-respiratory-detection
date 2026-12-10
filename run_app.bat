@echo off
cd /d "%~dp0"
if exist "experiments\cnn_2d\.venv\Scripts\streamlit.exe" (
    "experiments\cnn_2d\.venv\Scripts\streamlit.exe" run app.py
) else (
    streamlit run app.py
)
