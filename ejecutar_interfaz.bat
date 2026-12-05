@echo off
rem Abre la interfaz del proyecto IA10 en el navegador (http://localhost:8501)
cd /d "%~dp0"
if not exist ".venv\Scripts\streamlit.exe" (
  echo Primero ejecute instalar.bat
  pause
  exit /b 1
)
".venv\Scripts\streamlit.exe" run app\app.py
