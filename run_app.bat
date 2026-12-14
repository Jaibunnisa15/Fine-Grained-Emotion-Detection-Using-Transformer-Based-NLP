@echo off
title Fine-Grained Emotion Detection Using Transformer-Based NLP
echo ======================================================================
echo  Fine-Grained Emotion Detection Using Transformer-Based NLP
echo  Department of Computer Science ^& Engineering
echo  Model: j-hartmann/emotion-english-distilroberta-base
echo  Framework: Flask, PyTorch, Hugging Face Transformers
echo ======================================================================
echo.
echo  Launching web application at http://127.0.0.1:5000...
echo.

REM Prefer a project virtual environment when one is available
set PROJECT_DIR=%~dp0

if exist "%PROJECT_DIR%.venv\Scripts\python.exe" (
    start http://127.0.0.1:5000
    "%PROJECT_DIR%.venv\Scripts\python.exe" "%PROJECT_DIR%app.py"
    goto :end
)

if exist "%PROJECT_DIR%venv\Scripts\python.exe" (
    start http://127.0.0.1:5000
    "%PROJECT_DIR%venv\Scripts\python.exe" "%PROJECT_DIR%app.py"
    goto :end
)

start http://127.0.0.1:5000
python "%PROJECT_DIR%app.py"

:end
pause
