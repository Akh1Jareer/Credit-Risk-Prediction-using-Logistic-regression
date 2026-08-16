@echo off
echo Installing required packages...
python -m pip install -r requirements.txt
echo.
echo Starting Credit Risk Predictor...
echo Open http://127.0.0.1:5000 in your browser.
echo.
python app.py
pause
