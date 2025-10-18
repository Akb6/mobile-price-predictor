@echo off
echo ====================================
echo Mobile Phone Price Predictor
echo Web Application
echo ====================================
echo.

if not exist "models\phone_price_model.pkl" (
    echo Model not found!
    echo Please run TRAIN.bat first.
    pause
    exit
)

call venv\Scripts\activate

echo Starting web application...
echo.
echo The app will open in your browser at:
echo http://localhost:8501
echo.
echo Press Ctrl+C to stop the app.
echo.

streamlit run app.py

pause
