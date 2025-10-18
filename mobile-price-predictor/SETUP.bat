@echo off
echo ====================================
echo Mobile Phone Price Predictor
echo Setup for Windows
echo ====================================
echo.

echo Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment!
    echo Make sure Python is installed.
    pause
    exit
)
echo Done!
echo.

echo Activating virtual environment...
call venv\Scripts\activate
echo.

echo Installing packages...
echo This will take a few minutes...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install packages!
    pause
    exit
)
echo.

echo ====================================
echo Setup Complete!
echo ====================================
echo.
echo Next steps:
echo 1. Put your dataset.csv in the data folder
echo 2. Run TRAIN.bat to train the model
echo 3. Run RUN_APP.bat to use the web interface
echo.
pause
