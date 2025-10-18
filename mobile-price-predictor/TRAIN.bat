@echo off
echo ====================================
echo Mobile Phone Price Predictor
echo Training the Model
echo ====================================
echo.

if not exist "venv" (
    echo Virtual environment not found!
    echo Please run SETUP.bat first.
    pause
    exit
)

if not exist "data\dataset.csv" (
    echo Dataset not found!
    echo Please put your dataset.csv file in the data folder.
    pause
    exit
)

call venv\Scripts\activate

echo Starting model training...
echo This will take 2-5 minutes...
echo.

python train_model.py

echo.
echo Training complete! Check the results folder.
echo.
echo To use the web app, run RUN_APP.bat
pause
