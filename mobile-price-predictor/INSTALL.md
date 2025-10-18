# Installation Guide (Windows)

## Quick Setup
1. Extract the project folder
2. Double-click `SETUP.bat`
3. Put your `dataset.csv` in the `data` folder
4. Double-click `TRAIN.bat` 
5. Double-click `RUN_APP.bat`

Done! 🎉

## Manual Setup
If the batch files don't work:

### Step 1: Create virtual environment
```
python -m venv venv
venv\Scripts\activate
```

### Step 2: Install packages
```
pip install -r requirements.txt
```

### Step 3: Prepare data
Put your CSV file as `data/dataset.csv`

### Step 4: Train model
```
python train_model.py
```

### Step 5: Run web app
```
streamlit run app.py
```

## Troubleshooting

**Python not found:**
- Install Python 3.8+ from python.org

**Dataset not found:**
- Make sure your CSV is named `dataset.csv`
- Place it in the `data` folder

**Packages fail to install:**
- Check internet connection
- Try: `python -m pip install --upgrade pip`

**Model training fails:**
- Check your CSV has all required columns
- Make sure no spaces in file path

## CSV Format Required
Your dataset.csv should have these columns:
```
battery_power,blue,clock_speed,dual_sim,fc,four_g,int_memory,
m_dep,mobile_wt,n_cores,pc,px_height,px_width,ram,sc_h,sc_w,
talk_time,three_g,touch_screen,wifi,price_range
```

The last column (price_range) should have values: 0, 1, 2, 3
- 0 = Low Cost
- 1 = Medium Cost  
- 2 = High Cost
- 3 = Very High Cost

Good luck! 🚀
