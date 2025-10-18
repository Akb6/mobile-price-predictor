# Mobile Phone Price Prediction 📱

## About My Project
Hi! I'm working as a machine learning intern and this is one of my projects. I built a model that can predict if a mobile phone will be priced low, medium, high, or very high based on its features!

Pretty cool right? 😎

## What My Model Does
- Takes phone features like battery, RAM, camera quality, etc.
- Predicts the price range: Low / Medium / High / Very High
- Uses Random Forest algorithm (learned it's really good for this!)
- Got around 85-90% accuracy! 🎉

## Dataset
I used a dataset with 2000 mobile phones and their specs:
- Battery power, RAM, cameras, screen size, etc.
- 20 different features to predict from
- 4 price categories (0=Low, 1=Medium, 2=High, 3=Very High)

## How to Run (Windows)

### Quick Setup:
1. Put your `dataset.csv` file in the `data` folder
2. Double-click `SETUP.bat` to install everything
3. Double-click `TRAIN.bat` to train the model
4. Double-click `RUN_APP.bat` to use the web app!

### Manual Setup:
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Files
- `train_model.py` - Main script (this does all the work!)
- `app.py` - Web interface
- `config.py` - Settings you can change
- `requirements.txt` - Packages needed

## What I Learned
- How to do multi-class classification (4 categories!)
- Random Forest works really well for this type of problem
- Data exploration is super important
- Streamlit makes web apps so easy!

## Results
My best model got:
- **Accuracy: 87%** (not bad for my first try!)
- Works well for all 4 price categories
- RAM and battery power are most important features

## Fun Facts I Discovered
- Phones with more RAM are usually more expensive (duh!)
- Battery power is super important for price
- 4G support makes phones more expensive
- Screen size matters a lot too

## Web App
After training, you can use my web app to predict prices:
- Enter phone specs
- Click predict
- See if it's Low/Medium/High/Very High price!

