# Configuration for Mobile Phone Price Prediction
# Feel free to change these settings!

# Data settings
DATA_FILE = 'data/dataset.csv'  # Your CSV file goes here
TRAIN_SIZE = 0.8  # 80% for training
TEST_SIZE = 0.2   # 20% for testing

# Model settings (Random Forest)
N_TREES = 100     # More trees = better but slower
MAX_DEPTH = 15    # How deep each tree goes
MIN_SAMPLES = 5   # Minimum samples per leaf
RANDOM_STATE = 42 # For reproducible results (don't change!)

# Features to use (all of them!)
FEATURES = [
    'battery_power', 'blue', 'clock_speed', 'dual_sim', 'fc', 
    'four_g', 'int_memory', 'm_dep', 'mobile_wt', 'n_cores',
    'pc', 'px_height', 'px_width', 'ram', 'sc_h', 'sc_w',
    'talk_time', 'three_g', 'touch_screen', 'wifi'
]

TARGET = 'price_range'  # What we're predicting

# Class names for display
CLASS_NAMES = ['Low Cost', 'Medium Cost', 'High Cost', 'Very High Cost']

# Output folders
RESULTS_FOLDER = 'results'
MODEL_FOLDER = 'models'

# Display settings
SHOW_PLOTS = True    # Show charts while training
VERBOSE = True       # Print lots of info
