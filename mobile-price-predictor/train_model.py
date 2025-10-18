# train_model.py
# Mobile Phone Price Prediction Model
# Author: ML Intern
# Date: October 2025

# This is my mobile phone price prediction project!
# I'm learning so much about machine learning 🚀

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import config

print("📱" + "="*50)
print("MOBILE PHONE PRICE PREDICTION")
print("="*52)
print("Learning machine learning one project at a time! 😊")
print()

# Step 1: Load the data
print("📂 Loading mobile phone data...")
try:
    df = pd.read_csv(config.DATA_FILE)
    print(f"✓ Success! Loaded {len(df)} phone records")
    print(f"✓ Dataset has {len(df.columns)} features")
except FileNotFoundError:
    print("❌ ERROR: Could not find dataset.csv in data folder!")
    print("Make sure your CSV file is named 'dataset.csv' and in the data folder.")
    input("Press Enter to exit...")
    exit()

# Step 2: Quick data exploration (this is important!)
print("\n🔍 Let's explore the data...")
print("Dataset shape:", df.shape)
print("\nTarget classes (what we're predicting):")
price_counts = df[config.TARGET].value_counts().sort_index()
for i, count in enumerate(price_counts):
    print(f"  {config.CLASS_NAMES[i]}: {count} phones")

print("\nClass balance:", df[config.TARGET].value_counts(normalize=True).sort_index().round(3).tolist())

# Check for missing values (hopefully none!)
missing = df.isnull().sum().sum()
print(f"\nMissing values: {missing}")
if missing == 0:
    print("✓ Great! No missing values to handle")
else:
    print("⚠️ Found some missing values, will need to handle them")

# Step 3: Basic statistics
print("\n📊 Feature statistics:")
print("Battery power range:", df['battery_power'].min(), "to", df['battery_power'].max(), "mAh")
print("RAM range:", df['ram'].min(), "to", df['ram'].max(), "MB")
print("Front camera range:", df['fc'].min(), "to", df['fc'].max(), "MP")

# Step 4: Prepare features and target
print("\n⚙️ Preparing data for training...")
X = df[config.FEATURES]  # All the phone features
y = df[config.TARGET]    # Price range we want to predict

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Step 5: Split into training and testing sets
print("\n✂️ Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=config.TEST_SIZE,
    random_state=config.RANDOM_STATE,
    stratify=y  # Keep the same proportion of each class
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Check split balance
print("\nTraining set class distribution:")
train_counts = pd.Series(y_train).value_counts().sort_index()
for i, count in enumerate(train_counts):
    print(f"  {config.CLASS_NAMES[i]}: {count} phones")

# Step 6: Train the Random Forest model
print("\n🌳 Training Random Forest model...")
print(f"Using {config.N_TREES} trees with max depth {config.MAX_DEPTH}")
print("This might take a minute... ⏳")

# Create the model
model = RandomForestClassifier(
    n_estimators=config.N_TREES,
    max_depth=config.MAX_DEPTH,
    min_samples_split=config.MIN_SAMPLES,
    random_state=config.RANDOM_STATE,
    n_jobs=-1  # Use all CPU cores
)

# Train it!
model.fit(X_train, y_train)
print("✓ Model training completed!")

# Step 7: Make predictions on test set
print("\n🔮 Testing the model...")
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

if accuracy > 0.85:
    print("🎉 Excellent! That's a really good score!")
elif accuracy > 0.75:
    print("👍 Good job! That's a solid model!")
else:
    print("🤔 Could be better, but it's a good start!")

# Step 8: Detailed evaluation
print("\n📈 Detailed Results:")
print("\nClassification Report:")
report = classification_report(y_test, y_pred, target_names=config.CLASS_NAMES)
print(report)

# Step 9: Feature importance (what matters most?)
print("\n🎯 Most Important Features:")
feature_importance = pd.DataFrame({
    'feature': config.FEATURES,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("Top 10 features that matter most for price:")
for i, row in feature_importance.head(10).iterrows():
    print(f"  {row['feature']}: {row['importance']:.3f}")

# Step 10: Create output folders
print("\n💾 Saving results...")
os.makedirs(config.RESULTS_FOLDER, exist_ok=True)
os.makedirs(config.MODEL_FOLDER, exist_ok=True)

# Save the trained model
model_path = os.path.join(config.MODEL_FOLDER, 'phone_price_model.pkl')
joblib.dump(model, model_path)
print(f"✓ Model saved: {model_path}")

# Save feature importance
importance_path = os.path.join(config.RESULTS_FOLDER, 'feature_importance.csv')
feature_importance.to_csv(importance_path, index=False)
print(f"✓ Feature importance saved: {importance_path}")

# Step 11: Create and save confusion matrix
print("\n📊 Creating confusion matrix...")
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=config.CLASS_NAMES,
            yticklabels=config.CLASS_NAMES)
plt.title('Phone Price Prediction - Confusion Matrix')
plt.ylabel('Actual Price Range')
plt.xlabel('Predicted Price Range')
plt.tight_layout()

cm_path = os.path.join(config.RESULTS_FOLDER, 'confusion_matrix.png')
plt.savefig(cm_path, dpi=150, bbox_inches='tight')
print(f"✓ Confusion matrix saved: {cm_path}")

if config.SHOW_PLOTS:
    plt.show()
plt.close()

# Step 12: Save results summary
results_path = os.path.join(config.RESULTS_FOLDER, 'model_results.txt')
with open(results_path, 'w') as f:
    f.write("MOBILE PHONE PRICE PREDICTION - RESULTS\n")
    f.write("="*50 + "\n\n")
    f.write(f"Training Date: October 2025\n")
    f.write(f"Dataset Size: {len(df)} phones\n")
    f.write(f"Training Samples: {len(X_train)}\n")
    f.write(f"Testing Samples: {len(X_test)}\n\n")
    f.write(f"Model: Random Forest\n")
    f.write(f"Number of Trees: {config.N_TREES}\n")
    f.write(f"Max Depth: {config.MAX_DEPTH}\n\n")
    f.write(f"PERFORMANCE:\n")
    f.write(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n\n")
    f.write("Classification Report:\n")
    f.write(report)
    f.write("\n\nTop 5 Most Important Features:\n")
    for i, row in feature_importance.head(5).iterrows():
        f.write(f"  {row['feature']}: {row['importance']:.3f}\n")

print(f"✓ Results summary saved: {results_path}")

# Step 13: Fun insights!
print("\n🎉 Fun Facts I Discovered:")
top_feature = feature_importance.iloc[0]['feature']
print(f"📱 Most important feature: {top_feature}")

if 'ram' in feature_importance.head(3)['feature'].values:
    print("🧠 RAM is super important for phone pricing!")
if 'battery_power' in feature_importance.head(3)['feature'].values:
    print("🔋 Battery power really matters for price!")
if 'px_height' in feature_importance.head(3)['feature'].values or 'px_width' in feature_importance.head(3)['feature'].values:
    print("📸 Screen resolution affects pricing a lot!")

# Final summary
print("\n" + "="*52)
print("🎊 TRAINING COMPLETED SUCCESSFULLY!")
print("="*52)
print(f"\nYour model achieved {accuracy*100:.1f}% accuracy!")
print(f"\nCheck the '{config.RESULTS_FOLDER}' folder for:")
print("  📊 Confusion matrix visualization")
print("  📈 Feature importance rankings") 
print("  📄 Detailed results summary")
print(f"\nModel saved in '{config.MODEL_FOLDER}' folder")
print("\nNext step: Run 'streamlit run app.py' for the web interface!")
print("\nGreat job learning machine learning! 🚀")
print("\n(Press Enter to close)")
input()
