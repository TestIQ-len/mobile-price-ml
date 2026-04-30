# =========================
# 1. IMPORTS
# =========================
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# =========================
# 2. LOAD DATA
# =========================
df = pd.read_csv("train.csv")

print("Dataset loaded successfully!")
print("Shape:", df.shape)

# =========================
# 3. PREPROCESSING
# =========================

# Drop id column if exists
if 'id' in df.columns:
    df = df.drop(columns=['id'])

# Create target column from RAM
df['price_range'] = pd.qcut(df['ram'], 4, labels=[0,1,2,3])

# Split features and target
X = df.drop(columns=['price_range'])
y = df['price_range']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# =========================
# 4. MODEL TRAINING
# =========================
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("Model training completed!")

# =========================
# 5. SAVE MODEL
# =========================
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Model and scaler saved successfully!")