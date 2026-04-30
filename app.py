# =========================
# IMPORTS
# =========================
import pandas as pd
import gradio as gr
import pickle

# =========================
# LOAD MODEL & SCALER
# =========================
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# =========================
# LOAD DATA (for column names)
# =========================
df = pd.read_csv("train.csv")

if 'id' in df.columns:
    df = df.drop(columns=['id'])

# recreate target (same as training)
df['price_range'] = pd.qcut(df['ram'], 4, labels=[0,1,2,3])
X = df.drop(columns=['price_range'])

# =========================
# PREDICTION FUNCTION
# =========================
def predict(*inputs):
    input_df = pd.DataFrame([inputs], columns=X.columns)
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)
    return int(prediction[0])

# =========================
# GRADIO UI
# =========================
interface = gr.Interface(
    fn=predict,
    inputs=[gr.Number(label=col) for col in X.columns],
    outputs="text",
    title="Mobile Price Prediction",
    description="Enter mobile specs to predict price range"
)

# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    interface.launch()