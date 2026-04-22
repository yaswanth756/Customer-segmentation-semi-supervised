
# ml_server.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import uvicorn

app = FastAPI(title="Zephyr ML Engine")

# 1. Load the models into memory ONCE when the server boots
print("Loading Models into RAM...")
xgb_model = joblib.load('models/xgboost_engine.pkl')
scaler = joblib.load('models/data_scaler.pkl')
print("✅ Models Active. Waiting for requests...")

# 2. Define the JSON structure we expect to receive (The Contract)
# We accept a dictionary of all 27 features.
class CustomerData(BaseModel):
    features: dict

label_mapping = {
    0: 'Window Shopper',
    1: 'VIP',
    2: 'Deal Hunter',
    3: 'Churn Risk'
}

# 3. The API Endpoint
@app.post("/predict")
async def predict_segment(data: CustomerData):
    try:
        # 1. Convert incoming JSON to a DataFrame
        df = pd.DataFrame([data.features])
        
        # 2. Apply the exact same Log1p transform to skewed columns
        skewed_cols = [
            'avg_spend_7d', 'avg_spend_30d', 'avg_order_value_30d', 
            'total_lifetime_spend', 'orders_7d', 'orders_30d', 
            'total_lifetime_orders', 'app_opens_7d', 'app_opens_30d',
            'days_since_last_order', 'days_since_first_order', 'wishlist_items_count'
        ]
        for col in skewed_cols:
            if col in df.columns:
                df[col] = np.log1p(df[col])
                
        # 3. Scale the data
        X_scaled = scaler.transform(df)
        
        # 4. Predict
        prediction = xgb_model.predict(X_scaled)[0]
        segment = label_mapping[int(prediction)]
        
        return {
            "status": 200,
            "segment": segment,
            "message": "Inference successful"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    # Runs the server on localhost port 8000
    uvicorn.run(app, host="127.0.0.1", port=8000)