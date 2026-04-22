import requests
import time

# 1. We define the URL of our ML Microservice
API_URL = "http://127.0.0.1:8000/predict"

# 2. We construct a fake JSON payload. 
# Let's make this guy look like a massive VIP. High spend, low cart abandonment.
fake_customer_data = {
    "avg_spend_7d": 1500.00,
    "avg_spend_30d": 6000.00,
    "orders_7d": 4,
    "orders_30d": 12,
    "avg_order_value_30d": 500.00,
    "days_since_last_order": 1,
    "spend_trend_30d_vs_prev30d": 0.5,
    "cart_abandonment_rate_7d": 0.05,
    "cart_abandonment_rate_30d": 0.05,
    "app_opens_7d": 25,
    "app_opens_30d": 90,
    "avg_pages_per_session_7d": 10.0,
    "return_rate_30d": 0.02,
    "discount_usage_rate": 0.05,
    "avg_discount_depth": 0.02,
    "customer_age_days": 600,
    "total_lifetime_spend": 50000.00,
    "total_lifetime_orders": 100,
    "days_since_first_order": 610,
    "wishlist_items_count": 2,
    "search_to_purchase_rate": 0.85,
    "push_open_rate_30d": 0.70,
    "email_click_rate_30d": 0.60,
    "is_festival_period": 0,
    "is_sale_event_active": 0,
    "days_to_next_payday": 15
}

# The payload structure must match our FastAPI BaseModel
payload = {"features": fake_customer_data}

print("🚀 Firing JSON payload to the ML Server...")

# 3. Time the network request
start_time = time.time()

# Send the POST request
response = requests.post(API_URL, json=payload)

end_time = time.time()

# 4. Print the results
if response.status_code == 200:
    data = response.json()
    print("-" * 40)
    print(f"✅ Server Status: {data['status']}")
    print(f"🎯 AI Prediction: {data['segment']}")
    print(f"⏱️ Network Round-Trip Latency: {(end_time - start_time) * 1000:.2f} ms")
    print("-" * 40)
else:
    print(f"🚨 Error: {response.status_code}")
    print(response.text)