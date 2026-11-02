import json
import pandas as pd
import joblib
import time  # <--- NEW IMPORT FOR METRICS
from datetime import datetime
from collections import defaultdict, deque
from kafka import KafkaConsumer

# Load the trained model
print("Loading model...")
model = joblib.load('fraud_model.pkl')

# Initialize Kafka Consumer
consumer = KafkaConsumer(
    'transactions',
    bootstrap_servers=['127.0.0.1:9092'],
    auto_offset_reset='latest',
    enable_auto_commit=True,
    group_id='fraud-detection-group',
    value_deserializer=lambda x: json.loads(x.decode('utf-8'))
)

# Dictionary to keep track of user transaction history for rolling features
user_history = defaultdict(lambda: deque(maxlen=50))

print("🕵️‍♂️ Real-Time Fraud Consumer Started. Listening for transactions...")

# --- NEW: INITIALIZE METRICS ---
start_time = time.time()
tx_count = 0

try:
    for message in consumer:
        # --- NEW: START LATENCY TIMER ---
        processing_start = time.time()
        tx_count += 1
        
        tx = message.value
        user_id = tx['user_id']
        amount = tx['amount']
        current_time = datetime.fromisoformat(tx['timestamp'])
        
        # --- REAL-TIME FEATURE ENGINEERING ---
        history = user_history[user_id]
        history.append((current_time, amount))
        
        ten_mins_ago = current_time.timestamp() - 600
        recent_txs = [amt for ts, amt in history if ts.timestamp() > ten_mins_ago]
        tx_count_10m = len(recent_txs)
        
        hour = current_time.hour
        
        # --- PREDICT ---
        features = pd.DataFrame([{'amount': amount, 'hour': hour}])
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1]
        
        # --- NEW: CALCULATE METRICS ---
        latency = (time.time() - processing_start) * 1000 # Convert to milliseconds
        elapsed_time = time.time() - start_time
        throughput = tx_count / elapsed_time if elapsed_time > 0 else 0
        
        # --- OUTPUT WITH METRICS ---
        is_actual_fraud = "🚨 ACTUAL FRAUD" if tx['is_fraud'] == 1 else "Legit"
        
        if prediction == 1:
            print(f"⚠️ FLAGGED | User {user_id} | ${amount} | 10m Tx: {tx_count_10m} | Latency: {latency:.2f}ms | Throughput: {throughput:.2f} tx/s | Truth: {is_actual_fraud}")
        else:
            print(f"✅ Passed  | User {user_id} | ${amount} | 10m Tx: {tx_count_10m} | Latency: {latency:.2f}ms | Throughput: {throughput:.2f} tx/s | Truth: {is_actual_fraud}")

except KeyboardInterrupt:
    print("\n🛑 Stopping Consumer gracefully...")
    consumer.close()