import json
import time
import random
from datetime import datetime
from kafka import KafkaProducer

# Connect to Kafka (running in Docker)
producer = KafkaProducer(
    bootstrap_servers=['127.0.0.1:9092'],
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

TOPIC_NAME = 'transactions'

def generate_transaction():
    user_id = random.randint(1, 500)
    amount = round(random.uniform(5.00, 2000.00), 2)
    is_fraud = 1 if random.random() < 0.02 else 0
    
    if is_fraud:
        amount = round(random.uniform(1500.00, 5000.00), 2)

    return {
        "transaction_id": random.randint(100000, 999999),
        "user_id": user_id,
        "amount": amount,
        "timestamp": datetime.now().isoformat(),
        "location": random.choice(["New York", "London", "Tokyo", "Mumbai", "Paris"]),
        "is_fraud": is_fraud
    }

print("🚀 Starting Transaction Producer...")
print(f"Sending data to Kafka topic: '{TOPIC_NAME}'")

try:
    while True:
        tx = generate_transaction()
        producer.send(TOPIC_NAME, tx)
        producer.flush()
        
        fraud_status = "🚨 FRAUD" if tx['is_fraud'] else "✅ LEGIT"
        print(f"[{tx['timestamp']}] User {tx['user_id']} | ${tx['amount']} | {tx['location']} | {fraud_status}")
        
        time.sleep(0.5)
        
except KeyboardInterrupt:
    print("\n🛑 Stopping Producer...")
    producer.close()