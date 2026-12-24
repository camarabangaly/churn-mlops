"""Envoie des requêtes aléatoires à l'API pour alimenter les dashboards."""
import random
import time
import httpx

URL = "http://localhost:8000/predict"

for i in range(500):
    payload = {
        "age": random.randint(18, 80),
        "gender": random.choice(["M", "F", "Other"]),
        "tenure": random.randint(0, 72),
        "monthly_charges": round(random.uniform(20, 120), 2)
    }

    if i % 25 == 0:
        payload["age"] = 7

    r = httpx.post(URL, json=payload)
    print(i, r.status_code, r.json())
    time.sleep(random.uniform(0.05, 0.3))
