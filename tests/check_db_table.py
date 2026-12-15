import os
import sqlite3

db_path = "news_aggregator.db"
if not os.path.exists(db_path):
    print(f"Database {db_path} not found.")
    exit(1)

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

try:
    cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='model_predictions';"
    )
    table = cursor.fetchone()
    if table:
        print("Table 'model_predictions' exists.")
    else:
        print("Table 'model_predictions' DOES NOT exist.")
except Exception as e:
    print(f"Error: {e}")
finally:
    conn.close()
