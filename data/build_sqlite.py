import sqlite3
from config import SQLITE_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY,
    name TEXT,
    region TEXT,
    signup_date TEXT
);

CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    product TEXT,
    amount REAL,
    order_date TEXT,
    status TEXT,
    FOREIGN KEY(customer_id) REFERENCES customers(id)
);
"""

CUSTOMERS = [
    (1, "Amara Chen", "APAC", "2023-01-15"),
    (2, "Diego Ruiz", "LATAM", "2023-03-02"),
    (3, "Fatima Noor", "EMEA", "2022-11-20"),
    (4, "Liam O'Brien", "NA", "2023-06-11"),
    (5, "Priya Sharma", "APAC", "2022-08-04"),
]

ORDERS = [
    (1, 1, "Widget Pro", 129.99, "2024-01-10", "delivered"),
    (2, 1, "Widget Lite", 49.99, "2024-02-14", "delivered"),
    (3, 2, "Widget Pro", 129.99, "2024-01-22", "refunded"),
    (4, 3, "Widget Max", 249.99, "2024-03-01", "shipped"),
    (5, 4, "Widget Lite", 49.99, "2024-02-28", "delivered"),
    (6, 5, "Widget Max", 249.99, "2024-03-15", "pending"),
    (7, 2, "Widget Lite", 49.99, "2024-03-20", "delivered"),
    (8, 3, "Widget Pro", 129.99, "2024-04-02", "delivered"),
]

def build():
    conn = sqlite3.connect(SQLITE_PATH)
    cur = conn.cursor()
    cur.executescript(SCHEMA)
    cur.executemany("INSERT OR REPLACE INTO customers VALUES (?,?,?,?)", CUSTOMERS)
    cur.executemany("INSERT OR REPLACE INTO orders VALUES (?,?,?,?,?,?)", ORDERS)
    conn.commit()
    conn.close()
    print(f"Built SQLite DB at {SQLITE_PATH}")

if __name__ == "__main__":
    build()