
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "tataplay.db"
SQL_PATH = BASE_DIR / "sql" / "queries.sql"

with sqlite3.connect(DB_PATH) as connection:
    sql_text = SQL_PATH.read_text(encoding="utf-8")

    queries = [
        query.strip()
        for query in sql_text.split(";")
        if query.strip()
    ]

    for number, query in enumerate(queries, start=1):
        print(f"\n========== QUERY {number} RESULTS ==========")

        cursor = connection.execute(query)
        rows = cursor.fetchall()

        if cursor.description:
            columns = [column[0] for column in cursor.description]
            print(" | ".join(columns))

            for row in rows[:15]:
                print(" | ".join(str(value) for value in row))

            print("Rows returned:", len(rows))
