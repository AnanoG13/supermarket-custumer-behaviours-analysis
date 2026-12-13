# Build a 7-sheet Excel file for Power BI from the SQLite database.
# Usage: python powerbi_export.py

import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = Path("outputs/capstone2.db")
EXCEL_PATH = Path("outputs/reports/supermarketanaysis.xlsx")

TABS = {
    "Visits": "SELECT * FROM visits",
    "Interactions": "SELECT * FROM section_interactions",
    "Hesitation": "SELECT * FROM no_pickup_visits",
    "AisleOccupancy": "SELECT * FROM aisle_occupancy",
    "StockAlerts": "SELECT * FROM stock_alerts",
    "Restocks": "SELECT * FROM restock_events",
    "ShelfAudits": "SELECT * FROM shelf_audits",
}


def export_workbook(db_path=DB_PATH, out_path=EXCEL_PATH):
    if not db_path.exists():
        print(f"Database not found at {db_path}. Run the video pipeline first.")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)

    existing = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for sheet_name, query in TABS.items():
            table_name = query.split("FROM ")[1].strip()
            if table_name in existing:
                df = pd.read_sql_query(query, conn)
            else:
                df = pd.DataFrame()
            df.to_excel(writer, sheet_name=sheet_name, index=False)

    conn.close()
    print(f"Exported 7-tab Power BI workbook: {out_path}")


if __name__ == "__main__":
    export_workbook()
