#!/usr/bin/env python3
import os
import sys
import csv
import sqlite3
import time

CSV_PATH = "resources/form_data_v2.2.csv"
DB_PATH = "horses.db"
TABLE_NAME = "form_data"

def main():
    if not os.path.exists(CSV_PATH):
        print(f"Error: CSV file not found at {CSV_PATH}")
        sys.exit(1)
        
    print(f"Connecting to SQLite database: {DB_PATH}...")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Drop table if it exists and create new one
    print(f"Creating table '{TABLE_NAME}'...")
    cursor.execute(f"DROP TABLE IF EXISTS {TABLE_NAME}")
    cursor.execute(f"""
        CREATE TABLE {TABLE_NAME} (
            Runner TEXT,
            Course TEXT,
            Date TEXT,
            Time TEXT,
            Type TEXT,
            Distance REAL,
            Class TEXT,
            Going TEXT,
            Posn TEXT,
            Odds REAL,
            RT TEXT
        )
    """)
    conn.commit()
    
    print("Reading CSV and inserting data...")
    start_time = time.time()
    
    # Batch insertion setup
    batch_size = 50000
    batch = []
    total_inserted = 0
    
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Map columns:
            # Runner (HorseName), Course (CourseName), Date (RaceDate), Time (RaceTime), Type, Distance, Class, Going (Going1), Posn, Odds (Sp), RT
            try:
                runner = row["HorseName"]
                course = row["CourseName"]
                date = row["RaceDate"]
                time_val = row["RaceTime"]
                rtype = row["Type"]
                # Convert distance from yards to furlongs (1 furlong = 220 yards)
                try:
                    distance = float(row["Distance"]) / 220.0 if row["Distance"] else None
                except ValueError:
                    distance = None
                rclass = row["Class"]
                going = row["Going1"]
                posn = row["Posn"]
                # Convert odds to float if possible
                try:
                    odds = float(row["Sp"]) if row["Sp"] else None
                except ValueError:
                    odds = None
                rt = row["RT"]
                
                batch.append((runner, course, date, time_val, rtype, distance, rclass, going, posn, odds, rt))
                
                if len(batch) >= batch_size:
                    cursor.executemany(f"""
                        INSERT INTO {TABLE_NAME} (Runner, Course, Date, Time, Type, Distance, Class, Going, Posn, Odds, RT)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, batch)
                    conn.commit()
                    total_inserted += len(batch)
                    print(f"Inserted {total_inserted} rows...")
                    batch = []
            except KeyError as e:
                print(f"Error parsing row, missing key: {e}")
                sys.exit(1)
                
        # Insert remaining rows
        if batch:
            cursor.executemany(f"""
                INSERT INTO {TABLE_NAME} (Runner, Course, Date, Time, Type, Distance, Class, Going, Posn, Odds, RT)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, batch)
            conn.commit()
            total_inserted += len(batch)
            
    # Create indexes to speed up future queries
    print("Creating indexes...")
    cursor.execute(f"CREATE INDEX IF NOT EXISTS idx_runner ON {TABLE_NAME} (Runner)")
    cursor.execute(f"CREATE INDEX IF NOT EXISTS idx_course ON {TABLE_NAME} (Course)")
    cursor.execute(f"CREATE INDEX IF NOT EXISTS idx_date ON {TABLE_NAME} (Date)")
    conn.commit()
    
    end_time = time.time()
    print(f"Database creation completed successfully!")
    print(f"Total rows inserted: {total_inserted}")
    print(f"Time taken: {end_time - start_time:.2f} seconds")
    conn.close()

if __name__ == "__main__":
    main()
