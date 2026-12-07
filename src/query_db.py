#!/usr/bin/env python3
import sqlite3
import sys

DB_PATH = "horses.db"

def query_runner(runner_name):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    print(f"Querying results for runner: {runner_name}")
    cursor.execute("""
        SELECT Runner, Course, Date, Time, Type, Distance, Class, Going, Posn, Odds
        FROM form_data
        WHERE Runner = ?
        ORDER BY Date DESC
        LIMIT 10
    """, (runner_name,))
    
    rows = cursor.fetchall()
    if not rows:
        print("No records found.")
        return
        
    print(f"{'Runner':<18} | {'Course':<12} | {'Date':<10} | {'Time':<8} | {'Type':<4} | {'Dist(f)':<7} | {'Class':<5} | {'Going':<12} | {'Posn':<4} | {'Odds':<5}")
    print("-" * 110)
    for r in rows:
        runner, course, date, time_val, rtype, dist, rclass, going, posn, odds = r
        odds_str = f"{odds:.2f}" if odds is not None else "-"
        dist_str = f"{dist:.2f}" if dist is not None else "-"
        print(f"{runner:<18} | {course:<12} | {date:<10} | {time_val:<8} | {rtype:<4} | {dist_str:<7} | {rclass:<5} | {going:<12} | {posn:<4} | {odds_str:<5}")
        
    conn.close()

if __name__ == "__main__":
    runner = sys.argv[1] if len(sys.argv) > 1 else "Lady Yeats"
    query_runner(runner)
