"""Tiny SQLite storage for patients + predictions."""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "patients.db"


def _conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def init():
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            name TEXT,
            age REAL, sex TEXT, complaint TEXT,
            inputs TEXT NOT NULL,
            label TEXT NOT NULL,
            critical_prob REAL NOT NULL,
            probs TEXT NOT NULL,
            is_critical INTEGER NOT NULL,
            handled INTEGER NOT NULL DEFAULT 0)""")


def add_patient(name, inputs: dict, result: dict) -> int:
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO patients (created_at,name,age,sex,complaint,inputs,label,critical_prob,probs,is_critical) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), name or "Unnamed", inputs.get("age"), inputs.get("sex"),
             inputs.get("chief_complaint_text") or "", json.dumps(inputs), result["label"],
             result["critical_probability"], json.dumps(result["probabilities"]), int(result["is_critical_alert"])),
        )
        return cur.lastrowid


def list_patients(only_critical=False, include_handled=True, limit=500):
    q = "SELECT * FROM patients WHERE 1=1"
    if only_critical:
        q += " AND is_critical=1"
    if not include_handled:
        q += " AND handled=0"
    q += " ORDER BY created_at DESC, id DESC LIMIT ?"
    with _conn() as c:
        return [dict(r) for r in c.execute(q, (limit,))]


def set_handled(pid: int, handled: bool):
    with _conn() as c:
        c.execute("UPDATE patients SET handled=? WHERE id=?", (int(handled), pid))


def delete_patient(pid: int):
    with _conn() as c:
        c.execute("DELETE FROM patients WHERE id=?", (pid,))
