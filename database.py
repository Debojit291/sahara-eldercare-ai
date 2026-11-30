import sqlite3
from pathlib import Path

DB_PATH = str(Path(__file__).with_name("eldercare.db"))


def create_tables():
    with connect_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS emergency_contacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                phone TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS medicines (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                dosage TEXT,
                status TEXT DEFAULT 'Pending',
                schedule TEXT,
                stock INTEGER DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS appointments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                date TEXT,
                time TEXT,
                clinic TEXT,
                notes TEXT
            )
        """)

        # Add newer columns to databases created by an earlier version.
        appointment_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(appointments)")
        }
        for column in ("clinic", "notes"):
            if column not in appointment_cols:
                conn.execute(f"ALTER TABLE appointments ADD COLUMN {column} TEXT")

        # Import older contacts table if it exists; leave it untouched.
        tables = {row["name"] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        if "contacts" in tables:
            old_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(contacts)")
            }
            if {"name", "phone"}.issubset(old_cols):
                conn.execute("""
                    INSERT INTO emergency_contacts (name, phone)
                    SELECT c.name, c.phone FROM contacts c
                    WHERE NOT EXISTS (
                        SELECT 1 FROM emergency_contacts e
                        WHERE e.name = c.name AND e.phone = c.phone
                    )
                """)

def connect_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def add_contact(name, phone):
    name, phone = str(name).strip(), str(phone).strip()
    if not name or not phone:
        raise ValueError("Both contact name and phone number are required.")
    with connect_db() as conn:
        cur = conn.execute(
            "INSERT INTO emergency_contacts (name, phone) VALUES (?, ?)",
            (name, phone),
        )
        return cur.lastrowid


def get_contacts():
    with connect_db() as conn:
        return [tuple(row) for row in conn.execute(
            "SELECT id, name, phone FROM emergency_contacts ORDER BY id"
        ).fetchall()]


def delete_contact(contact_id):
    with connect_db() as conn:
        cur = conn.execute(
            "DELETE FROM emergency_contacts WHERE id = ?", (int(contact_id),)
        )
        return cur.rowcount


def add_medicine(name, dosage="", schedule="", stock=0):
    name = str(name).strip()
    if not name:
        raise ValueError("Medicine name is required.")
    with connect_db() as conn:
        cur = conn.execute("""
            INSERT INTO medicines (name, dosage, status, schedule, stock)
            VALUES (?, ?, 'Pending', ?, ?)
        """, (name, str(dosage).strip(), str(schedule).strip(), max(0, int(stock))))
        return cur.lastrowid


def get_medicines():
    with connect_db() as conn:
        rows = conn.execute("""
            SELECT id, name, dosage, status, schedule, stock
            FROM medicines ORDER BY id
        """).fetchall()
        return [tuple(row) for row in rows]


def update_medicine_status(medicine_id, status):
    if status not in ("Pending", "Taken", "Missed"):
        raise ValueError("Invalid medicine status.")
    with connect_db() as conn:
        conn.execute(
            "UPDATE medicines SET status = ? WHERE id = ?",
            (status, int(medicine_id)),
        )


def delete_medicine(medicine_id):
    with connect_db() as conn:
        cur = conn.execute("DELETE FROM medicines WHERE id = ?", (int(medicine_id),))
        return cur.rowcount


def add_appointment(title, date="", time="", clinic="", notes=""):
    title = str(title).strip()
    if not title:
        raise ValueError("Doctor or appointment title is required.")
    with connect_db() as conn:
        cur = conn.execute("""
            INSERT INTO appointments (title, date, time, clinic, notes)
            VALUES (?, ?, ?, ?, ?)
        """, (title, str(date), str(time), str(clinic).strip(), str(notes).strip()))
        return cur.lastrowid


def get_appointments():
    with connect_db() as conn:
        rows = conn.execute("""
            SELECT id, title, date, time, clinic, notes
            FROM appointments ORDER BY date, time, id
        """).fetchall()
        return [tuple(row) for row in rows]


def delete_appointment(appointment_id):
    with connect_db() as conn:
        cur = conn.execute(
            "DELETE FROM appointments WHERE id = ?", (int(appointment_id),)
        )
        return cur.rowcount


# Initialize safely on import.
create_tables()
