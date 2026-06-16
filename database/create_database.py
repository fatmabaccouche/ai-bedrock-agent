import sqlite3

connection = sqlite3.connect("company.db")
cursor = connection.cursor()

cursor.execute("""
DROP TABLE IF EXISTS employees
""")

cursor.execute("""
CREATE TABLE employees (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    department TEXT,
    role TEXT,
    salary INTEGER
)
""")

employees = [
    ("Ahmed", "IT", "Developer", 2500),
    ("Sarra", "HR", "Recruiter", 2200),
    ("Mohamed", "Data", "Data Engineer", 3000),
    ("Fatma", "AI", "AI Engineer", 3500),
    ("Youssef", "IT", "DevOps Engineer", 3200)
]

cursor.executemany("""
INSERT INTO employees (name, department, role, salary)
VALUES (?, ?, ?, ?)
""", employees)

connection.commit()
connection.close()

print("Base SQLite company.db créée avec succès.")