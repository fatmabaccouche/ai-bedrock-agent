import sqlite3
import random

connection = sqlite3.connect("database/company.db")
cursor = connection.cursor()

cursor.execute("DROP TABLE IF EXISTS employees")

cursor.execute("""
CREATE TABLE employees (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    department TEXT,
    role TEXT,
    salary INTEGER
)
""")

departments = ["IT", "HR", "Data", "AI", "Finance", "Marketing", "Sales", "DevOps"]
roles = ["Developer", "Recruiter", "Data Engineer", "AI Engineer", "Analyst", "Manager", "Consultant", "DevOps Engineer"]
names = ["Ahmed", "Sarra", "Mohamed", "Fatma", "Youssef", "Amine", "Nour", "Omar", "Meriem", "Khaled"]

employees = []

for i in range(1500):
    name = f"{random.choice(names)}_{i+1}"
    department = random.choice(departments)
    role = random.choice(roles)
    salary = random.randint(1800, 6000)

    employees.append((name, department, role, salary))

# Ajouter Fatma avec salaire fixe pour garder ton test
employees.append(("Fatma", "AI", "AI Engineer", 3500))

cursor.executemany("""
INSERT INTO employees (name, department, role, salary)
VALUES (?, ?, ?, ?)
""", employees)

connection.commit()
connection.close()

print("Base SQLite company.db créée avec 1501 employés.")