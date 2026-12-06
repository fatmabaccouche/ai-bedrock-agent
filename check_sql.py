import sqlite3
conn = sqlite3.connect('database/company.db')
result = conn.execute("SELECT COUNT(*), AVG(salary) FROM employees WHERE department='Sales'").fetchone()
print(result)
