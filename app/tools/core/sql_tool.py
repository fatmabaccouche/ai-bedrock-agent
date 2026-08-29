import sqlite3
from pydantic import BaseModel, Field
from langchain_core.tools import tool


class SQLQueryInput(BaseModel):
    query: str = Field(
        description="Requête SQL SELECT uniquement. Ne jamais utiliser INSERT, UPDATE, DELETE ou DROP."
    )


@tool(args_schema=SQLQueryInput)
def run_sql_query(query: str) -> str:
    """Exécute uniquement des requêtes SQL SELECT."""

    if not query.strip().lower().startswith("select"):
        return (
            "ERREUR : seules les requêtes commençant par SELECT sont autorisées. "
            "Reformule ta requête en SELECT uniquement."
        )

    try:
        conn = sqlite3.connect("database/company.db")
        cur = conn.cursor()
        cur.execute(query)
        rows = cur.fetchall()
        conn.close()

        if not rows:
            return "Aucun résultat trouvé pour cette requête."

        return str(rows)

    except Exception as e:
        return (
            f"ERREUR SQL : {e}. "
            "Vérifie le nom des tables/colonnes et corrige la syntaxe avant de réessayer."
        )