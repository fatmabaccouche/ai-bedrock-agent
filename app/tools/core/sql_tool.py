import re
import sqlite3
from pydantic import BaseModel, Field
from langchain_core.tools import tool

# Liste blanche des tables accessibles -- le vrai risque n'est pas
# l'injection classique (aucune valeur utilisateur n'est substituee dans un
# template, la requete entiere vient du LLM), mais le LLM pourrait ecrire
# une requete qui lit une table hors perimetre (ex: sqlite_master pour
# enumerer le schema, ou pragma_table_info() pour inspecter une table non
# prevue). Seule "employees" existe et est prevue pour cet outil.
ALLOWED_TABLES = {"employees"}

# Extrait les noms de table apres FROM/JOIN (y compris dans des
# sous-requetes imbriquees, puisque le pattern scanne tout le texte de la
# requete sans se limiter au niveau superieur) -- un regex simple suffit
# ici, pas besoin d'un vrai parseur SQL pour une seule table autorisee.
_TABLE_NAME_RE = re.compile(r'\b(?:from|join)\s+["\'`\[]?([a-zA-Z_][a-zA-Z0-9_]*)', re.IGNORECASE)


def _extract_table_names(query: str) -> list:
    return _TABLE_NAME_RE.findall(query)


class SQLQueryInput(BaseModel):
    query: str = Field(
        description="Requête SQL SELECT uniquement, portant uniquement sur la table 'employees'. "
        "Ne jamais utiliser INSERT, UPDATE, DELETE ou DROP."
    )


@tool(args_schema=SQLQueryInput)
def run_sql_query(query: str) -> str:
    """Exécute uniquement des requêtes SQL SELECT sur la table 'employees' (seule table autorisée)."""

    if not query.strip().lower().startswith("select"):
        return (
            "ERREUR : seules les requêtes commençant par SELECT sont autorisées. "
            "Reformule ta requête en SELECT uniquement."
        )

    disallowed = sorted({
        t for t in _extract_table_names(query) if t.lower() not in ALLOWED_TABLES
    })
    if disallowed:
        return (
            f"ERREUR : accès refusé à la ou les table(s) {', '.join(disallowed)}. "
            f"Seule la table 'employees' est autorisée pour cet outil."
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