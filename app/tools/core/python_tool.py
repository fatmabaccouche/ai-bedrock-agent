import ast
import io
import contextlib
import base64
import numpy as np
import scipy.signal as signal
import scipy.fft as scipy_fft
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field
from langchain_core.tools import tool

# Variable globale pour stocker le graphique généré -- reste un attribut de
# module PARTAGE, meme convention que tous les autres outils generant un
# graphique dans ce projet (filter_designer, cem_checker, etc. font tous
# `pt.last_graph_b64 = ...`) : le rendre isole par session sortirait du
# perimetre de ce fix (toucherait une quinzaine de fichiers) et le risque
# est faible (juste une image PNG temporaire, remise a None a chaque tour
# par app/ui/chat.py, pas un etat de code arbitraire).
last_graph_b64 = None


def _build_restricted_builtins():
    return {
        "print": print,
        "range": range,
        "len": len,
        "sum": sum,
        "min": min,
        "max": max,
        "sorted": sorted,
        "enumerate": enumerate,
        "abs": abs,
        "int": int,
        "float": float,
        "str": str,
        "list": list,
        "dict": dict,
        "set": set,
        "tuple": tuple,
        "zip": zip,
        "map": map,
        "filter": filter,
        "round": round,
        # necessaire pour que numpy fonctionne : certaines operations
        # (ex: ndarray.mean()) declenchent en interne une instruction
        # d'import Python au moment de l'appel (pas seulement au chargement
        # du module), qui a besoin de __import__ present dans __builtins__
        # -- meme si le module cible est deja charge en memoire. Bug
        # preexistant confirme sur l'ancien code (identique avant ce fix),
        # pas une regression introduite ici. N'affaiblit pas le blocage de
        # la partie B : ce dernier est une verification AST sur le TEXTE du
        # code soumis (ast.Call de nom '__import__'), independante de ce
        # qui est present dans ce dict au moment de l'execution.
        "__import__": __import__,
    }


# ==========================================================================
# Fix 2 partie B -- verification AVANT execution des patterns d'evasion de
# sandbox les plus connus (analyse via `ast`, pas juste une recherche
# textuelle). ATTENTION, a documenter honnetement (voir docstring de
# l'outil plus bas et le rapport de tache) : ceci reduit le risque
# (defense en profondeur), ce n'est PAS une garantie d'isolation totale --
# un sandboxing exec() complet necessiterait un sous-processus ou
# conteneur separe, hors perimetre de ce fix. Un attaquant suffisamment
# determine peut probablement trouver un contournement non couvert par
# cette liste (ex: via d'autres dunder/attributs non listes, ou des
# techniques de reflexion moins connues).
# ==========================================================================

_BLOCKED_ATTRIBUTES = {
    "__class__", "__bases__", "__subclasses__", "__globals__",
    "__builtins__", "__mro__", "__subclasshook__", "__reduce__",
    "__reduce_ex__", "__getattribute__", "__init_subclass__",
    "__import__",
}
_BLOCKED_MODULES = {"os", "subprocess", "sys", "importlib", "ctypes", "socket", "shutil"}
_BLOCKED_CALLS = {"eval", "exec", "__import__", "compile", "open", "vars", "globals", "locals"}


def _find_unsafe_pattern(code: str):
    """Analyse le code via le module ast AVANT toute execution, cherche
    les patterns d'evasion de sandbox les plus courants (acces aux
    dunder de reflexion type __class__/__bases__/__subclasses__/
    __globals__, import de modules dangereux, appel a eval/exec/open
    imbrique). Retourne un message d'erreur (str) si un pattern est
    trouve, None sinon. Si le code a une erreur de syntaxe, ne bloque
    rien ici -- laisse l'erreur de syntaxe normale remonter a l'execution
    reelle, avec son propre message clair."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _BLOCKED_ATTRIBUTES:
            return (
                f"accès à l'attribut '{node.attr}' bloqué (pattern d'évasion "
                f"de sandbox connu, ex: contournement via ().__class__.__bases__...)"
            )
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in _BLOCKED_MODULES:
                    return f"import de '{top}' bloqué (module non autorisé)"
        if isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top in _BLOCKED_MODULES:
                return f"import de '{top}' bloqué (module non autorisé)"
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else (
                func.attr if isinstance(func, ast.Attribute) else None
            )
            if name in _BLOCKED_CALLS:
                return f"appel à '{name}(...)' bloqué (fonction non autorisée)"

    return None


class PythonExecutorInput(BaseModel):
    code: str = Field(
        description="Code Python valide. Résultat dans 'result'. Pour graphique : result = 'graph'."
    )


def create_python_executor_tool():
    """Fix 2 partie A -- cree une instance ISOLEE de python_executor :
    chaque appel (un par session Streamlit, effectue dans
    app.agent.create_agent()) obtient son PROPRE espace de noms
    d'execution (session_globals), au lieu du dict python_globals unique
    au niveau module utilise auparavant et PARTAGE par tous les
    utilisateurs connectes au meme process serveur -- un utilisateur A ne
    voit plus les variables definies par un utilisateur B."""

    session_globals = {
        "__builtins__": _build_restricted_builtins(),
        "np": np,
        "signal": signal,
        "plt": plt,
        "scipy_fft": scipy_fft,
        "fft": scipy_fft.fft,
        "ifft": scipy_fft.ifft,
        "fftfreq": scipy_fft.fftfreq,
        "rfft": scipy_fft.rfft,
        "rfftfreq": scipy_fft.rfftfreq,
        "butter": signal.butter,
        "freqz": signal.freqz,
        "lfilter": signal.lfilter,
        "sosfilt": signal.sosfilt,
        "welch": signal.welch,
    }

    @tool(args_schema=PythonExecutorInput)
    def python_executor(code: str) -> str:
        """
        Exécute du code Python scientifique.
        Bibliothèques : np (numpy), signal (scipy.signal), plt (matplotlib.pyplot).
        Pour un graphique : assigne result = 'graph'.
        Pour un résultat numérique : assigne result = valeur.
        Quand un graphique est généré, il est affiché automatiquement à
        l'utilisateur, séparément et en dehors de ta réponse en texte -- ne
        tente jamais de l'inclure, le référencer ou l'insérer dans ta réponse
        (ni avec une syntaxe du type {resultat}/{result}/{graph}, ni avec du
        Markdown image comme ![...](...), ni avec un bloc JSON ou toute autre
        syntaxe de substitution) : décris-le uniquement en mots, normalement,
        comme le reste de ta réponse.

        Sécurité : cet outil execute le code dans un espace de noms isolé par
        session (pas de partage entre utilisateurs) et bloque avant exécution
        les patterns d'évasion de sandbox les plus connus (accès à
        __class__/__bases__/__subclasses__/__globals__, import de
        os/subprocess/sys, appel imbriqué à eval/exec/open). Ceci reste une
        réduction de risque (défense en profondeur), PAS une garantie
        d'isolation totale -- une isolation complète nécessiterait un
        sous-processus ou conteneur séparé.
        """
        global last_graph_b64

        if "result" not in code:
            return (
                "ERREUR DE FORMAT : ton code ne contient pas de variable 'result'. "
                "Assigne le résultat à 'result', ou result = 'graph' si tu génères un graphique."
            )

        unsafe_reason = _find_unsafe_pattern(code)
        if unsafe_reason:
            return (
                f"ERREUR DE SÉCURITÉ : code rejeté avant exécution -- {unsafe_reason}. "
                "Reformule ton code sans ce pattern."
            )

        output = io.StringIO()

        try:
            session_globals.pop("result", None)
            plt.close("all")

            # Nettoyage du code
            cleaned_lines = []
            for line in code.split("\n"):
                if line.strip().startswith("import ") or line.strip().startswith("from "):
                    continue
                if "plt.show()" in line and "result" in line:
                    line = "result = 'graph'"
                elif "plt.show()" in line:
                    line = line.replace("plt.show()", "pass")
                cleaned_lines.append(line)

            cleaned_code = "\n".join(cleaned_lines)

            if "plt." in cleaned_code and "result" not in cleaned_code:
                cleaned_code += "\nresult = 'graph'"

            with contextlib.redirect_stdout(output):
                exec(cleaned_code, session_globals, session_globals)

            result_value = session_globals.get("result", None)

            if result_value == "graph" or plt.get_fignums():
                # Taille forcee ICI, point unique (un seul appel a savefig
                # dans tout l'outil) plutot que dans chaque code genere par
                # le LLM : le code execute vient du LLM a chaque appel (pas
                # de figsize impose dans le system prompt), donc sans ce
                # set_size_inches la taille finale dependait de ce que le
                # LLM choisissait -- souvent la taille par defaut de
                # matplotlib (~6.4x4.8 po) ou plus, ce qui donnait des
                # graphiques avec beaucoup d'espace vide autour du contenu
                # reel dans le chat (mesure : 856x678px sur "Trace la FFT
                # d'un signal sinusoidal de 50Hz" avant ce fix). Applique
                # APRES coup sur la figure courante : remplace/ecrase tout
                # figsize deja choisi par le code genere, garantit une
                # taille de sortie constante quel que soit ce que le LLM a
                # fait.
                plt.gcf().set_size_inches(6, 4)
                buf = io.BytesIO()
                plt.savefig(buf, format="png", dpi=110, bbox_inches="tight")
                plt.close("all")
                last_graph_b64 = base64.b64encode(buf.getvalue()).decode()
                return "GRAPH_GENERATED"

            if result_value is not None:
                return str(result_value)

            printed = output.getvalue().strip()
            if printed:
                return printed

            return "Code exécuté avec succès."

        except Exception as e:
            return (
                f"ERREUR D'EXÉCUTION PYTHON : {e}. "
                "Corrige la syntaxe ou la logique du code et réessaie."
            )

    return python_executor
