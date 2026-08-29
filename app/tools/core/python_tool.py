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

python_globals = {
    "__builtins__": {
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
    },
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

# Variable globale pour stocker le graphique généré
last_graph_b64 = None


class PythonExecutorInput(BaseModel):
    code: str = Field(
        description="Code Python valide. Résultat dans 'result'. Pour graphique : result = 'graph'."
    )


@tool(args_schema=PythonExecutorInput)
def python_executor(code: str) -> str:
    """
    Exécute du code Python scientifique.
    Bibliothèques : np (numpy), signal (scipy.signal), plt (matplotlib.pyplot).
    Pour un graphique : assigne result = 'graph'.
    Pour un résultat numérique : assigne result = valeur.
    """
    global python_globals, last_graph_b64

    if "result" not in code:
        return (
            "ERREUR DE FORMAT : ton code ne contient pas de variable 'result'. "
            "Assigne le résultat à 'result', ou result = 'graph' si tu génères un graphique."
        )

    output = io.StringIO()

    try:
        python_globals.pop("result", None)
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
            exec(cleaned_code, python_globals, python_globals)

        result_value = python_globals.get("result", None)

        if result_value == "graph" or plt.get_fignums():
            buf = io.BytesIO()
            plt.savefig(buf, format="png", dpi=150, bbox_inches="tight")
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