import io
import base64
import math
import numpy as np
import scipy.signal as signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field
from langchain_core.tools import tool
import app.tools.core.python_tool as pt
from app.tools.electronics.filter.filter_tool import _plot_analysis_grid, _stability_text_from_poles


class TransferFunctionAnalysisInput(BaseModel):
    domain: str = Field(
        description="Domaine de la fonction de transfert : 'z' (discret/numerique, "
        "necessite sampling_freq) ou 's' (continu/analogique, Laplace)"
    )
    numerator: list = Field(
        description="Coefficients du numerateur, puissances decroissantes (ex: [1, 2] pour s+2 ou z+2)"
    )
    denominator: list = Field(
        description="Coefficients du denominateur, puissances decroissantes (ex: [1, 3, 2] pour s^2+3s+2)"
    )
    sampling_freq: float = Field(
        default=0.0,
        description="Frequence d'echantillonnage en Hz -- requis (>0) si domain='z', ignore si domain='s'"
    )
    freq_min_hz: float = Field(
        default=0.0,
        description="Frequence min (Hz) du trace, domain='s' uniquement. 0.0 (defaut) = "
        "calcul automatique a partir de la position des poles."
    )
    freq_max_hz: float = Field(
        default=0.0,
        description="Frequence max (Hz) du trace, domain='s' uniquement. 0.0 (defaut) = "
        "calcul automatique a partir de la position des poles."
    )


def _auto_freq_range_from_poles(poles: np.ndarray):
    """Calcule automatiquement une plage de frequences (Hz) raisonnable pour
    tracer une fonction de transfert continue, a partir de la position de ses
    poles -- environ 2 decades en dessous du pole le plus bas et 2 decades
    au-dessus du pole le plus haut (couvre confortablement les zones d'interet
    : plat avant coupure, coupure(s), roll-off apres). Repli sur [1, 1000] Hz
    si aucun pole non nul n'est trouve (ex: denominateur constant)."""
    pole_freqs = np.abs(poles) / (2 * math.pi)
    pole_freqs = pole_freqs[pole_freqs > 1e-9]
    if pole_freqs.size == 0:
        return 1.0, 1000.0
    f_lo = max(float(pole_freqs.min()) / 100.0, 1e-3)
    f_hi = float(pole_freqs.max()) * 100.0
    if f_hi <= f_lo:
        f_hi = f_lo * 1000.0
    return f_lo, f_hi


@tool(args_schema=TransferFunctionAnalysisInput)
def filter_transfer_function_analysis(
    domain: str,
    numerator: list,
    denominator: list,
    sampling_freq: float = 0.0,
    freq_min_hz: float = 0.0,
    freq_max_hz: float = 0.0,
) -> str:
    """
    Analyse une fonction de transfert DEJA DONNEE par l'utilisateur (H(s) ou
    H(z), coefficients numerateur/denominateur fournis directement) -- trace
    la grille complete (magnitude, phase, retard de groupe, poles-zeros +
    diagnostic de stabilite), comme filter_designer mais SANS concevoir de
    filtre depuis un gabarit. Utiliser pour "voici un H(s)/H(z), analyse-le",
    "j'ai une fonction de transfert, trace-moi le Bode/la reponse" -- jamais
    filter_designer (qui CONCOIT un filtre a partir de specifications type
    Butterworth/Chebyshev/etc., ne recoit pas de fonction de transfert
    existante). domain='z' : reponse via freqz (discret, jusqu'a Nyquist,
    reference cercle unite). domain='s' : reponse via freqs (continu, w en
    rad/s directement, reference axe imaginaire Re=0) -- la plage de
    frequences peut etre calculee automatiquement a partir des poles si
    freq_min_hz/freq_max_hz sont omis (0.0).
    """
    if domain not in ("z", "s"):
        return f"ERREUR DE FORMAT : domain doit etre 'z' ou 's'. Valeur recue : '{domain}'"

    if not numerator or not denominator:
        return "ERREUR DE FORMAT : numerator et denominator ne doivent pas etre vides."

    if all(abs(float(c)) < 1e-15 for c in denominator):
        return "ERREUR DE FORMAT : denominator ne peut pas etre entierement nul."

    if domain == "z" and sampling_freq <= 0:
        return "ERREUR DE FORMAT : sampling_freq doit etre strictement positive pour domain='z'."

    try:
        b = np.array([float(c) for c in numerator], dtype=float)
        a = np.array([float(c) for c in denominator], dtype=float)
        zeros = np.roots(b) if len(b) > 1 else np.array([])
        poles = np.roots(a) if len(a) > 1 else np.array([])

        if domain == "z":
            nyq = sampling_freq / 2
            w = np.linspace(0, np.pi * 0.999, 2000)
            freqs_hz = w * sampling_freq / (2 * np.pi)
            _, h = signal.freqz(b, a, worN=w)
            _, gd_samples = signal.group_delay((b, a), w=w)
            gd_values = gd_samples / sampling_freq  # secondes
            gd_ylabel = "Retard de groupe (s)"
            stability_line = _stability_text_from_poles(poles, "z")
            range_note = f"Plage : 0 a {nyq:.3f} Hz (Nyquist), frequence d'echantillonnage {sampling_freq} Hz."
        else:
            if freq_min_hz > 0 and freq_max_hz > freq_min_hz:
                f_lo, f_hi = freq_min_hz, freq_max_hz
                range_note = f"Plage : {f_lo:.3f} a {f_hi:.3f} Hz (fournie explicitement)."
            else:
                f_lo, f_hi = _auto_freq_range_from_poles(poles)
                range_note = (
                    f"Plage : {f_lo:.3f} a {f_hi:.3f} Hz (calculee automatiquement, "
                    f"~2 decades autour de la position des poles)."
                )
            freqs_hz = np.logspace(math.log10(f_lo), math.log10(f_hi), 2000)
            w = 2 * np.pi * freqs_hz
            _, h = signal.freqs(b, a, worN=w)
            phase_unwrapped = np.unwrap(np.angle(h))
            gd_values = -np.gradient(phase_unwrapped, w)  # secondes
            gd_ylabel = "Retard de groupe (s)"
            stability_line = _stability_text_from_poles(poles, "s")

        magnitude_db = 20 * np.log10(np.abs(h) + 1e-15)
        phase_deg = np.angle(h, deg=True)

        _plot_analysis_grid(
            freqs_hz, magnitude_db, phase_deg, gd_values, gd_ylabel,
            zeros, poles, domain=domain,
            title_suffix=f"H({domain}) fourni par l'utilisateur",
        )

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
        plt.close("all")
        pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

        num_str = ", ".join(f"{v:.6g}" for v in b)
        den_str = ", ".join(f"{v:.6g}" for v in a)
        zeros_str = ", ".join(f"{z.real:.4f}{'+' if z.imag >= 0 else ''}{z.imag:.4f}j" for z in zeros) or "aucun"
        poles_str = ", ".join(f"{p.real:.4f}{'+' if p.imag >= 0 else ''}{p.imag:.4f}j" for p in poles) or "aucun"

        return (
            f"ANALYSE DE FONCTION DE TRANSFERT — domaine '{domain}'\n\n"
            f"Numerateur : [{num_str}]\n"
            f"Denominateur : [{den_str}]\n"
            f"{range_note}\n\n"
            f"Zeros : [{zeros_str}]\n"
            f"Poles : [{poles_str}]\n\n"
            f"{stability_line}\n\n"
            f"GRAPH_GENERATED — Magnitude, phase, retard de groupe et poles-zeros affiches."
        )

    except Exception as e:
        return f"ERREUR analyse fonction de transfert : {e}."
