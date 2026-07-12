import io
import base64
import numpy as np
import scipy.signal as signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field
from langchain_core.tools import tool
import app.tools.python_tool as pt


class FilterDesignInput(BaseModel):
    filter_type: str = Field(
        description="Type de filtre : 'lowpass', 'highpass', 'bandpass', 'bandstop'"
    )
    design_method: str = Field(
        description="Methode de conception : 'butter' (Butterworth), 'cheby1' (Chebyshev I), 'ellip' (Elliptique), 'bessel'"
    )
    order: int = Field(
        description="Ordre du filtre, entre 1 et 10"
    )
    cutoff_freq: float = Field(
        description="Frequence de coupure en Hz (pour bandpass/bandstop : frequence basse)"
    )
    sampling_freq: float = Field(
        description="Frequence d'echantillonnage en Hz (doit etre superieure a 2x la frequence de coupure)"
    )
    cutoff_freq2: float = Field(
        default=0.0,
        description="Deuxieme frequence de coupure en Hz pour bandpass/bandstop uniquement"
    )


@tool(args_schema=FilterDesignInput)
def filter_designer(
    filter_type: str,
    design_method: str,
    order: int,
    cutoff_freq: float,
    sampling_freq: float,
    cutoff_freq2: float = 0.0,
) -> str:
    """
    Conçoit un filtre numerique (Butterworth, Chebyshev, Elliptique, Bessel)
    et trace sa reponse en frequence (diagramme de Bode).
    Retourne les coefficients du filtre et affiche le graphique.
    Utilise cet outil pour toute demande de conception de filtre numerique.
    """

    # Validation
    valid_types = ["lowpass", "highpass", "bandpass", "bandstop"]
    valid_methods = ["butter", "cheby1", "ellip", "bessel"]

    if filter_type not in valid_types:
        return (
            f"ERREUR DE FORMAT : filter_type doit etre parmi {valid_types}. "
            f"Valeur recue : '{filter_type}'"
        )

    if design_method not in valid_methods:
        return (
            f"ERREUR DE FORMAT : design_method doit etre parmi {valid_methods}. "
            f"Valeur recue : '{design_method}'"
        )

    if order < 1 or order > 10:
        return "ERREUR DE FORMAT : order doit etre entre 1 et 10."

    if cutoff_freq <= 0 or cutoff_freq >= sampling_freq / 2:
        return (
            f"ERREUR DE FORMAT : cutoff_freq ({cutoff_freq}Hz) doit etre "
            f"inferieure a sampling_freq/2 ({sampling_freq/2}Hz) — critere de Nyquist."
        )

    try:
        # Normalisation de la frequence de coupure
        nyq = sampling_freq / 2

        if filter_type in ["bandpass", "bandstop"]:
            if cutoff_freq2 <= 0 or cutoff_freq2 >= nyq:
                return "ERREUR : cutoff_freq2 requis et valide pour bandpass/bandstop."
            Wn = [cutoff_freq / nyq, cutoff_freq2 / nyq]
        else:
            Wn = cutoff_freq / nyq

        # Conception du filtre
        if design_method == "butter":
            b, a = signal.butter(order, Wn, btype=filter_type)
            method_name = "Butterworth"
        elif design_method == "cheby1":
            b, a = signal.cheby1(order, 1, Wn, btype=filter_type)
            method_name = "Chebyshev I (rp=1dB)"
        elif design_method == "ellip":
            b, a = signal.ellip(order, 1, 40, Wn, btype=filter_type)
            method_name = "Elliptique (rp=1dB, rs=40dB)"
        elif design_method == "bessel":
            b, a = signal.bessel(order, Wn, btype=filter_type)
            method_name = "Bessel"

        # Reponse en frequence
        w, h = signal.freqz(b, a, worN=2000)
        freqs = w * sampling_freq / (2 * np.pi)
        magnitude_db = 20 * np.log10(np.abs(h) + 1e-12)

        # Graphique
        plt.close("all")
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
        fig.patch.set_facecolor('#1a1a1a')

        for ax in [ax1, ax2]:
            ax.set_facecolor('#141414')
            ax.tick_params(colors='#a3a3a3')
            ax.xaxis.label.set_color('#a3a3a3')
            ax.yaxis.label.set_color('#a3a3a3')
            ax.title.set_color('#e5e5e5')
            for spine in ax.spines.values():
                spine.set_color('#2a2a2a')
            ax.grid(True, color='#2a2a2a', linestyle='--', alpha=0.7)

        # Magnitude
        ax1.plot(freqs, magnitude_db, color='#6366f1', linewidth=2)
        ax1.axhline(y=-3, color='#f97316', linestyle='--',
                    linewidth=1, label='-3 dB')
        if filter_type in ["bandpass", "bandstop"]:
            ax1.axvline(x=cutoff_freq, color='#22c55e', linestyle='--',
                       linewidth=1, label=f'fc1={cutoff_freq}Hz')
            ax1.axvline(x=cutoff_freq2, color='#22c55e', linestyle='--',
                       linewidth=1, label=f'fc2={cutoff_freq2}Hz')
        else:
            ax1.axvline(x=cutoff_freq, color='#22c55e', linestyle='--',
                       linewidth=1, label=f'fc={cutoff_freq}Hz')
        ax1.set_title(
            f'Reponse en frequence — Filtre {method_name} {filter_type} '
            f'ordre {order}',
            color='#e5e5e5', fontsize=13, fontweight='bold'
        )
        ax1.set_xlabel('Frequence (Hz)')
        ax1.set_ylabel('Magnitude (dB)')
        ax1.set_ylim([-80, 5])
        ax1.legend(facecolor='#1a1a1a', edgecolor='#2a2a2a',
                  labelcolor='#a3a3a3', fontsize=10)

        # Phase
        phase_deg = np.angle(h, deg=True)
        ax2.plot(freqs, phase_deg, color='#f97316', linewidth=2)
        ax2.set_title('Reponse en phase', color='#e5e5e5',
                     fontsize=13, fontweight='bold')
        ax2.set_xlabel('Frequence (Hz)')
        ax2.set_ylabel('Phase (degres)')
        if filter_type in ["bandpass", "bandstop"]:
            ax2.axvline(x=cutoff_freq, color='#22c55e', linestyle='--', linewidth=1)
            ax2.axvline(x=cutoff_freq2, color='#22c55e', linestyle='--', linewidth=1)
        else:
            ax2.axvline(x=cutoff_freq, color='#22c55e', linestyle='--', linewidth=1)

        plt.tight_layout(pad=2.0)

        # Sauvegarde
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                   facecolor='#1a1a1a')
        plt.close("all")
        pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

        # Formatage des coefficients
        b_str = ", ".join([f"{v:.6f}" for v in b])
        a_str = ", ".join([f"{v:.6f}" for v in a])

        return (
            f"Filtre {method_name} {filter_type} ordre {order} concu avec succes.\n\n"
            f"Parametres :\n"
            f"- Frequence de coupure : {cutoff_freq} Hz\n"
            f"- Frequence d'echantillonnage : {sampling_freq} Hz\n"
            f"- Frequence de Nyquist : {nyq} Hz\n\n"
            f"Coefficients du numerateur b : [{b_str}]\n"
            f"Coefficients du denominateur a : [{a_str}]\n\n"
            f"GRAPH_GENERATED — Diagramme de Bode affiche (magnitude + phase)."
        )

    except Exception as e:
        return f"ERREUR conception filtre : {e}."