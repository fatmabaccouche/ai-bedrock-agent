import io
import base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field
from langchain_core.tools import tool
import app.tools.core.python_tool as pt
from app.tools.electronics.power_converters.reversible_engine import (
    VALID_TOPOLOGIES,
    DEFAULT_RIPPLE_TARGET,
    simulate_reversible_converged,
    compute_formulas,
    suggest_inductance,
    detect_quadrants,
)

_TOPOLOGY_NAMES = {
    "2_quadrants": "Hacheur reversible en courant (2 quadrants, I et II)",
    "4_quadrants": "Hacheur en pont (4 quadrants, commande bipolaire)",
}

_CONVENTION_TEXT = (
    "Convention V-I utilisee (standard, sens trigonometrique depuis Quadrant I -- "
    "NON verifiee contre un cours specifique, a corriger si votre convention differe) : "
    "Quadrant I (V>0,I>0, traction avant) — Quadrant II (V>0,I<0, freinage regeneratif "
    "meme sens) — Quadrant III (V<0,I<0, traction inverse) — Quadrant IV (V<0,I>0, "
    "freinage regeneratif inverse)."
)


def _style_dark_axes(ax):
    ax.set_facecolor('#141414')
    ax.tick_params(colors='#a3a3a3')
    ax.xaxis.label.set_color('#a3a3a3')
    ax.yaxis.label.set_color('#a3a3a3')
    ax.title.set_color('#e5e5e5')
    for spine in ax.spines.values():
        spine.set_color('#2a2a2a')
    ax.grid(True, color='#2a2a2a', linestyle='--', alpha=0.5)


class ReversibleChopperAnalyzerInput(BaseModel):
    topology: str = Field(
        description="'2_quadrants' (reversible en courant, quadrants I et II uniquement, "
        "Vmoy reste dans [0,Ve]) ou '4_quadrants' (pont complet, commande BIPOLAIRE "
        "uniquement -- commande unipolaire hors scope)."
    )
    ve_v: float = Field(description="Tension d'entree Ve (V)")
    alpha: float = Field(description="Rapport cyclique (0 a 1)")
    switching_freq_hz: float = Field(description="Frequence de decoupage (Hz)")
    resistance_ohm: float = Field(description="Resistance de charge R (ohms)")
    inductance_h: float = Field(
        default=0.0,
        description="Inductance de charge L (H). Si non fournie (0.0), une valeur est "
        "suggeree automatiquement pour une ondulation cible d'environ 20%."
    )
    fem_e_v: float = Field(
        default=0.0,
        description="Force contre-electromotrice E (V) de la charge RLE -- seul type de "
        "charge pertinent ici (contexte traction/freinage). E peut representer un "
        "fonctionnement en quadrant II : ATTENTION, verifie numeriquement que c'est une "
        "valeur de E POSITIVE et SUPERIEURE a Vmoy=alpha*Ve (pas negative) qui produit un "
        "courant negatif -- documente ici pour eviter l'erreur de convention inverse."
    )


@tool(args_schema=ReversibleChopperAnalyzerInput)
def reversible_chopper_analyzer(
    topology: str,
    ve_v: float,
    alpha: float,
    switching_freq_hz: float,
    resistance_ohm: float,
    inductance_h: float = 0.0,
    fem_e_v: float = 0.0,
) -> str:
    """
    Analyse un hacheur reversible en courant (2 quadrants, I et II) ou un
    hacheur en pont (4 quadrants, commande BIPOLAIRE uniquement -- commande
    unipolaire hors scope). Convention V-I standard documentee explicitement
    dans la sortie (Quadrant I=V>0,I>0 ... IV=V<0,I>0), NON verifiee contre un
    cours specifique. Contrairement a chopper_designer (diode unique), ces 2
    topologies utilisent des paires interrupteur+diode antiparallele
    complementaires : la tension de sortie ne depend QUE de la commande
    (alpha), JAMAIS du signe du courant -- pas de notion de conduction
    discontinue ici (verifie par simulation, documente dans la sortie).
    Calcule Vmoy et l'ondulation de courant (formule ET simulation, ecart
    rapporte, confiance MOYENNE -- deduites par analogie avec le buck, pas
    encore verifiees dans ce contexte avant cette version). Determine le(s)
    quadrant(s) de fonctionnement REELLEMENT observe(s) sur le cycle simule
    (signe instantane de V et I, jamais suppose depuis les parametres
    d'entree). Charge RLE uniquement. NE COUVRE PAS la commande unipolaire
    (4 quadrants), les variantes reversibles en tension seule, ni le bilan
    energetique regeneratif detaille. Utiliser pour toute demande d'analyse
    de hacheur reversible, de freinage regeneratif, ou de fonctionnement
    multi-quadrants.
    """
    if topology not in VALID_TOPOLOGIES:
        return f"ERREUR DE FORMAT : topology doit etre parmi {VALID_TOPOLOGIES}."
    if ve_v <= 0:
        return "ERREUR DE FORMAT : ve_v doit etre strictement positive."
    if not (0.0 < alpha < 1.0):
        return "ERREUR DE FORMAT : alpha doit etre strictement entre 0 et 1."
    if switching_freq_hz <= 0:
        return "ERREUR DE FORMAT : switching_freq_hz doit etre strictement positive."
    if resistance_ohm <= 0:
        return "ERREUR DE FORMAT : resistance_ohm doit etre strictement positive."

    try:
        l_suggested = None
        if inductance_h <= 0:
            l_suggested = suggest_inductance(topology, ve_v, alpha, switching_freq_hz, resistance_ohm, fem_e_v)
            l_used = l_suggested
        else:
            l_used = inductance_h

        sim = simulate_reversible_converged(topology, ve_v, alpha, switching_freq_hz, resistance_ohm, l_used, e=fem_e_v)
        vmoy_theo, dil_theo = compute_formulas(topology, ve_v, alpha, switching_freq_hz, l_used)

        vmoy_sim = sim["vC_avg"]
        vmoy_err = abs(vmoy_sim - vmoy_theo) / abs(vmoy_theo) * 100 if vmoy_theo else 0.0
        dil_sim = sim["delta_iL"]
        dil_err = abs(dil_sim - dil_theo) / dil_theo * 100 if dil_theo else 0.0

        quadrant_fractions = detect_quadrants(sim["vload_hist"], sim["i_hist"])

        # --- Graphique : tension de sortie + courant (signe visible), 3 periodes ---
        n_repeat = 3
        T_period = sim["t_hist"][-1] + (sim["t_hist"][1] - sim["t_hist"][0])
        t_plot = np.concatenate([sim["t_hist"] + k * T_period for k in range(n_repeat)])
        vload_plot = np.tile(sim["vload_hist"], n_repeat)
        i_plot = np.tile(sim["i_hist"], n_repeat)

        plt.close("all")
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)
        fig.patch.set_facecolor('#1a1a1a')
        for ax in (ax1, ax2):
            _style_dark_axes(ax)

        t_ms = t_plot * 1000
        ax1.plot(t_ms, vload_plot, color='#f97316', linewidth=1.2)
        ax1.axhline(0, color='#404040', linewidth=0.8)
        ax1.set_title(f"{_TOPOLOGY_NAMES[topology]} — tension de sortie", color='#e5e5e5', fontsize=12, fontweight='bold')
        ax1.set_ylabel('V charge (V)')

        ax2.plot(t_ms, i_plot, color='#22c55e', linewidth=1.2)
        ax2.axhline(0, color='#404040', linewidth=0.8)
        ax2.set_title('Courant de charge (signe visible)', color='#e5e5e5', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Temps (ms)')
        ax2.set_ylabel('I charge (A)')

        plt.tight_layout(pad=2.0)
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
        plt.close("all")
        pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

        # --- Texte de sortie ---
        lines = [f"{_TOPOLOGY_NAMES[topology]}\n", _CONVENTION_TEXT + "\n"]
        lines.append(f"alpha = {alpha:.4f}")
        lines.append(f"Vmoy (simulation) = {vmoy_sim:.4f} V")
        lines.append(f"Vmoy (formule, confiance moyenne) = {vmoy_theo:.4f} V (ecart {vmoy_err:.3f}%)\n")

        if l_suggested is not None:
            lines.append(
                f"L non fournie : valeur suggeree = {l_used*1e3:.4f} mH (ondulation cible "
                f"~{DEFAULT_RIPPLE_TARGET*100:.0f}% du courant moyen -- valeur indicative, pas garantie).\n"
            )
        else:
            lines.append(f"L utilisee = {l_used*1e3:.4f} mH (fournie par l'utilisateur)\n")

        lines.append(
            f"ONDULATION COURANT (delta_iL) :\n"
            f"  Formule (confiance moyenne) : {dil_theo:.6f} A\n"
            f"  Simulation : {dil_sim:.6f} A\n"
            f"  Ecart formule/simulation : {dil_err:.3f}%"
        )

        lines.append(
            "\nCONDUCTION : pas de mode discontinu ici -- paires interrupteur+diode "
            "antiparallele complementaires (l'un des deux conduit toujours, quel que soit "
            "le signe du courant). La tension de sortie ne depend que de alpha, jamais du "
            "courant (verifie par simulation)."
        )

        lines.append(f"\nCourant moyen : {sim['i_avg']:.4f} A, efficace (RMS) : {sim['i_rms']:.4f} A")
        lines.append(f"Courant min/max sur le cycle : {sim['i_min']:.4f} A / {sim['i_max']:.4f} A")

        if quadrant_fractions:
            q_str = ", ".join(f"{q} ({frac*100:.1f}% du temps)" for q, frac in sorted(quadrant_fractions.items()))
            lines.append(f"\nQUADRANT(S) EFFECTIVEMENT OBSERVE(S) (signe reel V/I, pas suppose) : {q_str}")
        else:
            lines.append("\nQUADRANT(S) OBSERVE(S) : aucun (tension toujours nulle ou courant nul -- cas degenere).")

        lines.append(
            "\nHORS SCOPE (non couvert par cette version) : commande unipolaire (4 quadrants), "
            "variante reversible en tension seule (2 quadrants autre que I/II), bilan "
            "energetique regeneratif detaille."
        )
        lines.append("\nGRAPH_GENERATED — Tension de sortie et courant de charge affiches.")

        return "\n".join(lines)

    except Exception as e:
        return f"ERREUR analyse hacheur reversible : {e}."
