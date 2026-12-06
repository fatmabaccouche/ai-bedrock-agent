import io
import base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field
from langchain_core.tools import tool
import app.tools.core.python_tool as pt
from app.tools.electronics.power_converters.rectifier_engine import (
    VALID_RECTIFIER_MODES,
    VALID_LOAD_TYPES,
    simulate_rectifier_converged,
    compute_formula_vmoy,
)

_MODE_NAMES = {
    "non_commande": "Redresseur PD2 monophase NON COMMANDE (pont de diodes)",
    "commande": "Redresseur PD2 monophase COMMANDE (pont de thyristors)",
}


def _style_dark_axes(ax):
    ax.set_facecolor('#141414')
    ax.tick_params(colors='#a3a3a3')
    ax.xaxis.label.set_color('#a3a3a3')
    ax.yaxis.label.set_color('#a3a3a3')
    ax.title.set_color('#e5e5e5')
    for spine in ax.spines.values():
        spine.set_color('#2a2a2a')
    ax.grid(True, color='#2a2a2a', linestyle='--', alpha=0.5)


class RectifierAnalyzerInput(BaseModel):
    rectifier_mode: str = Field(
        description="'non_commande' (pont de diodes) ou 'commande' (pont de thyristors, "
        "angle d'amorcage alpha_deg)."
    )
    alpha_deg: float = Field(
        default=0.0,
        description="Angle d'amorcage en degres (0-180), pertinent uniquement si "
        "rectifier_mode='commande' (ignore et traite comme 0 sinon)."
    )
    ve_rms_v: float = Field(description="Tension efficace de la source alternative (V)")
    freq_hz: float = Field(default=50.0, description="Frequence reseau (Hz), defaut 50")
    load_type: str = Field(description="'R', 'RL', ou 'RLE'")
    resistance_ohm: float = Field(description="Resistance de charge R (ohms)")
    inductance_h: float = Field(
        default=0.0,
        description="Inductance de charge L (H) -- requis si load_type='RL' ou 'RLE', ignore si 'R'."
    )
    fem_e_v: float = Field(
        default=0.0,
        description="Force contre-electromotrice E (V) -- pertinent uniquement si load_type='RLE'."
    )


@tool(args_schema=RectifierAnalyzerInput)
def rectifier_analyzer(
    rectifier_mode: str,
    ve_rms_v: float,
    load_type: str,
    resistance_ohm: float,
    alpha_deg: float = 0.0,
    freq_hz: float = 50.0,
    inductance_h: float = 0.0,
    fem_e_v: float = 0.0,
) -> str:
    """
    ATTENTION AVANT TOUT APPEL : cet outil est reserve au redresseur PD2
    MONOPHASE. Si la demande mentionne "PD3", "triphase"/"triphasee", "pont
    de Graetz triphase", "VLL" ou "tension composee", N'UTILISE JAMAIS CET
    OUTIL -- utilise three_phase_rectifier_analyzer a la place. Cet outil
    accepterait ces parametres SANS ERREUR (en traitant a tort une VLL
    comme une tension monophasee ve_rms_v), produisant un resultat
    numeriquement plausible mais FAUX -- aucune validation ne le detecte ici.

    Analyse un redresseur PD2 monophase (pont complet) -- 'non_commande'
    (diodes) ou 'commande' (thyristors, angle d'amorcage alpha_deg). Simule
    numeriquement le courant de charge (integration RK4 avec logique de
    commutation explicite : commutation naturelle pour les diodes, retardee
    de alpha et soumise au forward-bias pour les thyristors) jusqu'au regime
    periodique etabli -- c'est la reference, pas juste une verification.
    Determine le regime de conduction (continu/discontinu) directement par
    simulation (le courant touche-t-il zero ?), jamais suppose. Rapporte
    Vmoy simule TOUJOURS, et Vmoy par formule fermee UNIQUEMENT quand une
    formule valide s'applique au regime detecte : charge 'R' a une formule
    universelle (Vmoy=(Vmax/pi)(1+cos(alpha)), valable aussi pour
    non_commande avec alpha=0) ; charge 'RL'/'RLE' n'a de formule simple
    (Vmoy=(2*Vmax/pi)*cos(alpha)) QUE si la conduction est confirmee continue
    par la simulation -- sinon indique explicitement qu'aucune forme fermee
    simple ne s'applique (equation transcendante, valeur venant uniquement de
    la simulation). NE COUVRE PAS : empietement/commutation (Ls=0 supposee),
    triphase, pont mixte, harmoniques cote reseau/facteur de puissance.
    Utiliser pour toute demande d'analyse de redresseur monophase a diodes
    ou a thyristors, de Vmoy redresse, ou de regime de conduction continu/
    discontinu.
    """
    if rectifier_mode not in VALID_RECTIFIER_MODES:
        return f"ERREUR DE FORMAT : rectifier_mode doit etre parmi {VALID_RECTIFIER_MODES}."
    if load_type not in VALID_LOAD_TYPES:
        return f"ERREUR DE FORMAT : load_type doit etre parmi {VALID_LOAD_TYPES}."
    if ve_rms_v <= 0:
        return "ERREUR DE FORMAT : ve_rms_v doit etre strictement positive."
    if freq_hz <= 0:
        return "ERREUR DE FORMAT : freq_hz doit etre strictement positive."
    if resistance_ohm <= 0:
        return "ERREUR DE FORMAT : resistance_ohm doit etre strictement positive."
    if load_type in ("RL", "RLE") and inductance_h <= 0:
        return f"ERREUR DE FORMAT : inductance_h doit etre strictement positive pour load_type='{load_type}'."
    if rectifier_mode == "commande" and not (0.0 <= alpha_deg <= 180.0):
        return "ERREUR DE FORMAT : alpha_deg doit etre entre 0 et 180 pour rectifier_mode='commande'."

    alpha_effective = alpha_deg if rectifier_mode == "commande" else 0.0
    e_used = fem_e_v if load_type == "RLE" else 0.0
    l_used = inductance_h if load_type in ("RL", "RLE") else 0.0

    try:
        sim = simulate_rectifier_converged(
            rectifier_mode, load_type, ve_rms_v, alpha_effective, freq_hz,
            resistance_ohm, l=l_used, e=e_used,
        )
        vmoy_formula, formula_name, confiance = compute_formula_vmoy(
            rectifier_mode, load_type, ve_rms_v, alpha_effective
        )

        if load_type == "R":
            formula_applies = True
        else:
            formula_applies = not sim["is_discontinuous"]

        # --- Graphique : Ve(t), tension de charge, courant de charge ---
        # simulate_rectifier n'enregistre que la DERNIERE periode simulee ;
        # comme le regime est deja etabli (periodique), on la duplique 3x
        # pour l'affichage plutot que de re-simuler.
        n_repeat = 3
        period_s = sim["t_hist"][-1] + (sim["t_hist"][1] - sim["t_hist"][0])
        t_plot = np.concatenate([sim["t_hist"] + k * period_s for k in range(n_repeat)])
        ve_plot = np.tile(sim["ve_hist"], n_repeat)
        vload_plot = np.tile(sim["vload_hist"], n_repeat)
        i_plot = np.tile(sim["i_hist"], n_repeat)

        plt.close("all")
        fig, axes = plt.subplots(3, 1, figsize=(10, 9.5), sharex=True)
        fig.patch.set_facecolor('#1a1a1a')
        for ax in axes:
            _style_dark_axes(ax)

        t_ms = t_plot * 1000
        axes[0].plot(t_ms, ve_plot, color='#6366f1', linewidth=1.2)
        axes[0].set_title(f"{_MODE_NAMES[rectifier_mode]} — Ve(t)", color='#e5e5e5', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Ve (V)')

        axes[1].plot(t_ms, vload_plot, color='#f97316', linewidth=1.2)
        axes[1].set_title('Tension de charge', color='#e5e5e5', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('V charge (V)')

        axes[2].plot(t_ms, i_plot, color='#22c55e', linewidth=1.2)
        axes[2].set_title('Courant de charge', color='#e5e5e5', fontsize=12, fontweight='bold')
        axes[2].set_xlabel('Temps (ms)')
        axes[2].set_ylabel('I charge (A)')

        plt.tight_layout(pad=2.0)
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
        plt.close("all")
        pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

        # --- Texte de sortie ---
        lines = [f"{_MODE_NAMES[rectifier_mode]} — charge '{load_type}'\n"]
        if rectifier_mode == "commande":
            lines.append(f"Angle d'amorcage alpha = {alpha_deg:.2f}°")
        else:
            lines.append("Angle d'amorcage : non applicable (diodes -- physiquement equivalent a alpha=0).")

        if load_type == "R":
            # Pour une charge R pure, le courant suit algebriquement la
            # tension et touche naturellement zero a chaque commutation (ou
            # avant alpha en commande) -- la classification CCM/DCM classique
            # ne s'applique pas ici (elle concerne la persistance du courant
            # DANS une charge a memoire/inertie). L'angle de conduction
            # (180°-alpha attendu) est la grandeur pertinente, pas un
            # continu/discontinu binaire.
            lines.append(
                f"Angle de conduction mesure (par demi-cycle) : {sim['conduction_angle_deg']:.2f}° "
                f"(attendu 180°-alpha={180-alpha_deg:.2f}° -- charge resistive pure, le courant suit "
                f"la tension sans inertie, la notion classique de conduction continue/discontinue "
                f"ne s'applique pas de la meme facon que pour une charge a memoire RL/RLE)."
            )
        else:
            regime_str = "DISCONTINUE (DCM)" if sim["is_discontinuous"] else "CONTINUE (CCM)"
            lines.append(f"Regime de conduction (determine par simulation) : {regime_str}")
            lines.append(f"Angle de conduction mesure (par demi-cycle) : {sim['conduction_angle_deg']:.2f}°")

        lines.append(f"\nVmoy (simulation, regime etabli) : {sim['vC_avg']:.4f} V")
        if formula_applies:
            err_pct = abs(sim["vC_avg"] - vmoy_formula) / abs(vmoy_formula) * 100 if vmoy_formula else 0.0
            lines.append(
                f"Vmoy (formule fermee {formula_name}) : {vmoy_formula:.4f} V "
                f"(ecart {err_pct:.3f}%, confiance {confiance})"
            )
        else:
            lines.append(
                f"PAS de forme fermee simple pour ce regime (charge '{load_type}' en conduction "
                f"discontinue -- equation transcendante, aucune solution analytique simple). "
                f"La formule candidate {formula_name}={vmoy_formula:.4f} V NE S'APPLIQUE PAS ici "
                f"(valable uniquement en conduction continue) -- valeur de simulation seule a retenir."
            )

        lines.append(f"\nOndulation tension de charge (crete a crete) : {sim['delta_vC']:.4f} V")
        lines.append(f"Courant de charge moyen : {sim['i_avg']:.4f} A")
        lines.append(f"Courant de charge efficace (RMS) : {sim['i_rms']:.4f} A")

        lines.append(
            "\nHORS SCOPE (non couvert par cette version) : empietement/commutation (inductance de "
            "source Ls supposee nulle, source ideale), triphase (P3/PD3), pont mixte (diodes+"
            "thyristors), harmoniques cote reseau/facteur de puissance."
        )
        lines.append("\nGRAPH_GENERATED — Ve(t), tension de charge et courant de charge affiches.")

        return "\n".join(lines)

    except Exception as e:
        return f"ERREUR analyse redresseur : {e}."
