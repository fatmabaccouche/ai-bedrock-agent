import io
import base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field
from langchain_core.tools import tool
import app.tools.core.python_tool as pt
from app.tools.electronics.power_converters.three_phase_rectifier_engine import (
    VALID_RECTIFIER_MODES,
    VALID_LOAD_TYPES,
    simulate_rectifier_3ph_converged,
    compute_formula_vmoy_3ph,
)

_MODE_NAMES = {
    "non_commande": "Redresseur PD3 triphase NON COMMANDE (pont de Graetz, 6 diodes)",
    "commande": "Redresseur PD3 triphase COMMANDE (pont de Graetz, 6 thyristors)",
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


class ThreePhaseRectifierAnalyzerInput(BaseModel):
    rectifier_mode: str = Field(
        description="'non_commande' (pont de diodes) ou 'commande' (pont de thyristors, "
        "angle d'amorcage alpha_deg)."
    )
    alpha_deg: float = Field(
        default=0.0,
        description="Angle d'amorcage en degres (0-180), pertinent uniquement si "
        "rectifier_mode='commande' (ignore et traite comme 0 sinon)."
    )
    vll_rms_v: float = Field(description="Tension composee (line-to-line) efficace du reseau triphase (V)")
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


@tool(args_schema=ThreePhaseRectifierAnalyzerInput)
def three_phase_rectifier_analyzer(
    rectifier_mode: str,
    vll_rms_v: float,
    load_type: str,
    resistance_ohm: float,
    alpha_deg: float = 0.0,
    freq_hz: float = 50.0,
    inductance_h: float = 0.0,
    fem_e_v: float = 0.0,
) -> str:
    """
    Analyse un redresseur PD3 triphase (pont de Graetz) -- 'non_commande'
    (6 diodes) ou 'commande' (6 thyristors, angle d'amorcage alpha_deg).
    Simule numeriquement le courant de charge (integration RK4, logique de
    commutation EXPLICITE : 2 groupes de 3 interrupteurs independants,
    superieur=phase la plus haute, inferieur=phase la plus basse, 6
    commutations par cycle) jusqu'au regime periodique etabli -- c'est la
    reference, pas juste une verification. Determine le regime de conduction
    (continu/discontinu) directement par simulation, jamais suppose --
    IMPORTANT : contrairement au redresseur PD2 monophase, une charge R PURE
    en PD3 A REELLEMENT un regime discontinu (verifie : conduction continue
    seulement pour alpha<=60° environ, discontinue au-dela, nulle des
    alpha>=120°) -- ne jamais supposer un comportement PD2-like par analogie.
    Rapporte Vmoy simule TOUJOURS, et Vmoy par formule fermee
    (1.35*VLL_rms*cos(alpha)) UNIQUEMENT quand la conduction continue est
    confirmee par simulation, quel que soit le type de charge (R inclus).
    Calcule aussi le courant efficace/moyen dans chaque interrupteur (par
    symetrie du systeme equilibre, les 3 dispositifs de chaque groupe
    portent le meme courant -- confirme numeriquement, pas suppose). NE
    COUVRE PAS : P3 (simple alternance triphase), empietement/commutation
    (Ls=0 supposee), pont mixte, harmoniques cote reseau/facteur de
    puissance. Utiliser pour toute demande d'analyse de redresseur TRIPHASE
    (PD3, pont de Graetz triphase) -- jamais rectifier_analyzer qui ne
    couvre que le monophase (PD2).
    """
    if rectifier_mode not in VALID_RECTIFIER_MODES:
        return f"ERREUR DE FORMAT : rectifier_mode doit etre parmi {VALID_RECTIFIER_MODES}."
    if load_type not in VALID_LOAD_TYPES:
        return f"ERREUR DE FORMAT : load_type doit etre parmi {VALID_LOAD_TYPES}."
    if vll_rms_v <= 0:
        return "ERREUR DE FORMAT : vll_rms_v doit etre strictement positive."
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
        sim = simulate_rectifier_3ph_converged(
            rectifier_mode, vll_rms_v, alpha_effective, freq_hz, resistance_ohm, l=l_used, e=e_used,
        )
        vmoy_formula, formula_name, confiance = compute_formula_vmoy_3ph(
            rectifier_mode, vll_rms_v, alpha_effective
        )
        formula_applies = not sim["is_discontinuous"]

        # --- Graphique : 3 tensions de phase, tension de charge, courant ---
        n_repeat = 2
        period_s = sim["t_hist"][-1] + (sim["t_hist"][1] - sim["t_hist"][0])
        t_plot = np.concatenate([sim["t_hist"] + k * period_s for k in range(n_repeat)])
        va_plot = np.tile(sim["va_hist"], n_repeat)
        vb_plot = np.tile(sim["vb_hist"], n_repeat)
        vc_plot = np.tile(sim["vc_hist"], n_repeat)
        vload_plot = np.tile(sim["vload_hist"], n_repeat)
        i_plot = np.tile(sim["i_hist"], n_repeat)

        plt.close("all")
        fig, axes = plt.subplots(3, 1, figsize=(10, 9.5), sharex=True)
        fig.patch.set_facecolor('#1a1a1a')
        for ax in axes:
            _style_dark_axes(ax)

        t_ms = t_plot * 1000
        axes[0].plot(t_ms, va_plot, color='#6366f1', linewidth=1.0, label='Va')
        axes[0].plot(t_ms, vb_plot, color='#22c55e', linewidth=1.0, label='Vb')
        axes[0].plot(t_ms, vc_plot, color='#f97316', linewidth=1.0, label='Vc')
        axes[0].set_title(f"{_MODE_NAMES[rectifier_mode]} — tensions de phase", color='#e5e5e5', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Tension (V)')
        axes[0].legend(facecolor='#141414', labelcolor='#e5e5e5', fontsize=8)

        axes[1].plot(t_ms, vload_plot, color='#f97316', linewidth=1.2)
        axes[1].set_title('Tension de charge reconstruite', color='#e5e5e5', fontsize=12, fontweight='bold')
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

        regime_str = "DISCONTINUE (DCM)" if sim["is_discontinuous"] else "CONTINUE (CCM)"
        lines.append(f"Regime de conduction (determine par simulation) : {regime_str}")
        lines.append(f"Angle de conduction mesure (sur 360°) : {sim['conduction_angle_deg']:.2f}°")
        if load_type == "R":
            lines.append(
                "  NOTE : contrairement au redresseur PD2 monophase (ou une charge R pure n'a pas de "
                "notion classique de conduction discontinue), le PD3 triphase A REELLEMENT un regime "
                "discontinu pour une charge R pure -- verifie par simulation, ne pas supposer un "
                "comportement identique a PD2 par simple analogie."
            )

        lines.append(f"\nVmoy (simulation, regime etabli) : {sim['vC_avg']:.4f} V")
        if formula_applies:
            err_pct = abs(sim["vC_avg"] - vmoy_formula) / abs(vmoy_formula) * 100 if vmoy_formula else 0.0
            lines.append(
                f"Vmoy (formule fermee {formula_name}) : {vmoy_formula:.4f} V "
                f"(ecart {err_pct:.3f}%, confiance {confiance})"
            )
        else:
            lines.append(
                f"PAS de forme fermee simple pour ce regime (conduction discontinue -- equation "
                f"transcendante, aucune solution analytique simple). La formule candidate "
                f"{formula_name}={vmoy_formula:.4f} V NE S'APPLIQUE PAS ici (valable uniquement en "
                f"conduction continue) -- valeur de simulation seule a retenir."
            )

        lines.append(f"\nOndulation tension de charge (crete a crete) : {sim['delta_vC']:.4f} V")
        lines.append(f"Courant de charge moyen : {sim['i_avg']:.4f} A")
        lines.append(f"Courant de charge efficace (RMS) : {sim['i_rms']:.4f} A")

        lines.append("\nCOURANT PAR INTERRUPTEUR (diode/thyristor), symetrie verifiee par simulation :")
        lines.append(f"{'Interrupteur':<16}{'I_moy (A)':<14}{'I_rms (A)':<14}{'Conduction (%)':<16}")
        for dev_name, dev in sim["device_currents"].items():
            lines.append(f"{dev_name:<16}{dev['i_avg']:<14.4f}{dev['i_rms']:<14.4f}{dev['conduction_frac_pct']:<16.2f}")

        lines.append(
            "\nHORS SCOPE (non couvert par cette version) : P3 (montage simple alternance triphase), "
            "empietement/commutation (inductance de source Ls supposee nulle, source ideale), pont "
            "mixte triphase, harmoniques cote reseau/facteur de puissance."
        )
        lines.append("\nGRAPH_GENERATED — Tensions de phase, tension de charge et courant de charge affiches.")

        return "\n".join(lines)

    except Exception as e:
        return f"ERREUR analyse redresseur triphase : {e}."
