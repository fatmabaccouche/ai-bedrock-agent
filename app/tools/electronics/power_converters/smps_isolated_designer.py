import io
import base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field
from langchain_core.tools import tool
import app.tools.core.python_tool as pt
from app.tools.electronics.power_converters.smps_engine import (
    VALID_TOPOLOGIES,
    DEFAULT_RIPPLE_TARGET,
    simulate_flyback_converged,
    simulate_forward_converged,
    compute_formulas_flyback,
    compute_formulas_forward,
    suggest_lm_flyback,
    suggest_l_forward,
    duty_cycle_from_vs_target,
)

_TOPOLOGY_NAMES = {
    "flyback": "Flyback (buck-boost isole)",
    "forward": "Forward (buck isole)",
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


class SmpsIsolatedDesignerInput(BaseModel):
    topology: str = Field(
        description="Topologie isolee : 'flyback' (buck-boost isole, stockage puis "
        "restitution d'energie) ou 'forward' (buck isole, transfert direct pendant "
        "la conduction)."
    )
    ve_v: float = Field(description="Tension d'entree Ve (V)")
    vs_target_v: float = Field(
        default=0.0,
        description="Tension de sortie visee (V), optionnel -- si fourni (et "
        "duty_cycle non fourni), calcule le rapport cyclique D necessaire."
    )
    duty_cycle: float = Field(
        default=0.0,
        description="Rapport cyclique D (0 a 1), optionnel si vs_target_v est fourni. "
        "Prioritaire sur vs_target_v si les deux sont fournis. Pour 'forward', doit "
        "rester < 0.5 (contrainte physique dure, enroulement de demagnetisation Nr=Np)."
    )
    turns_ratio: float = Field(
        description="Rapport de transformation n = Ns/Np (secondaire/primaire). "
        "Obligatoire -- pas de calcul automatique dans cette version."
    )
    switching_freq_hz: float = Field(description="Frequence de decoupage (Hz)")
    magnetizing_inductance_h: float = Field(
        default=0.0,
        description="Inductance magnetisante ramenee au primaire Lm (H) -- pertinent "
        "pour 'flyback' uniquement. Si non fournie (0.0), une valeur est suggeree "
        "automatiquement pour une ondulation cible d'environ 20% du courant "
        "magnetisant moyen."
    )
    output_inductance_h: float = Field(
        default=0.0,
        description="Inductance du filtre de sortie L (H) -- pertinent pour 'forward' "
        "uniquement. Si non fournie (0.0), une valeur est suggeree automatiquement "
        "pour une ondulation cible d'environ 20% du courant de sortie moyen."
    )
    capacitance_f: float = Field(description="Condensateur de sortie C (F)")
    resistance_ohm: float = Field(description="Resistance de charge R (ohms)")


@tool(args_schema=SmpsIsolatedDesignerInput)
def smps_isolated_designer(
    topology: str,
    ve_v: float,
    turns_ratio: float,
    switching_freq_hz: float,
    capacitance_f: float,
    resistance_ohm: float,
    vs_target_v: float = 0.0,
    duty_cycle: float = 0.0,
    magnetizing_inductance_h: float = 0.0,
    output_inductance_h: float = 0.0,
) -> str:
    """
    Dimensionne et analyse une alimentation a decoupage ISOLEE par
    transformateur : 'flyback' (buck-boost isole -- stockage d'energie dans
    l'inductance magnetisante puis restitution au secondaire) ou 'forward'
    (buck isole -- transfert direct pendant la conduction, filtre LC en
    sortie, enroulement de demagnetisation Nr=Np). Calcule le rapport
    cyclique D (depuis vs_target_v si non fourni), la tension de sortie
    moyenne, les ondulations de courant et de tension, le mode de conduction
    (continu/discontinu), et trace l'allure temporelle en regime etabli.
    Toutes les grandeurs sont verifiees par simulation temporelle en plus de
    la formule fermee. Pour 'forward', D doit rester STRICTEMENT inferieur a
    0.5 (contrainte physique dure liee a l'enroulement de demagnetisation
    Nr=Np -- rejete explicitement sinon, jamais calcule silencieusement).
    Limite du modele 'flyback' : transformateur ideal, inductance de fuite
    NON modelisee (pas de pic de tension au blocage, pas de snubber requis
    dans ce modele -- a considerer separement en conception reelle). Charge
    resistive uniquement (pas de mode RLE, ces topologies sont typiquement
    des alimentations, pas des variateurs moteur). Utiliser pour toute
    demande de dimensionnement/analyse d'alimentation a decoupage isolee
    (flyback, forward) -- jamais chopper_designer qui couvre les hacheurs
    NON isoles (buck/boost/buck-boost directs).
    """
    if topology not in VALID_TOPOLOGIES:
        return f"ERREUR DE FORMAT : topology doit etre parmi {VALID_TOPOLOGIES}."
    if ve_v <= 0:
        return "ERREUR DE FORMAT : ve_v doit etre strictement positive."
    if turns_ratio <= 0:
        return "ERREUR DE FORMAT : turns_ratio doit etre strictement positif."
    if switching_freq_hz <= 0:
        return "ERREUR DE FORMAT : switching_freq_hz doit etre strictement positive."
    if capacitance_f <= 0:
        return "ERREUR DE FORMAT : capacitance_f doit etre strictement positive."
    if resistance_ohm <= 0:
        return "ERREUR DE FORMAT : resistance_ohm doit etre strictement positive."
    if not (0.0 < duty_cycle < 1.0) and vs_target_v <= 0:
        return (
            "ERREUR DE FORMAT : fournis soit duty_cycle (entre 0 et 1, exclus), soit "
            "vs_target_v (>0) pour que le rapport cyclique soit calcule."
        )

    try:
        if 0.0 < duty_cycle < 1.0:
            d_used = duty_cycle
            d_source = "fourni directement"
        else:
            d_used = duty_cycle_from_vs_target(topology, ve_v, vs_target_v, turns_ratio)
            d_source = f"calcule a partir de vs_target_v={vs_target_v} V"
    except ValueError as e:
        return f"ERREUR DE FORMAT : {e}"

    if topology == "forward" and d_used >= 0.5:
        return (
            f"ERREUR : D={d_used:.4f} n'est pas realisable pour 'forward' avec un "
            f"enroulement de demagnetisation Nr=Np (cas standard traite ici). Le flux "
            f"du transformateur ne peut se reinitialiser completement dans le temps "
            f"imparti que si D < 0.5 -- contrainte physique dure, pas juste un "
            f"avertissement. Reduis vs_target_v/ve_v/turns_ratio pour obtenir D < 0.5, "
            f"ou fournis un duty_cycle plus faible directement."
        )

    try:
        if topology == "flyback":
            l_suggested = None
            if magnetizing_inductance_h <= 0:
                l_suggested = suggest_lm_flyback(ve_v, d_used, switching_freq_hz, resistance_ohm, turns_ratio)
                l_used = l_suggested
            else:
                l_used = magnetizing_inductance_h

            f_formulas = compute_formulas_flyback(ve_v, d_used, switching_freq_hz, l_used, resistance_ohm, turns_ratio, capacitance_f)
            sim = simulate_flyback_converged(ve_v, d_used, switching_freq_hz, l_used, resistance_ohm, turns_ratio, capacitance_f)
            l_label = "Lm (magnetisante, ramenee au primaire)"
        else:
            l_suggested = None
            if output_inductance_h <= 0:
                l_suggested = suggest_l_forward(ve_v, d_used, switching_freq_hz, resistance_ohm, turns_ratio)
                l_used = l_suggested
            else:
                l_used = output_inductance_h

            f_formulas = compute_formulas_forward(ve_v, d_used, switching_freq_hz, l_used, resistance_ohm, turns_ratio, capacitance_f)
            sim = simulate_forward_converged(ve_v, d_used, switching_freq_hz, l_used, resistance_ohm, turns_ratio, capacitance_f)
            l_label = "L (filtre de sortie)"

        vs_theo = f_formulas["vs"]
        vs_sim = sim["vC_avg"]
        vs_err_pct = abs(vs_sim - vs_theo) / vs_theo * 100 if vs_theo else 0.0

        diL_theo = f_formulas["delta_iL"]
        diL_sim = sim["delta_iL"]
        diL_err_pct = abs(diL_sim - diL_theo) / diL_theo * 100 if diL_theo else 0.0

        dvs_theo = f_formulas["delta_vs"]
        dvs_sim = sim["delta_vC"]
        dvs_err_pct = abs(dvs_sim - dvs_theo) / dvs_theo * 100 if dvs_theo else 0.0

        l_crit = f_formulas["l_crit"]
        ccm = l_used >= l_crit
        near_boundary = abs(l_used - l_crit) / l_crit < 0.15
        dcm_detected_by_sim = sim["is_discontinuous"]

        # --- Graphique ---
        plt.close("all")
        fig, axes = plt.subplots(2, 1, figsize=(10, 7.5))
        fig.patch.set_facecolor('#1a1a1a')
        for ax in axes:
            _style_dark_axes(ax)

        t_ms = sim["t_hist"] * 1000
        cur_label = "Imag (A, ramene au primaire)" if topology == "flyback" else "IL (A)"
        axes[0].plot(t_ms, sim["iL_hist"], color='#6366f1', linewidth=1.5)
        axes[0].set_title(
            f'{_TOPOLOGY_NAMES[topology]} — courant (regime etabli)',
            color='#e5e5e5', fontsize=12, fontweight='bold'
        )
        axes[0].set_xlabel('Temps (ms)')
        axes[0].set_ylabel(cur_label)

        axes[1].plot(t_ms, sim["vC_hist"], color='#f97316', linewidth=1.5)
        axes[1].set_title('Tension de sortie Vs', color='#e5e5e5', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Temps (ms)')
        axes[1].set_ylabel('Vs (V)')

        plt.tight_layout(pad=2.0)
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
        plt.close("all")
        pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

        # --- Texte de sortie ---
        lines = [
            f"{_TOPOLOGY_NAMES[topology]} — n = Ns/Np = {turns_ratio}\n",
            f"Rapport cyclique D = {d_used:.4f} ({d_source})",
        ]
        if topology == "forward":
            lines.append(f"Contrainte D < 0.5 (enroulement de demagnetisation Nr=Np) : RESPECTEE (D={d_used:.4f}).")
        lines.append(
            f"Vs moyen (formule) = {vs_theo:.4f} V\n"
            f"Vs moyen (simulation, verification) = {vs_sim:.4f} V (ecart {vs_err_pct:.2f}%)\n"
        )

        if l_suggested is not None:
            lines.append(
                f"{l_label} non fournie : valeur suggeree = {l_used*1e6:.2f} uH (ondulation "
                f"cible ~{DEFAULT_RIPPLE_TARGET*100:.0f}% du courant moyen -- valeur indicative "
                f"de depart, pas une garantie de fonctionnement optimal).\n"
            )
        else:
            lines.append(f"{l_label} utilisee = {l_used*1e6:.2f} uH (fournie par l'utilisateur)\n")

        cur_name = "magnetisant (Imag, ramene au primaire)" if topology == "flyback" else "d'inductance (IL)"
        lines.append(
            f"ONDULATION COURANT {cur_name.upper()} (delta_iL) :\n"
            f"  Formule fermee : {diL_theo:.5f} A\n"
            f"  Simulation (verification numerique) : {diL_sim:.5f} A\n"
            f"  Ecart formule/simulation : {diL_err_pct:.2f}%\n"
        )
        lines.append(
            f"ONDULATION TENSION DE SORTIE (delta_Vs) :\n"
            f"  Formule fermee : {dvs_theo:.5f} V\n"
            f"  Simulation (verification numerique) : {dvs_sim:.5f} V\n"
            f"  Ecart formule/simulation : {dvs_err_pct:.2f}%"
        )

        mode_str = "CONTINU (CCM)" if ccm and not dcm_detected_by_sim else "DISCONTINU (DCM)"
        crit_label = "Lm critique" if topology == "flyback" else "L critique"
        lines.append(
            f"\nMODE DE CONDUCTION : {mode_str}\n"
            f"  {l_label} = {l_used*1e6:.2f} uH, {crit_label} = {l_crit*1e6:.2f} uH"
        )
        if near_boundary:
            lines.append(
                "  ATTENTION : proche de la limite CCM/DCM (moins de 15% d'ecart) -- une "
                "petite variation de charge ou de composants peut faire basculer le mode "
                "de conduction. La formule Vs (qui suppose CCM) devient de moins en moins "
                "fiable a l'approche de cette limite."
            )
        if ccm and dcm_detected_by_sim:
            lines.append(
                "  ATTENTION : la formule predit CCM mais la simulation detecte un courant "
                "nul par moments (DCM reel) -- se fier a la simulation, PAS a la formule Vs "
                "(qui suppose CCM et devient fausse en DCM)."
            )

        if topology == "flyback":
            lines.append(
                "\nLIMITE DU MODELE : transformateur suppose IDEAL -- inductance de fuite "
                "et pic de tension au blocage NON modelises. En conception reelle, un "
                "snubber RCD ou un clamp actif est generalement necessaire pour proteger "
                "l'interrupteur ; non couvert par cette version de l'outil."
            )

        lines.append("\nGRAPH_GENERATED — Allure temporelle en regime etabli affichee.")

        return "\n".join(lines)

    except Exception as e:
        return f"ERREUR dimensionnement alimentation isolee : {e}."
