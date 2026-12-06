import io
import base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field
from langchain_core.tools import tool
import app.tools.core.python_tool as pt
from app.tools.electronics.power_converters.chopper_engine import (
    VALID_TOPOLOGIES,
    VALID_LOAD_TYPES,
    DEFAULT_RIPPLE_TARGET,
    simulate_chopper,
    compute_formulas,
    suggest_inductance,
    alpha_from_vs_target,
)

_TOPOLOGY_NAMES = {
    "buck": "Hacheur serie (buck)",
    "boost": "Hacheur parallele (boost)",
    "buck_boost": "Hacheur a stockage inductif (buck-boost)",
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


class ChopperDesignerInput(BaseModel):
    topology: str = Field(
        description="Topologie du hacheur : 'buck' (serie), 'boost' (parallele), "
        "'buck_boost' (a stockage inductif). Versions reversibles/4 quadrants non "
        "couvertes (hors scope)."
    )
    load_type: str = Field(
        description="Modele de charge : 'RLE' (charge inductive type moteur a courant "
        "continu -- R, L, force contre-electromotrice E ; ondulation pertinente = "
        "courant dans L) ou 'R_LC_filtre' (charge resistive R avec filtre LC de sortie "
        "-- ondulations de courant ET de tension de sortie)."
    )
    ve_v: float = Field(description="Tension d'entree Ve (V)")
    vs_target_v: float = Field(
        default=0.0,
        description="Tension de sortie visee (V), optionnel -- si fourni (et alpha non "
        "fourni), calcule le rapport cyclique necessaire."
    )
    alpha: float = Field(
        default=0.0,
        description="Rapport cyclique (0 a 1), optionnel si vs_target_v est fourni. "
        "Prioritaire sur vs_target_v si les deux sont fournis."
    )
    switching_freq_hz: float = Field(description="Frequence de decoupage (Hz)")
    inductance_h: float = Field(
        default=0.0,
        description="Valeur de l'inductance L (H). Si non fournie (0.0), une valeur est "
        "suggeree automatiquement pour une ondulation cible d'environ 20% du courant "
        "moyen dans L."
    )
    capacitance_f: float = Field(
        default=0.0,
        description="Valeur du condensateur de sortie C (F) -- requis si "
        "load_type='R_LC_filtre', ignore pour 'RLE'."
    )
    resistance_ohm: float = Field(
        description="Resistance R (ohms) -- resistance de charge pour R_LC_filtre, "
        "resistance d'induit pour RLE."
    )
    fem_e_v: float = Field(
        default=0.0,
        description="Force contre-electromotrice E (V) de la charge -- uniquement "
        "pertinent pour load_type='RLE' (moteur a courant continu)."
    )


@tool(args_schema=ChopperDesignerInput)
def chopper_designer(
    topology: str,
    load_type: str,
    ve_v: float,
    switching_freq_hz: float,
    resistance_ohm: float,
    vs_target_v: float = 0.0,
    alpha: float = 0.0,
    inductance_h: float = 0.0,
    capacitance_f: float = 0.0,
    fem_e_v: float = 0.0,
) -> str:
    """
    Dimensionne et analyse un hacheur non-reversible (buck/boost/buck-boost) :
    calcule le rapport cyclique (a partir de vs_target_v si alpha n'est pas
    donne), la tension de sortie moyenne, les ondulations de courant
    d'inductance (et de tension de sortie si load_type='R_LC_filtre'), le
    mode de conduction (continu/discontinu, compare a l'inductance critique),
    et trace l'allure temporelle en regime etabli. Toutes les grandeurs sont
    calculees par formule fermee ET par simulation temporelle (integration
    des equations d'etat), avec l'ecart rapporte explicitement -- la
    simulation fait foi en cas de divergence. Deux modeles de charge :
    'RLE' (moteur a courant continu, ondulation de courant uniquement) et
    'R_LC_filtre' (charge resistive + filtre LC, ondulations de courant ET
    de tension). Versions reversibles/4 quadrants NON couvertes (hors scope
    explicite). Utiliser pour toute demande de dimensionnement ou d'analyse
    de hacheur/convertisseur DC-DC non isole non-reversible.
    """
    if topology not in VALID_TOPOLOGIES:
        return f"ERREUR DE FORMAT : topology doit etre parmi {VALID_TOPOLOGIES}."
    if load_type not in VALID_LOAD_TYPES:
        return f"ERREUR DE FORMAT : load_type doit etre parmi {VALID_LOAD_TYPES}."
    if ve_v <= 0:
        return "ERREUR DE FORMAT : ve_v doit etre strictement positive."
    if switching_freq_hz <= 0:
        return "ERREUR DE FORMAT : switching_freq_hz doit etre strictement positive."
    if resistance_ohm <= 0:
        return "ERREUR DE FORMAT : resistance_ohm doit etre strictement positive."
    if load_type == "R_LC_filtre" and capacitance_f <= 0:
        return "ERREUR DE FORMAT : capacitance_f doit etre strictement positive pour load_type='R_LC_filtre'."
    if not (0.0 < alpha < 1.0) and vs_target_v <= 0:
        return (
            "ERREUR DE FORMAT : fournis soit alpha (entre 0 et 1, exclus), soit "
            "vs_target_v (>0) pour que le rapport cyclique soit calcule."
        )

    try:
        if 0.0 < alpha < 1.0:
            alpha_used = alpha
            alpha_source = "fourni directement"
        else:
            alpha_used = alpha_from_vs_target(topology, ve_v, vs_target_v)
            alpha_source = f"calcule a partir de vs_target_v={vs_target_v} V"
    except ValueError as e:
        return f"ERREUR DE FORMAT : {e}"

    try:
        l_suggested = None
        if inductance_h <= 0:
            l_suggested = suggest_inductance(
                topology, load_type, ve_v, alpha_used, switching_freq_hz,
                resistance_ohm, fem_e_v,
            )
            l_used = l_suggested
        else:
            l_used = inductance_h

        f_formulas = compute_formulas(
            topology, load_type, ve_v, alpha_used, switching_freq_hz, l_used,
            resistance_ohm, capacitance_f if load_type == "R_LC_filtre" else None,
        )
        sim = simulate_chopper(
            topology, load_type, ve_v, alpha_used, switching_freq_hz, l_used,
            resistance_ohm, e=fem_e_v,
            c=capacitance_f if load_type == "R_LC_filtre" else None,
        )

        vs_theo = f_formulas["vs"]
        vs_sim = sim["vC_avg"] if load_type == "R_LC_filtre" else (
            resistance_ohm * sim["iL_avg"] + fem_e_v
        )
        vs_err_pct = abs(vs_sim - vs_theo) / vs_theo * 100 if vs_theo else 0.0

        diL_theo = f_formulas["delta_iL"]
        diL_sim = sim["delta_iL"]
        diL_err_pct = abs(diL_sim - diL_theo) / diL_theo * 100 if diL_theo else 0.0

        l_crit = f_formulas["l_crit"]
        ccm = l_used >= l_crit
        near_boundary = abs(l_used - l_crit) / l_crit < 0.15
        dcm_detected_by_sim = sim["is_discontinuous"]

        # --- Graphique : allure temporelle en regime etabli ---
        plt.close("all")
        n_axes = 2 if load_type == "R_LC_filtre" else 1
        fig, axes = plt.subplots(n_axes, 1, figsize=(10, 5 if n_axes == 1 else 7.5))
        fig.patch.set_facecolor('#1a1a1a')
        if n_axes == 1:
            axes = [axes]
        for ax in axes:
            _style_dark_axes(ax)

        t_ms = sim["t_hist"] * 1000
        axes[0].plot(t_ms, sim["iL_hist"], color='#6366f1', linewidth=1.5)
        axes[0].set_title(
            f'{_TOPOLOGY_NAMES[topology]} — courant iL (regime etabli)',
            color='#e5e5e5', fontsize=12, fontweight='bold'
        )
        axes[0].set_xlabel('Temps (ms)')
        axes[0].set_ylabel('iL (A)')

        if load_type == "R_LC_filtre":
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
            f"{_TOPOLOGY_NAMES[topology]} — charge '{load_type}'\n",
            f"Rapport cyclique alpha = {alpha_used:.4f} ({alpha_source})",
        ]
        if topology == "buck_boost":
            lines.append(
                f"Vs moyen = {vs_theo:.4f} V en MAGNITUDE -- polarite INVERSEE par rapport "
                f"a Ve (caracteristique du hacheur a stockage inductif, a ne pas oublier "
                f"cote cablage/mesure)."
            )
        else:
            lines.append(f"Vs moyen (formule) = {vs_theo:.4f} V")
        lines.append(
            f"Vs moyen (simulation, verification) = {vs_sim:.4f} V (ecart {vs_err_pct:.2f}%)\n"
        )

        if l_suggested is not None:
            lines.append(
                f"L non fournie : valeur suggeree = {l_used*1e3:.4f} mH (ondulation cible "
                f"~{DEFAULT_RIPPLE_TARGET*100:.0f}% du courant moyen dans L -- valeur "
                f"indicative de depart, pas une garantie de fonctionnement optimal).\n"
            )
        else:
            lines.append(f"L utilisee = {l_used*1e3:.4f} mH (fournie par l'utilisateur)\n")

        lines.append(
            f"ONDULATION COURANT INDUCTANCE (delta_iL) :\n"
            f"  Formule fermee : {diL_theo:.5f} A\n"
            f"  Simulation (verification numerique) : {diL_sim:.5f} A\n"
            f"  Ecart formule/simulation : {diL_err_pct:.2f}%"
        )

        if load_type == "R_LC_filtre":
            dvs_theo = f_formulas["delta_vs"]
            dvs_sim = sim["delta_vC"]
            dvs_err_pct = abs(dvs_sim - dvs_theo) / dvs_theo * 100 if dvs_theo else 0.0
            formula_note = (
                "(formule standard buck)" if topology == "buck"
                else "(formule corrigee pour cette topologie -- voir note ci-dessous)"
            )
            lines.append(
                f"\nONDULATION TENSION DE SORTIE (delta_Vs) {formula_note} :\n"
                f"  Formule fermee : {dvs_theo:.5f} V\n"
                f"  Simulation (verification numerique) : {dvs_sim:.5f} V\n"
                f"  Ecart formule/simulation : {dvs_err_pct:.2f}%"
            )
            if topology != "buck":
                lines.append(
                    "  NOTE : la formule delta_Vs = delta_iL/(8*f*C) (usuelle pour le buck) "
                    "ne s'applique PAS ici -- verifie par simulation, elle donnait un ecart "
                    "de plusieurs centaines de % pour cette topologie. Formule utilisee a la "
                    "place : delta_Vs = (Vs/R)*alpha/(f*C), qui correspond au mecanisme reel "
                    "(le condensateur se decharge sur R seul pendant que la diode est bloquee)."
                )
        else:
            if topology in ("boost", "buck_boost"):
                lines.append(
                    "\nNOTE IMPORTANTE (load_type='RLE' sans condensateur, topologie "
                    f"{topology}) : le courant de charge est structurellement DISCONTINU "
                    "avec cette topologie sans filtrage (la diode isole la charge pendant "
                    "la fermeture de l'interrupteur -- courant nul durant cette phase, ce "
                    "n'est pas une erreur de simulation). En pratique, un moteur reel "
                    "necessiterait un filtrage supplementaire avec cette topologie pour un "
                    "fonctionnement lisse."
                )

        mode_str = "CONTINU (CCM)" if ccm and not dcm_detected_by_sim else "DISCONTINU (DCM)"
        lines.append(
            f"\nMODE DE CONDUCTION : {mode_str}\n"
            f"  L utilisee = {l_used*1e6:.2f} uH, L critique = {l_crit*1e6:.2f} uH"
        )
        if near_boundary:
            lines.append(
                "  ATTENTION : L est proche de la limite CCM/DCM (moins de 15% d'ecart) -- "
                "une petite variation de charge ou de composants peut faire basculer le mode "
                "de conduction."
            )
        if ccm and dcm_detected_by_sim:
            lines.append(
                "  ATTENTION : la formule predit CCM mais la simulation detecte un courant "
                "nul par moments (DCM reel) -- se fier a la simulation."
            )

        lines.append("\nGRAPH_GENERATED — Allure temporelle en regime etabli affichee.")

        return "\n".join(lines)

    except Exception as e:
        return f"ERREUR dimensionnement hacheur : {e}."
