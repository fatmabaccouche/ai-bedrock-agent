import io
import base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field
from langchain_core.tools import tool
import app.tools.core.python_tool as pt
from app.tools.electronics.power_converters.smps_engine import DEFAULT_RIPPLE_TARGET
from app.tools.electronics.power_converters.bridge_engine import (
    VALID_TOPOLOGIES,
    compute_formulas,
    simulate_converged,
    suggest_inductance,
    duty_cycle_from_vs_target,
)

_TOPOLOGY_NAMES = {
    "push_pull": "Push-Pull (primaire a point milieu)",
    "demi_pont": "Demi-pont (2 interrupteurs)",
    "pont_complet": "Pont complet (4 interrupteurs en H)",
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


class SmpsBridgeDesignerInput(BaseModel):
    topology: str = Field(
        description="'push_pull' (primaire a point milieu), 'demi_pont' (2 interrupteurs) "
        "ou 'pont_complet' (4 interrupteurs en H). Commande symetrique D<0.5 par "
        "interrupteur, dead-time entre chaque impulsion (pas de chevauchement)."
    )
    ve_v: float = Field(description="Tension d'entree Ve (V)")
    vs_target_v: float = Field(
        default=0.0,
        description="Tension de sortie visee (V), optionnel -- si fourni (et duty_cycle "
        "non fourni), calcule le rapport cyclique D necessaire."
    )
    duty_cycle: float = Field(
        default=0.0,
        description="Rapport cyclique D par interrupteur (0 a 0.5, exclus). Prioritaire "
        "sur vs_target_v si les deux sont fournis. D>=0.5 physiquement impossible avec "
        "ce schema de commande (chevauchement des impulsions) -- rejete explicitement."
    )
    turns_ratio: float = Field(description="Rapport de transformation n = Ns/Np")
    switching_freq_hz: float = Field(description="Frequence de decoupage (Hz), par interrupteur")
    output_inductance_h: float = Field(
        default=0.0,
        description="Inductance du filtre de sortie L (H). Si non fournie (0.0), une "
        "valeur est suggeree automatiquement pour une ondulation cible d'environ 20%."
    )
    capacitance_f: float = Field(description="Condensateur de sortie C (F)")
    resistance_ohm: float = Field(description="Resistance de charge R (ohms)")


@tool(args_schema=SmpsBridgeDesignerInput)
def smps_bridge_designer(
    topology: str,
    ve_v: float,
    turns_ratio: float,
    switching_freq_hz: float,
    capacitance_f: float,
    resistance_ohm: float,
    vs_target_v: float = 0.0,
    duty_cycle: float = 0.0,
    output_inductance_h: float = 0.0,
) -> str:
    """
    Dimensionne et analyse une alimentation a decoupage isolee a
    transformateur excite des 2 cotes : 'push_pull' (primaire a point
    milieu, excursion primaire +-Ve), 'demi_pont' (2 interrupteurs,
    excursion primaire +-Ve/2), ou 'pont_complet' (4 interrupteurs en H,
    excursion primaire +-Ve). Cote sortie, les 3 topologies partagent
    exactement le mecanisme du buck (redressement + filtre LC, deja
    valide dans smps_isolated_designer/Forward) -- MAIS la frequence de
    ondulation vue par le filtre est DOUBLEE (2 impulsions par periode de
    commutation primaire, verifie par simulation). Calcule D (depuis
    vs_target_v si non fourni), Vs moyen, ondulations, mode CCM/DCM, trace
    l'allure temporelle. Toutes les grandeurs verifiees par simulation en
    plus de la formule fermee (confiance MOYENNE, deduites par analogie
    structurelle, pas encore verifiees dans ce contexte avant cette
    version). D doit rester STRICTEMENT inferieur a 0.5 par interrupteur
    (chevauchement physiquement impossible sinon -- rejete explicitement).
    LIMITES CONNUES non modelisees : desequilibre de flux (push-pull,
    transformateur suppose ideal et symetrique), temps mort/anti-
    chevauchement (demi-pont, pont complet, commutation instantanee
    supposee), inductance de fuite/snubbers. Charge resistive uniquement.
    Utiliser pour toute demande de dimensionnement/analyse d'alimentation
    push-pull, demi-pont ou pont complet -- jamais smps_isolated_designer
    (flyback/forward, excitation primaire simple ON/OFF) pour ces 3
    topologies-la.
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
    if not (0.0 < duty_cycle < 0.5) and vs_target_v <= 0:
        return (
            "ERREUR DE FORMAT : fournis soit duty_cycle (entre 0 et 0.5, exclus), soit "
            "vs_target_v (>0) pour que le rapport cyclique soit calcule."
        )

    try:
        if 0.0 < duty_cycle < 0.5:
            d_used = duty_cycle
            d_source = "fourni directement"
        elif duty_cycle >= 0.5:
            return (
                f"ERREUR : duty_cycle={duty_cycle} n'est pas realisable pour '{topology}' -- "
                f"D doit rester STRICTEMENT inferieur a 0.5 par interrupteur (au-dela, les "
                f"impulsions des 2 interrupteurs se chevaucheraient, physiquement impossible "
                f"avec ce schema de commande symetrique). Fournis un duty_cycle < 0.5."
            )
        else:
            d_used = duty_cycle_from_vs_target(topology, ve_v, vs_target_v, turns_ratio)
            d_source = f"calcule a partir de vs_target_v={vs_target_v} V"
    except ValueError as e:
        return f"ERREUR DE FORMAT : {e}"

    try:
        l_suggested = None
        if output_inductance_h <= 0:
            l_suggested = suggest_inductance(topology, ve_v, d_used, switching_freq_hz, resistance_ohm, turns_ratio)
            l_used = l_suggested
        else:
            l_used = output_inductance_h

        f_formulas = compute_formulas(topology, ve_v, d_used, switching_freq_hz, l_used, resistance_ohm, turns_ratio, capacitance_f)
        sim = simulate_converged(topology, ve_v, d_used, switching_freq_hz, l_used, resistance_ohm, turns_ratio, capacitance_f)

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
        axes[0].plot(t_ms, sim["iL_hist"], color='#6366f1', linewidth=1.5)
        axes[0].set_title(
            f'{_TOPOLOGY_NAMES[topology]} — courant (regime etabli)',
            color='#e5e5e5', fontsize=12, fontweight='bold'
        )
        axes[0].set_xlabel('Temps (ms)')
        axes[0].set_ylabel('IL (A)')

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
        formule_vs_txt = "2*n*Ve*D" if topology in ("push_pull", "pont_complet") else "n*Ve*D"
        lines = [
            f"{_TOPOLOGY_NAMES[topology]} — n = Ns/Np = {turns_ratio}\n",
            f"Rapport cyclique D = {d_used:.4f} par interrupteur ({d_source})",
            f"Contrainte D < 0.5 : RESPECTEE (D={d_used:.4f}).",
            f"Frequence effective vue par le filtre de sortie : {2*switching_freq_hz:.1f} Hz "
            f"(doublee -- 2 impulsions par periode de commutation primaire, verifie par simulation).\n",
        ]
        lines.append(
            f"Vs moyen (formule {formule_vs_txt}, confiance moyenne) = {vs_theo:.4f} V\n"
            f"Vs moyen (simulation, verification) = {vs_sim:.4f} V (ecart {vs_err_pct:.2f}%)\n"
        )

        if l_suggested is not None:
            lines.append(
                f"L (filtre de sortie) non fournie : valeur suggeree = {l_used*1e6:.2f} uH "
                f"(ondulation cible ~{DEFAULT_RIPPLE_TARGET*100:.0f}% du courant moyen -- "
                f"valeur indicative de depart, pas une garantie de fonctionnement optimal).\n"
            )
        else:
            lines.append(f"L (filtre de sortie) utilisee = {l_used*1e6:.2f} uH (fournie par l'utilisateur)\n")

        lines.append(
            f"ONDULATION COURANT D'INDUCTANCE (delta_iL) :\n"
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
        lines.append(
            f"\nMODE DE CONDUCTION : {mode_str}\n"
            f"  L utilisee = {l_used*1e6:.2f} uH, L critique = {l_crit*1e6:.2f} uH "
            f"(limite trouvee via le meme moteur de simulation buck deja valide)"
        )
        if near_boundary:
            lines.append(
                "  ATTENTION : proche de la limite CCM/DCM (moins de 15% d'ecart) -- une "
                "petite variation de charge ou de composants peut faire basculer le mode "
                "de conduction."
            )
        if ccm and dcm_detected_by_sim:
            lines.append(
                "  ATTENTION : la formule predit CCM mais la simulation detecte un courant "
                "nul par moments (DCM reel) -- se fier a la simulation."
            )

        lines.append(
            "\nLIMITES CONNUES NON MODELISEES :\n"
            + ("  - Desequilibre de flux (push-pull) : transformateur suppose IDEAL et "
               "parfaitement symetrique -- un desequilibre reel des volts-secondes entre les "
               "2 moities causerait un risque de saturation du noyau, non modelise ici.\n"
               if topology == "push_pull" else
               "  - Temps mort/anti-chevauchement : commutation IDEALE instantanee supposee "
               "(necessaire en pratique pour eviter un court-circuit direct de Ve), non "
               "modelise ici.\n")
            + "  - Inductance de fuite, snubbers : non modelises (meme limite que le flyback)."
        )

        lines.append("\nGRAPH_GENERATED — Allure temporelle en regime etabli affichee.")

        return "\n".join(lines)

    except Exception as e:
        return f"ERREUR dimensionnement alimentation pont/push-pull : {e}."
