import io
import base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field
from langchain_core.tools import tool
import app.tools.core.python_tool as pt


def _fspl_db(distance_km: float, frequency_mhz: float) -> float:
    """Free Space Path Loss (dB), formule standard : d en km, f en MHz."""
    return 20 * np.log10(distance_km) + 20 * np.log10(frequency_mhz) + 32.44


class RfLinkBudgetInput(BaseModel):
    tx_power_dbm: float = Field(description="Puissance d'emission en dBm")
    tx_gain_dbi: float = Field(description="Gain de l'antenne d'emission en dBi")
    rx_gain_dbi: float = Field(description="Gain de l'antenne de reception en dBi")
    frequency_mhz: float = Field(description="Frequence porteuse en MHz")
    distance_km: float = Field(description="Distance de la liaison en km")
    rx_sensitivity_dbm: float = Field(
        description="Sensibilite du recepteur en dBm (niveau minimal pour demoduler correctement)"
    )
    other_losses_db: float = Field(
        default=0.0,
        description="Pertes additionnelles en dB (cables, connecteurs, marge de fading), defaut 0"
    )


@tool(args_schema=RfLinkBudgetInput)
def rf_link_budget(
    tx_power_dbm: float,
    tx_gain_dbi: float,
    rx_gain_dbi: float,
    frequency_mhz: float,
    distance_km: float,
    rx_sensitivity_dbm: float,
    other_losses_db: float = 0.0,
) -> str:
    """
    Calcule le bilan de puissance complet d'une liaison radio (link budget) :
    puissance emise, pertes de propagation en espace libre (FSPL), gains
    d'antennes, pertes additionnelles, puissance recue, et marge par rapport
    a la sensibilite du recepteur. Trace la puissance recue en fonction de la
    distance avec le seuil de sensibilite. Utiliser pour toute demande de
    calcul de bilan de liaison RF ou de portee radio.
    """
    if distance_km <= 0:
        return "ERREUR DE FORMAT : distance_km doit etre strictement positive."

    if frequency_mhz <= 0:
        return "ERREUR DE FORMAT : frequency_mhz doit etre strictement positive."

    try:
        fspl = _fspl_db(distance_km, frequency_mhz)

        rx_power = (
            tx_power_dbm + tx_gain_dbi + rx_gain_dbi
            - fspl - other_losses_db
        )
        margin = rx_power - rx_sensitivity_dbm
        conforme = margin >= 0
        verdict = "LIAISON VIABLE" if conforme else "LIAISON NON VIABLE"

        # Graphique : puissance recue vs distance
        plt.close("all")
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor('#1a1a1a')
        ax.set_facecolor('#141414')

        distances = np.logspace(
            np.log10(max(distance_km / 20, 0.01)), np.log10(distance_km * 5), 300
        )
        rx_powers = (
            tx_power_dbm + tx_gain_dbi + rx_gain_dbi
            - _fspl_db(distances, frequency_mhz) - other_losses_db
        )

        ax.plot(distances, rx_powers, color='#6366f1', linewidth=2, label='Puissance recue')
        ax.axhline(
            y=rx_sensitivity_dbm, color='#f97316', linestyle='--',
            linewidth=1.5, label=f'Sensibilite RX = {rx_sensitivity_dbm} dBm'
        )
        color_point = '#22c55e' if conforme else '#ef4444'
        ax.scatter(
            [distance_km], [rx_power], color=color_point, s=150, zorder=5,
            label=f'Point de calcul : {rx_power:.1f} dBm @ {distance_km} km'
        )
        ax.axvline(x=distance_km, color=color_point, linestyle=':', linewidth=1, alpha=0.6)

        ax.set_xscale('log')
        ax.set_title(
            f'Bilan de liaison RF — {frequency_mhz} MHz — {verdict}',
            color=color_point, fontsize=13, fontweight='bold'
        )
        ax.set_xlabel('Distance (km)', color='#a3a3a3')
        ax.set_ylabel('Puissance recue (dBm)', color='#a3a3a3')
        ax.tick_params(colors='#a3a3a3')
        for spine in ax.spines.values():
            spine.set_color('#2a2a2a')
        ax.grid(True, color='#2a2a2a', linestyle='--', alpha=0.5, which='both')
        ax.legend(facecolor='#1a1a1a', edgecolor='#2a2a2a', labelcolor='#a3a3a3', fontsize=9)

        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
        plt.close("all")
        pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

        return (
            f"BILAN DE LIAISON RF — {frequency_mhz} MHz sur {distance_km} km\n\n"
            f"Puissance emise : {tx_power_dbm} dBm\n"
            f"Gain antenne TX : {tx_gain_dbi} dBi\n"
            f"Gain antenne RX : {rx_gain_dbi} dBi\n"
            f"Pertes de propagation (FSPL) : {fspl:.2f} dB\n"
            f"Pertes additionnelles : {other_losses_db} dB\n\n"
            f"Puissance recue : {rx_power:.2f} dBm\n"
            f"Sensibilite recepteur : {rx_sensitivity_dbm} dBm\n"
            f"Marge de liaison : {margin:.2f} dB\n\n"
            f"VERDICT : {verdict}\n\n"
            f"GRAPH_GENERATED — Puissance recue vs distance affichee."
        )

    except Exception as e:
        return f"ERREUR bilan de liaison : {e}."
