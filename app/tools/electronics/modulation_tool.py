import io
import base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field
from langchain_core.tools import tool
import app.tools.core.python_tool as pt


def _simulate(mod_type: str, snr_db: float, num_bits: int, rng: np.random.Generator):
    """Simule une modulation numerique en bande de base sur canal AWGN.

    Retourne (ber, bits, symboles_recus_pour_constellation).

    IMPORTANT (bug corrige) : le bruit est calibre sur l'energie MOYENNE REELLE
    par bit (Eb) des symboles effectivement generes, mesuree empiriquement
    (np.mean sur le tableau de symboles avant bruit) -- PAS une constante Eb=1
    supposee identique pour toutes les modulations. BPSK/FSK ont bien Eb=1 par
    construction, mais QPSK (normalisation /sqrt(2)) et ASK (symboles {0,1})
    ont Eb=0.5 -- les traiter comme Eb=1 sous-estimait leur bruit de moitie
    (decalage artificiel de -3dB par rapport au SNR Eb/N0 demande). Calculer
    Eb empiriquement (plutot qu'ecrire "0.5" en dur) garantit que le calcul
    reste correct si la construction des symboles change plus tard. C'est la
    convention standard "energie moyenne par bit" utilisee pour comparer
    equitablement des modulations differentes a Eb/N0 egal -- avec ce fix,
    ASK/FSK restent normalement ~3dB moins bonnes que BPSK/QPSK a Eb/N0 egal,
    ce n'est pas une anomalie mais un resultat physique correct.
    """
    bits = rng.integers(0, 2, num_bits)
    snr_linear = 10 ** (snr_db / 10)

    if mod_type == "BPSK":
        symbols = 2 * bits - 1
        eb_actual = float(np.mean(symbols.astype(float) ** 2))  # 1 bit/symbole
        noise_std = np.sqrt(eb_actual / (2 * snr_linear))
        rx = symbols + rng.normal(0, noise_std, num_bits)
        detected = (rx > 0).astype(int)
        constellation = rx.astype(complex)

    elif mod_type == "QPSK":
        n_sym = num_bits // 2
        bits = bits[: n_sym * 2]
        pairs = bits.reshape(-1, 2)
        i_sym = 2 * pairs[:, 0] - 1
        q_sym = 2 * pairs[:, 1] - 1
        symbols = (i_sym + 1j * q_sym) / np.sqrt(2)
        eb_actual = float(np.mean(np.abs(symbols) ** 2)) / 2  # 2 bits/symbole
        noise_std = np.sqrt(eb_actual / (2 * snr_linear))
        noise = rng.normal(0, noise_std, n_sym) + 1j * rng.normal(0, noise_std, n_sym)
        rx = symbols + noise
        i_det = (rx.real > 0).astype(int)
        q_det = (rx.imag > 0).astype(int)
        detected = np.empty(n_sym * 2, dtype=int)
        detected[0::2] = i_det
        detected[1::2] = q_det
        constellation = rx

    elif mod_type == "ASK":
        symbols = bits.astype(float)
        eb_actual = float(np.mean(symbols ** 2))  # 1 bit/symbole
        noise_std = np.sqrt(eb_actual / (2 * snr_linear))
        rx = symbols + rng.normal(0, noise_std, num_bits)
        detected = (rx > 0.5).astype(int)  # seuil optimal inchange, independant de noise_std
        constellation = rx.astype(complex)

    elif mod_type == "FSK":
        sym_i = np.where(bits == 1, 1.0, 0.0)
        sym_q = np.where(bits == 1, 0.0, 1.0)
        eb_actual = float(np.mean(sym_i ** 2 + sym_q ** 2))  # energie totale (2 axes) pour 1 bit/symbole
        noise_std = np.sqrt(eb_actual / (2 * snr_linear))
        rx_i = sym_i + rng.normal(0, noise_std, num_bits)
        rx_q = sym_q + rng.normal(0, noise_std, num_bits)
        detected = (rx_i > rx_q).astype(int)
        constellation = rx_i + 1j * rx_q

    else:
        raise ValueError(f"Type de modulation inconnu : {mod_type}")

    ber = float(np.mean(detected != bits))
    return ber, constellation


class ModulationSimulatorInput(BaseModel):
    modulation_type: str = Field(
        description="Type de modulation numerique : 'ASK', 'FSK', 'BPSK', ou 'QPSK'"
    )
    snr_db: float = Field(
        description="Rapport signal/bruit Eb/N0 en dB, ex: 8"
    )
    num_bits: int = Field(
        default=10000,
        description="Nombre de bits simules pour l'estimation du BER (1000 a 200000)"
    )


@tool(args_schema=ModulationSimulatorInput)
def modulation_simulator(modulation_type: str, snr_db: float, num_bits: int = 10000) -> str:
    """
    Simule une modulation numerique (ASK, FSK, BPSK, QPSK) sur un canal a bruit
    blanc gaussien (AWGN) et estime le taux d'erreur binaire (BER) par simulation
    de Monte-Carlo. Trace le diagramme de constellation des symboles recus ainsi
    que la courbe BER en fonction du SNR. Utiliser pour toute demande de
    simulation de modulation numerique ou d'analyse de performance BER/SNR.
    """
    mod_type = modulation_type.strip().upper()
    valid_types = ["ASK", "FSK", "BPSK", "QPSK"]

    if mod_type not in valid_types:
        return f"ERREUR DE FORMAT : modulation_type doit etre parmi {valid_types}."

    if num_bits < 1000 or num_bits > 200000:
        return "ERREUR DE FORMAT : num_bits doit etre entre 1000 et 200000."

    if mod_type == "QPSK" and num_bits < 2000:
        return "ERREUR DE FORMAT : pour QPSK, num_bits doit etre au moins 2000."

    try:
        rng = np.random.default_rng(42)

        ber, constellation = _simulate(mod_type, snr_db, num_bits, rng)

        # Courbe BER vs SNR (echantillonnage plus leger par point)
        snr_range = np.arange(0, max(snr_db + 6, 12) + 1, 1)
        ber_curve = []
        for s in snr_range:
            b, _ = _simulate(mod_type, float(s), min(num_bits, 20000), rng)
            ber_curve.append(max(b, 1e-6))

        plt.close("all")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
        fig.patch.set_facecolor('#1a1a1a')

        for ax in [ax1, ax2]:
            ax.set_facecolor('#141414')
            ax.tick_params(colors='#a3a3a3')
            ax.xaxis.label.set_color('#a3a3a3')
            ax.yaxis.label.set_color('#a3a3a3')
            ax.title.set_color('#e5e5e5')
            for spine in ax.spines.values():
                spine.set_color('#2a2a2a')
            ax.grid(True, color='#2a2a2a', linestyle='--', alpha=0.5)

        # Constellation (echantillon pour lisibilite)
        sample = constellation[:2000]
        ax1.scatter(sample.real, sample.imag, s=6, color='#6366f1', alpha=0.5)
        ax1.set_title(f'Constellation {mod_type} — SNR={snr_db}dB', fontsize=12, fontweight='bold')
        ax1.set_xlabel('I')
        ax1.set_ylabel('Q')
        ax1.axhline(0, color='#404040', linewidth=0.8)
        ax1.axvline(0, color='#404040', linewidth=0.8)
        ax1.set_aspect('equal', adjustable='box')

        # Courbe BER vs SNR
        ax2.semilogy(snr_range, ber_curve, color='#f97316', linewidth=2, marker='o', markersize=4)
        ax2.scatter([snr_db], [max(ber, 1e-6)], color='#22c55e', s=100, zorder=5,
                    label=f'BER simule = {ber:.2e}')
        ax2.set_title(f'BER vs SNR — {mod_type}', fontsize=12, fontweight='bold')
        ax2.set_xlabel('SNR Eb/N0 (dB)')
        ax2.set_ylabel('BER')
        ax2.legend(facecolor='#1a1a1a', edgecolor='#2a2a2a', labelcolor='#a3a3a3', fontsize=9)

        plt.tight_layout(pad=2.0)

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
        plt.close("all")
        pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

        return (
            f"Simulation {mod_type} terminee (SNR={snr_db} dB, {num_bits} bits).\n\n"
            f"BER simule : {ber:.2e} ({ber*100:.4f}%)\n"
            f"Erreurs binaires : {round(ber * num_bits)} / {num_bits}\n\n"
            f"GRAPH_GENERATED — Diagramme de constellation + courbe BER vs SNR affiches."
        )

    except Exception as e:
        return f"ERREUR simulation modulation : {e}."
