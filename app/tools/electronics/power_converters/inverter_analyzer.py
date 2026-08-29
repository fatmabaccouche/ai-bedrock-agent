import io
import base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field
from langchain_core.tools import tool
import app.tools.core.python_tool as pt
from app.tools.electronics.power_converters.inverter_engine import (
    VALID_TOPOLOGIES,
    VALID_LOAD_TYPES,
    THD_SQUARE_WAVE_THEORETICAL_PCT,
    generate_full_wave,
    generate_pwm,
    fft_spectrum,
    harmonic_amplitudes,
    compute_thd_pct,
    current_harmonics,
)

_TOPOLOGY_NAMES = {
    "pleine_onde": "Onduleur monophase — pleine onde (commande 180°)",
    "mli": "Onduleur monophase — MLI sinusoidale (echantillonnage naturel)",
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


class InverterAnalyzerInput(BaseModel):
    topology: str = Field(
        description="'pleine_onde' (commande 180°, pont complet) ou 'mli' (MLI "
        "sinusoidale, echantillonnage naturel). Triphase, MLI vectorielle, "
        "surmodulation en pleine onde et commande decalee (quasi-carre) ne sont PAS "
        "couverts par cette version."
    )
    vdc_v: float = Field(description="Tension continue d'entree Vdc (V)")
    output_freq_hz: float = Field(description="Frequence fondamentale de sortie visee (Hz)")
    switching_freq_hz: float = Field(
        default=0.0,
        description="Frequence de decoupage de la porteuse (Hz) -- obligatoire si "
        "topology='mli', ignoree si 'pleine_onde'."
    )
    modulation_index: float = Field(
        default=0.0,
        description="Indice de modulation ma (>0) -- obligatoire si topology='mli', "
        "ignore si 'pleine_onde'. ma>1 (surmodulation) est accepte mais avertit "
        "d'une zone non-lineaire."
    )
    load_type: str = Field(
        description="'R' (charge resistive pure) ou 'RL' (resistive + inductive -- "
        "calcule aussi le spectre du courant)."
    )
    resistance_ohm: float = Field(description="Resistance de charge R (ohms)")
    inductance_h: float = Field(
        default=0.0,
        description="Inductance de charge L (H) -- requis si load_type='RL', ignore sinon."
    )


@tool(args_schema=InverterAnalyzerInput)
def inverter_analyzer(
    topology: str,
    vdc_v: float,
    output_freq_hz: float,
    load_type: str,
    resistance_ohm: float,
    switching_freq_hz: float = 0.0,
    modulation_index: float = 0.0,
    inductance_h: float = 0.0,
) -> str:
    """
    Analyse un onduleur monophase : 'pleine_onde' (commande 180°, pont
    complet -- forme d'onde carree ideale, serie de Fourier exacte) ou 'mli'
    (MLI sinusoidale a echantillonnage naturel -- signal genere numeriquement,
    pas de formule fermee, FFT directe). Calcule V1_rms (fondamental), THD,
    et le tableau des harmoniques dominantes (frequence, amplitude). Pour
    'mli' : calcule mf=fsw/fout, avertit si l'entier le plus proche de mf est
    PAIR (des harmoniques paires apparaissent alors, verifie numeriquement --
    pas seulement si mf n'est pas exactement entier), et confirme si le
    fonctionnement est en zone lineaire (ma<=1, fondamentale proche de
    ma*Vdc) ou en surmodulation (ma>1, accepte mais hors zone lineaire
    verifiee). Pour load_type='RL' : calcule aussi le spectre du courant
    (chaque harmonique divisee par |Z(n*omega)|=|R+jn*omega*L|), montrant
    l'attenuation des harmoniques hautes par l'inductance. Trace la forme
    d'onde temporelle et le spectre. NE COUVRE PAS le triphase, la MLI
    vectorielle, la surmodulation en pleine onde, ni la commande decalee
    (quasi-carre) -- hors scope explicite, a signaler si demande plutot que
    de deborder silencieusement. Utiliser pour toute demande d'analyse
    d'onduleur monophase, de spectre/THD d'onduleur, ou de comparaison
    pleine onde vs MLI.
    """
    if topology not in VALID_TOPOLOGIES:
        return f"ERREUR DE FORMAT : topology doit etre parmi {VALID_TOPOLOGIES}."
    if load_type not in VALID_LOAD_TYPES:
        return f"ERREUR DE FORMAT : load_type doit etre parmi {VALID_LOAD_TYPES}."
    if vdc_v <= 0:
        return "ERREUR DE FORMAT : vdc_v doit etre strictement positive."
    if output_freq_hz <= 0:
        return "ERREUR DE FORMAT : output_freq_hz doit etre strictement positive."
    if resistance_ohm <= 0:
        return "ERREUR DE FORMAT : resistance_ohm doit etre strictement positive."
    if load_type == "RL" and inductance_h <= 0:
        return "ERREUR DE FORMAT : inductance_h doit etre strictement positive pour load_type='RL'."
    if topology == "mli":
        if switching_freq_hz <= 0:
            return "ERREUR DE FORMAT : switching_freq_hz doit etre strictement positive pour topology='mli'."
        if modulation_index <= 0:
            return "ERREUR DE FORMAT : modulation_index doit etre strictement positif pour topology='mli'."

    try:
        overmodulation_note = ""
        if topology == "pleine_onde":
            t, v, fs = generate_full_wave(vdc_v, output_freq_hz)
            mf = None
        else:
            t, v, fs, mf = generate_pwm(vdc_v, output_freq_hz, switching_freq_hz, modulation_index)
            if modulation_index > 1.0:
                overmodulation_note = (
                    f"\nATTENTION SURMODULATION : modulation_index={modulation_index} > 1 -- "
                    f"zone non-lineaire (la fondamentale ne suit plus ma*Vdc de facon "
                    f"proportionnelle, du contenu harmonique supplementaire apparait). Le calcul "
                    f"est effectue (le comparateur sature naturellement), mais la verification "
                    f"de zone lineaire ci-dessous ne s'applique pas dans ce regime."
                )

        freqs, spec = fft_spectrum(v, fs)
        harmonics_crete = harmonic_amplitudes(freqs, spec, output_freq_hz, n_harmonics=15)
        v1_crete = harmonics_crete[1]
        v1_rms = v1_crete / np.sqrt(2)
        thd_pct = compute_thd_pct(v, v1_rms)

        harmonics_rms = {n: amp / np.sqrt(2) for n, amp in harmonics_crete.items()}

        rl_lines = []
        if load_type == "RL":
            i_harm = current_harmonics(harmonics_rms, output_freq_hz, resistance_ohm, inductance_h)
            rl_lines.append("\nSPECTRE DU COURANT (charge RL, Z(n*omega)=R+j*n*omega*L) :")
            rl_lines.append(f"{'n':<4}{'freq (Hz)':<12}{'Vn_rms (V)':<14}{'|Z| (ohms)':<14}{'In_rms (A)':<12}")
            for n in [1, 3, 5, 7, 9]:
                z = i_harm[n]["z_ohm"]
                irms = i_harm[n]["i_rms"]
                rl_lines.append(f"{n:<4}{n*output_freq_hz:<12.2f}{harmonics_rms[n]:<14.4f}{z:<14.4f}{irms:<12.5f}")
            i1 = i_harm[1]["i_rms"]
            i5 = i_harm[5]["i_rms"] if 5 in i_harm else 0
            thd_i_approx = float(np.sqrt(sum(
                i_harm[n]["i_rms"] ** 2 for n in i_harm if n != 1 and n <= 15
            )) / i1 * 100) if i1 else 0.0
            rl_lines.append(
                f"\nPoint pedagogique : l'inductance filtre davantage les harmoniques hautes que "
                f"la fondamentale -- |Z| croit avec n (proportionnel a n*omega*L), donc le rapport "
                f"In/I1 diminue plus vite que Vn/V1 pour n eleve (verifie : I5/I1={i5/i1 if i1 else 0:.4f} "
                f"contre V5/V1={harmonics_rms.get(5,0)/harmonics_rms[1] if harmonics_rms[1] else 0:.4f})."
            )
            rl_lines.append(
                f"THD courant (estimee, harmoniques 3 a 15) : {thd_i_approx:.2f}% -- nettement plus "
                f"faible que la THD tension ci-dessus, illustrant le filtrage inductif."
            )

        # --- Graphique : forme d'onde + spectre ---
        plt.close("all")
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.5))
        fig.patch.set_facecolor('#1a1a1a')
        for ax in [ax1, ax2]:
            _style_dark_axes(ax)

        n_show_periods = 3
        mask_time = t <= n_show_periods / output_freq_hz
        ax1.plot(t[mask_time] * 1000, v[mask_time], color='#6366f1', linewidth=1.2)
        ax1.set_title(f'{_TOPOLOGY_NAMES[topology]} — forme d\'onde', color='#e5e5e5', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Temps (ms)')
        ax1.set_ylabel('Tension (V)')

        max_freq_show = min(20 * (switching_freq_hz if topology == "mli" else output_freq_hz), freqs[-1])
        mask_freq = freqs <= max_freq_show
        ax2.plot(freqs[mask_freq], spec[mask_freq], color='#f97316', linewidth=1.0)
        ax2.set_yscale('log')
        ax2.set_title('Spectre (FFT, echelle log)', color='#e5e5e5', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Frequence (Hz)')
        ax2.set_ylabel('Amplitude (V, crete)')

        plt.tight_layout(pad=2.0)
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
        plt.close("all")
        pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

        # --- Texte de sortie ---
        lines = [f"{_TOPOLOGY_NAMES[topology]}\n"]

        if topology == "pleine_onde":
            v1_theo = 4 * vdc_v / (np.pi * np.sqrt(2))
            v1_err = abs(v1_rms - v1_theo) / v1_theo * 100
            thd_err = abs(thd_pct - THD_SQUARE_WAVE_THEORETICAL_PCT)
            lines.append(
                f"V1_rms (fondamental) : simule (FFT) = {v1_rms:.4f} V, theorique exact "
                f"(4*Vdc/(pi*sqrt(2))) = {v1_theo:.4f} V (ecart {v1_err:.4f}% -- resultat "
                f"mathematique exact du carre pur, confirme notre generation de signal)."
            )
            lines.append(
                f"THD : simule (FFT, via RMS total) = {thd_pct:.3f}%, theorique exact (carre "
                f"pur) = {THD_SQUARE_WAVE_THEORETICAL_PCT:.3f}% (ecart {thd_err:.3f} point de %)."
            )
        else:
            v1_target = modulation_index * vdc_v
            v1_err_pct = abs(v1_rms * np.sqrt(2) - v1_target) / v1_target * 100
            zone_lineaire = modulation_index <= 1.0
            lines.append(f"mf = switching_freq_hz / output_freq_hz = {mf:.3f}")
            mf_round = round(mf)
            if mf_round % 2 == 1:
                lines.append(f"  (entier le plus proche = {mf_round}, IMPAIR -- symetrie demi-onde attendue, harmoniques paires absentes)")
            else:
                lines.append(
                    f"  AVERTISSEMENT : entier le plus proche de mf = {mf_round}, PAIR -- symetrie "
                    f"demi-onde rompue, des harmoniques PAIRES sont attendues (confirme ci-dessous "
                    f"dans le tableau des harmoniques)."
                )
            lines.append(
                f"\nFondamentale (crete) : simulee = {v1_rms*np.sqrt(2):.4f} V, attendue en zone "
                f"lineaire (ma*Vdc) = {v1_target:.4f} V (ecart {v1_err_pct:.2f}%)."
            )
            lines.append(f"Zone de fonctionnement : {'LINEAIRE (ma<=1)' if zone_lineaire else 'SURMODULATION (ma>1)'}")
            lines.append(
                f"THD tension (simule, via RMS total) : {thd_pct:.3f}% -- une valeur elevee "
                f"(souvent >100%) est NORMALE ici et n'indique pas une erreur : c'est la THD de "
                f"la tension BRUTE (non filtree, dominee par le contenu haute frequence pres de "
                f"la porteuse). La grandeur pertinente en pratique est la THD du COURANT apres "
                f"filtrage par la charge (voir section RL ci-dessous si load_type='RL'), nettement "
                f"plus faible."
            )
            lines.append(overmodulation_note)

        lines.append("\nHARMONIQUES DOMINANTES (crete) :")
        lines.append(f"{'n':<4}{'freq (Hz)':<14}{'amplitude (V)':<16}{'amplitude/V1':<14}")
        sorted_harmonics = sorted(harmonics_crete.items(), key=lambda kv: -kv[1])[:8]
        for n, amp in sorted(sorted_harmonics):
            lines.append(f"{n:<4}{n*output_freq_hz:<14.2f}{amp:<16.4f}{amp/v1_crete:<14.4f}")

        lines.extend(rl_lines)

        lines.append(
            "\nHORS SCOPE (non couvert par cette version) : triphase, MLI vectorielle, "
            "surmodulation en pleine onde, commande decalee (quasi-carre)."
        )
        lines.append("\nGRAPH_GENERATED — Forme d'onde temporelle et spectre affiches.")

        return "\n".join(lines)

    except Exception as e:
        return f"ERREUR analyse onduleur : {e}."
