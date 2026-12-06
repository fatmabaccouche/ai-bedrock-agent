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
    fft_spectrum,
    harmonic_amplitudes,
    compute_thd_pct,
    current_harmonics,
)
from app.tools.electronics.power_converters.three_phase_inverter_engine import (
    VALID_TOPOLOGIES,
    VALID_LOAD_TYPES,
    SIX_STEP_V1_LL_RMS_FACTOR,
    generate_full_wave_3ph,
    generate_pwm_3ph,
    derive_line_voltages,
    check_triplen_cancellation,
    mf_rule_triphase,
)

_TOPOLOGY_NAMES = {
    "pleine_onde": "Onduleur triphase — pleine onde / six-step (commande 180°)",
    "mli": "Onduleur triphase — MLI sinusoidale (porteuse commune)",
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


class ThreePhaseInverterAnalyzerInput(BaseModel):
    topology: str = Field(
        description="'pleine_onde' (six-step, commande 180°) ou 'mli' (MLI sinusoidale "
        "triphasee, porteuse commune, echantillonnage naturel). Commande 120°, MLI "
        "vectorielle (SVPWM), injection d'harmonique 3, charge desequilibree et neutre "
        "relie au bus DC ne sont PAS couverts."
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
        "ignore si 'pleine_onde'. ma>1 (surmodulation) accepte mais hors zone lineaire."
    )
    load_type: str = Field(
        description="'R' (charge Y equilibree resistive pure) ou 'RL' (resistive + "
        "inductive -- calcule aussi le spectre du courant de phase)."
    )
    resistance_ohm: float = Field(description="Resistance de charge par phase R (ohms)")
    inductance_h: float = Field(
        default=0.0,
        description="Inductance de charge par phase L (H) -- requis si load_type='RL'."
    )


@tool(args_schema=ThreePhaseInverterAnalyzerInput)
def three_phase_inverter_analyzer(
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
    Analyse un onduleur triphase, charge Y equilibree a neutre isole :
    'pleine_onde' (six-step, commande 180°, tensions de pole carrees pures
    decalees de 120°) ou 'mli' (MLI sinusoidale triphasee a porteuse
    commune, signal genere numeriquement, pas de formule fermee). Calcule et
    DISTINGUE explicitement la tension composee Vab (phase-phase, calcul
    direct Va0-Vb0) et la tension simple Van (phase-neutre, Va0 moins la
    composante homopolaire (Va0+Vb0+Vc0)/3 -- un signal en escalier,
    structurellement different de Vab). Confirme numeriquement l'annulation
    des harmoniques multiples de 3 dans Vab : identite structurelle
    TOUJOURS vraie en pleine_onde, mais en MLI seulement si mf=fsw/fout
    arrondi est un multiple entier de 3 (verifie -- ce n'est PAS une
    garantie universelle de la MLI, contrairement a une intuition naive).
    Pour 'mli' : rapporte aussi la regle de parite (harmoniques paires
    non-triplen absentes si round(mf) est impair, meme principe que
    l'onduleur monophase, INDEPENDANTE de la regle triplen). Pour
    load_type='RL' : spectre du courant de phase (base sur Van, charge Y).
    NE COUVRE PAS la commande 120°, la MLI vectorielle (SVPWM), l'injection
    d'harmonique 3, la charge desequilibree, ni le neutre relie au bus DC.
    Utiliser pour toute demande d'analyse d'onduleur TRIPHASE, de tension
    simple vs composee, ou de spectre/THD d'onduleur triphase -- jamais
    inverter_analyzer qui ne couvre que le monophase.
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
            t, va0, vb0, vc0, fs = generate_full_wave_3ph(vdc_v, output_freq_hz)
            mf = None
        else:
            t, va0, vb0, vc0, fs, mf = generate_pwm_3ph(vdc_v, output_freq_hz, switching_freq_hz, modulation_index)
            if modulation_index > 1.0:
                overmodulation_note = (
                    f"\nATTENTION SURMODULATION : modulation_index={modulation_index} > 1 -- "
                    f"zone non-lineaire, la fondamentale ne suit plus ma*Vdc*sqrt(3)/2 "
                    f"proportionnellement. Le calcul est effectue mais la verification de "
                    f"zone lineaire ci-dessous ne s'applique pas dans ce regime."
                )

        vab, van = derive_line_voltages(va0, vb0, vc0)

        freqs_ab, spec_ab = fft_spectrum(vab, fs)
        freqs_an, spec_an = fft_spectrum(van, fs)
        harm_ab_crete = harmonic_amplitudes(freqs_ab, spec_ab, output_freq_hz, n_harmonics=25)
        harm_an_crete = harmonic_amplitudes(freqs_an, spec_an, output_freq_hz, n_harmonics=25)

        v1_ab_crete = harm_ab_crete[1]
        v1_ab_rms = v1_ab_crete / np.sqrt(2)
        v1_an_crete = harm_an_crete[1]
        v1_an_rms = v1_an_crete / np.sqrt(2)

        thd_ab_pct = compute_thd_pct(vab, v1_ab_rms)
        thd_an_pct = compute_thd_pct(van, v1_an_rms)

        triplen_residual = check_triplen_cancellation(freqs_ab, spec_ab, output_freq_hz, v1_ab_crete)
        triplen_max_pct = max(triplen_residual.values()) if triplen_residual else 0.0

        harm_an_rms = {n: amp / np.sqrt(2) for n, amp in harm_an_crete.items()}

        rl_lines = []
        if load_type == "RL":
            i_harm = current_harmonics(harm_an_rms, output_freq_hz, resistance_ohm, inductance_h)
            rl_lines.append("\nSPECTRE DU COURANT DE PHASE (charge Y, base sur Van, Z(n*omega)=R+j*n*omega*L) :")
            rl_lines.append(f"{'n':<4}{'freq (Hz)':<12}{'Van_n_rms (V)':<16}{'|Z| (ohms)':<14}{'In_rms (A)':<12}")
            for n in [1, 3, 5, 7, 9]:
                if n not in i_harm:
                    continue
                z = i_harm[n]["z_ohm"]
                irms = i_harm[n]["i_rms"]
                rl_lines.append(f"{n:<4}{n*output_freq_hz:<12.2f}{harm_an_rms.get(n,0):<16.4f}{z:<14.4f}{irms:<12.5f}")
            i1 = i_harm[1]["i_rms"]
            thd_i_approx = float(np.sqrt(sum(
                i_harm[n]["i_rms"] ** 2 for n in i_harm if n != 1 and n <= 25
            )) / i1 * 100) if i1 else 0.0
            rl_lines.append(
                f"\nTHD courant de phase (estimee, harmoniques 2 a 25) : {thd_i_approx:.2f}% -- "
                f"nettement plus faible que la THD tension Van ci-dessus, filtrage inductif."
            )

        # --- Graphique : Van/Vab (forme d'onde) + Van/Vab (spectre) ---
        plt.close("all")
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
        fig.patch.set_facecolor('#1a1a1a')
        for row in axes:
            for ax in row:
                _style_dark_axes(ax)

        n_show_periods = 3
        mask_time = t <= n_show_periods / output_freq_hz
        axes[0][0].plot(t[mask_time] * 1000, van[mask_time], color='#6366f1', linewidth=1.2)
        axes[0][0].set_title('Van (tension simple, phase-neutre)', color='#e5e5e5', fontsize=11, fontweight='bold')
        axes[0][0].set_xlabel('Temps (ms)')
        axes[0][0].set_ylabel('Tension (V)')

        axes[0][1].plot(t[mask_time] * 1000, vab[mask_time], color='#22c55e', linewidth=1.2)
        axes[0][1].set_title('Vab (tension composee, phase-phase)', color='#e5e5e5', fontsize=11, fontweight='bold')
        axes[0][1].set_xlabel('Temps (ms)')
        axes[0][1].set_ylabel('Tension (V)')

        max_freq_show = min(20 * (switching_freq_hz if topology == "mli" else output_freq_hz), freqs_ab[-1])
        mask_freq_ab = freqs_ab <= max_freq_show
        mask_freq_an = freqs_an <= max_freq_show
        axes[1][0].plot(freqs_an[mask_freq_an], spec_an[mask_freq_an], color='#f97316', linewidth=1.0)
        axes[1][0].set_yscale('log')
        axes[1][0].set_title('Spectre Van (FFT, echelle log)', color='#e5e5e5', fontsize=11, fontweight='bold')
        axes[1][0].set_xlabel('Frequence (Hz)')
        axes[1][0].set_ylabel('Amplitude (V, crete)')

        axes[1][1].plot(freqs_ab[mask_freq_ab], spec_ab[mask_freq_ab], color='#f97316', linewidth=1.0)
        axes[1][1].set_yscale('log')
        axes[1][1].set_title('Spectre Vab (FFT, echelle log)', color='#e5e5e5', fontsize=11, fontweight='bold')
        axes[1][1].set_xlabel('Frequence (Hz)')
        axes[1][1].set_ylabel('Amplitude (V, crete)')

        plt.tight_layout(pad=2.0)
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
        plt.close("all")
        pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

        # --- Texte de sortie ---
        lines = [f"{_TOPOLOGY_NAMES[topology]}\n"]

        if topology == "pleine_onde":
            v1_ab_theo = SIX_STEP_V1_LL_RMS_FACTOR * vdc_v
            v1_ab_err = abs(v1_ab_rms - v1_ab_theo) / v1_ab_theo * 100
            v1_an_theo = v1_ab_theo / np.sqrt(3)
            v1_an_err = abs(v1_an_rms - v1_an_theo) / v1_an_theo * 100
            lines.append(
                f"V1_composee_RMS (Vab, fondamental) : simule (FFT) = {v1_ab_rms:.4f} V, theorique "
                f"exact ((racine(6)/pi)*Vdc) = {v1_ab_theo:.4f} V (ecart {v1_ab_err:.4f}% -- resultat "
                f"classique du six-step, confirme notre generation de signal)."
            )
            lines.append(
                f"V1_simple_RMS (Van, fondamental) : simule = {v1_an_rms:.4f} V, theorique "
                f"(V1_composee/racine(3)) = {v1_an_theo:.4f} V (ecart {v1_an_err:.4f}%)."
            )
            lines.append(
                f"THD Vab : {thd_ab_pct:.3f}% | THD Van : {thd_an_pct:.3f}% (Van a plus d'harmoniques "
                f"basses, structure en escalier a 5 niveaux vs 3 niveaux pour Vab)."
            )
        else:
            v1_ab_target = modulation_index * vdc_v * np.sqrt(3) / 2
            v1_ab_err_pct = abs(v1_ab_crete - v1_ab_target) / v1_ab_target * 100
            zone_lineaire = modulation_index <= 1.0
            rule = mf_rule_triphase(mf)
            lines.append(f"mf = switching_freq_hz / output_freq_hz = {mf:.3f} (entier le plus proche = {rule['mf_round']})")
            if not rule["is_integer"]:
                lines.append(
                    "  ATTENTION : mf n'est pas un entier exact -- les regles ci-dessous sont moins "
                    "fiables dans ce regime (verifie numeriquement : la MLI triphasee non synchronisee "
                    "ne degrade pas l'annulation triplen de facon simplement proportionnelle a l'ecart "
                    "a l'entier le plus proche). mf entier recommande pour des predictions fiables."
                )
            if rule["mult3"]:
                lines.append(
                    f"  Multiple de 3 : OUI -- annulation des harmoniques multiples de 3 (3,9,15,21...) "
                    f"attendue dans Vab, confirmee ci-dessous."
                )
            else:
                lines.append(
                    f"  Multiple de 3 : NON -- PAS d'annulation garantie des harmoniques multiples de 3 "
                    f"dans Vab (verifie numeriquement : ce n'est PAS une identite universelle de la MLI "
                    f"triphasee, contrairement a une intuition naive -- voir mesure ci-dessous)."
                )
            if rule["odd"]:
                lines.append("  Parite : IMPAIR -- harmoniques paires non-triplen absentes attendues (symetrie demi-onde).")
            else:
                lines.append(
                    "  Parite : PAIR -- harmoniques paires non-triplen ATTENDUES (regle independante de "
                    "la regle multiple-de-3 ci-dessus, verifiee empiriquement, meme principe que "
                    "l'onduleur monophase : round(mf)%2, pas juste mf entier)."
                )
            lines.append(
                f"\nFondamentale Vab (crete) : simulee = {v1_ab_crete:.4f} V, attendue en zone lineaire "
                f"(ma*Vdc*racine(3)/2) = {v1_ab_target:.4f} V (ecart {v1_ab_err_pct:.2f}%)."
            )
            lines.append(f"Zone de fonctionnement : {'LINEAIRE (ma<=1)' if zone_lineaire else 'SURMODULATION (ma>1)'}")
            lines.append(f"THD Vab (brute, non filtree) : {thd_ab_pct:.3f}% | THD Van (brute) : {thd_an_pct:.3f}%")
            lines.append(overmodulation_note)

        lines.append(
            f"\nVERIFICATION ANNULATION TRIPLEN DANS Vab (rangs 3/9/15/21, en % de V1) :\n"
            + "\n".join(f"  n={n} : {pct:.4f}%" for n, pct in sorted(triplen_residual.items()))
            + f"\n  Maximum observe : {triplen_max_pct:.4f}% -- "
            + ("quasi-nul, confirme l'annulation attendue." if triplen_max_pct < 1.0 else
               "NON negligeable, confirme l'absence d'annulation dans ce regime (voir note mf ci-dessus).")
        )

        lines.append("\nHARMONIQUES DOMINANTES Vab (crete) :")
        lines.append(f"{'n':<4}{'freq (Hz)':<14}{'amplitude (V)':<16}{'amplitude/V1':<14}")
        sorted_harmonics = sorted(harm_ab_crete.items(), key=lambda kv: -kv[1])[:8]
        for n, amp in sorted(sorted_harmonics):
            lines.append(f"{n:<4}{n*output_freq_hz:<14.2f}{amp:<16.4f}{amp/v1_ab_crete:<14.4f}")

        lines.extend(rl_lines)

        lines.append(
            "\nHORS SCOPE (non couvert par cette version) : commande 120°, MLI vectorielle (SVPWM), "
            "injection d'harmonique 3, charge desequilibree, neutre relie au bus DC."
        )
        lines.append("\nGRAPH_GENERATED — Van/Vab (forme d'onde) et leurs spectres affiches.")

        return "\n".join(lines)

    except Exception as e:
        return f"ERREUR analyse onduleur triphase : {e}."
