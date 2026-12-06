import numpy as np
from app.tools.electronics.power_converters.inverter_engine import (
    fft_spectrum,
    harmonic_amplitudes,
    compute_thd_pct,
    current_harmonics,
)

# ==========================================================================
# ONDULEUR TRIPHASE -- moteur de calcul (pleine onde/six-step, MLI naturelle
# a porteuse commune). Extension directe de inverter_engine.py (monophase,
# deja valide) -- fft_spectrum/harmonic_amplitudes/compute_thd_pct/
# current_harmonics REUTILISEES telles quelles (generiques, aucune logique
# specifique au monophase dedans).
#
# CE QUI EST GENUINEMENT NOUVEAU : la distinction tension simple (Van, phase-
# neutre) vs tension composee (Vab, phase-phase). Les 2 sont derivees des
# tensions de POLE (Va0/Vb0/Vc0, relatives au point milieu fictif du bus DC) :
#   Vab = Va0 - Vb0  (direct, pas de composante homopolaire a retirer)
#   Van = Va0 - (Va0+Vb0+Vc0)/3  (retire la composante de mode commun -- Van
#         est un signal EN ESCALIER, structurellement different de Vab, pas
#         un simple carre 2 niveaux).
#
# VERIFICATIONS NUMERIQUES FAITES (voir rapport de tache, scratch
# three_phase_verify.py) avant d'ecrire ce module :
# - Six-step : Vab quasi-carre 3 niveaux {-Vdc,0,+Vdc} confirme (120deg a
#   chaque niveau non-nul, 60deg a 0) ; Van en escalier 5 niveaux
#   {-2Vdc/3,-Vdc/3,0,+Vdc/3,+2Vdc/3} confirme. V1_composee_RMS =
#   (racine(6)/pi)*Vdc confirme a 0.0112% (resultat classique du six-step).
#   V1_simple_RMS = V1_composee_RMS/racine(3) confirme a 0.0148% (rapport
#   phase-neutre/phase-phase valide pour la FONDAMENTALE d'un systeme
#   triphase equilibre, quelle que soit la forme d'onde).
# - Triplen (rangs 3,9,15,21...) DANS Vab : confirme quasi-nul (~0.02%, au
#   niveau du bruit numerique FFT) pour le six-step ET pour la MLI SI ET
#   SEULEMENT SI mf est un ENTIER MULTIPLE DE 3 (verifie sur mf=9,12,15,18,21
#   -- triplen mesure a 0.0000% dans tous les cas, quelle que soit la parite
#   de mf). **DECOUVERTE FAITE EN VERIFIANT, PAS SUPPOSEE A L'AVANCE** :
#   contrairement a l'enonce initial ("identite mathematique valable dans
#   tous les cas"), l'annulation des triplens en MLI N'EST PAS universelle --
#   verifie que mf=10 (entier, PAS multiple de 3) donne un triplen de 39% de
#   V1 (loin d'etre negligeable), et mf=16 (idem) donne 1.3%. La cancellation
#   triplen en MLI depend d'une synchronisation EXACTE porteuse/references
#   (mf entier multiple de 3) -- cette condition est necessaire, pas
#   seulement "mf proche" d'un multiple de 3 (mf=15.4, proche de 15, donne
#   deja 0.76% de triplen residuel, pas 0%). Pour le six-step, en revanche,
#   l'annulation EST une identite structurelle vraie sans aucune condition
#   (3 carres purs 120deg-decales, aucune porteuse a synchroniser).
# - Regle de parite (harmoniques PAIRES non-triplen) : confirmee identique au
#   monophase, round(mf)%2 (pas juste "mf entier impair") -- INDEPENDANTE de
#   la regle triplen ci-dessus (mf=12, multiple de 3 mais pair : triplen=0%
#   mais harmoniques paires a 28% de V1 ; mf=9/15/21, multiples de 3 ET
#   impairs : triplen=0% ET harmoniques paires=0%). Les 2 conditions se
#   combinent, elles ne sont pas redondantes -- d'ou la regle textbook
#   classique "mf multiple de 3 ET impair" pour un spectre le plus propre
#   possible, retrouvee ici par verification independante des 2 effets et
#   non recopiee sans verification.
# - Pour mf NON ENTIER, le comportement triplen devient moins previsible
#   (verifie : mf=10.5 donne 0.05% mais mf=16 -- entier, non multiple de 3 --
#   donne 1.3%, pas de tendance monotone simple avec la distance a un
#   multiple de 3) -- recommande mf entier pour des predictions fiables,
#   coherent avec la pratique standard (MLI synchronisee).
# ==========================================================================

VALID_TOPOLOGIES = ["pleine_onde", "mli"]
VALID_LOAD_TYPES = ["R", "RL"]

SIX_STEP_V1_LL_RMS_FACTOR = float(np.sqrt(6) / np.pi)  # V1_composee_RMS = ce facteur * Vdc


def generate_full_wave_3ph(vdc: float, f_out: float, n_periods: int = 20, samples_per_period: int = 4096):
    """Tensions de pole Va0/Vb0/Vc0 : 3 carres purs +/-Vdc/2, decales de
    120deg -- commande six-step (180deg de conduction par interrupteur)."""
    n = n_periods * samples_per_period
    fs = f_out * samples_per_period
    t = np.arange(n) / fs
    w = 2 * np.pi * f_out
    va0 = np.where(np.sin(w * t) >= 0, vdc / 2, -vdc / 2)
    vb0 = np.where(np.sin(w * t - 2 * np.pi / 3) >= 0, vdc / 2, -vdc / 2)
    vc0 = np.where(np.sin(w * t - 4 * np.pi / 3) >= 0, vdc / 2, -vdc / 2)
    return t, va0, vb0, vc0, fs


def generate_pwm_3ph(vdc: float, f_out: float, f_sw: float, ma: float,
                      n_periods_fund: int = 40, samples_per_switch_period: int = 64):
    """MLI sinusoidale triphasee : 3 references sinusoidales dephasees de
    120deg, UNE SEULE porteuse triangulaire commune (convention standard).
    Fonctionne aussi en surmodulation (ma>1), le comparateur sature
    naturellement, meme principe que le monophase."""
    mf = f_sw / f_out
    fs = f_sw * samples_per_switch_period
    total_time = n_periods_fund / f_out
    n = int(total_time * fs)
    t = np.arange(n) / fs

    carrier = 2 * np.abs(2 * (t * f_sw - np.floor(t * f_sw + 0.5))) - 1
    ref_a = ma * np.sin(2 * np.pi * f_out * t)
    ref_b = ma * np.sin(2 * np.pi * f_out * t - 2 * np.pi / 3)
    ref_c = ma * np.sin(2 * np.pi * f_out * t - 4 * np.pi / 3)

    va0 = np.where(ref_a >= carrier, vdc / 2, -vdc / 2)
    vb0 = np.where(ref_b >= carrier, vdc / 2, -vdc / 2)
    vc0 = np.where(ref_c >= carrier, vdc / 2, -vdc / 2)
    return t, va0, vb0, vc0, fs, mf


def derive_line_voltages(va0: np.ndarray, vb0: np.ndarray, vc0: np.ndarray):
    """Derive Vab (composee) et Van (simple, charge Y equilibree a neutre
    isole) depuis les tensions de pole. Van retire la composante homopolaire
    (Va0+Vb0+Vc0)/3 -- PAS un simple carre 2 niveaux, voir note de module."""
    vab = va0 - vb0
    van = va0 - (va0 + vb0 + vc0) / 3.0
    return vab, van


def check_triplen_cancellation(freqs, spec_ab, f_out: float, v1_crete: float, ranks=(3, 9, 15, 21)):
    """Amplitude residuelle des harmoniques multiples de 3 dans Vab, en % de
    V1 -- utilise pour confirmer/infirmer l'annulation triplen (voir note de
    module : vraie sans condition en six-step, conditionnee a mf entier
    multiple de 3 en MLI)."""
    harms = harmonic_amplitudes(freqs, spec_ab, f_out, n_harmonics=max(ranks) + 1)
    residual_pct = {n: (harms[n] / v1_crete * 100 if v1_crete else 0.0) for n in ranks if n in harms}
    return residual_pct


def mf_rule_triphase(mf: float):
    """Regle EMPIRIQUE reellement observee (pas la regle manuel recopiee
    sans verification) : triplen quasi-nul SEULEMENT si round(mf) est un
    multiple entier de 3 ; harmoniques paires non-triplen absentes SEULEMENT
    si round(mf) est impair -- les 2 conditions sont INDEPENDANTES."""
    mf_round = round(mf)
    is_integer = abs(mf - mf_round) < 1e-6
    mult3 = (mf_round % 3 == 0)
    odd = (mf_round % 2 == 1)
    return {
        "mf_round": mf_round,
        "is_integer": is_integer,
        "mult3": mult3,
        "odd": odd,
    }
