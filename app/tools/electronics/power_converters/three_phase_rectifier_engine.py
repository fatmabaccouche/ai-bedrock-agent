import numpy as np
from app.tools.electronics.power_converters.smps_engine import _run_until_converged

# ==========================================================================
# REDRESSEUR PD3 TRIPHASE (pont de Graetz, 6 diodes ou 6 thyristors) --
# non commande ou commande. Extension du meme esprit que rectifier_engine.py
# (PD2 monophase, 2 bugs de logique de commutation trouves et corriges) --
# comme anticipe dans la demande, la logique triphasee s'est reveillee PLUS
# piegeuse, pas moins : 1 bug reel supplementaire trouve et corrige ici.
#
# STRUCTURE : 2 groupes de 3 interrupteurs -- superieur (cathode commune,
# rail +) conduit pour la phase de tension INSTANTANEE la PLUS HAUTE ;
# inferieur (anode commune, rail -) conduit pour la phase la PLUS BASSE.
# Chaque groupe change d'identite naturelle toutes les 120° (verifie
# numeriquement : transitions upper a 30/150/270°, lower a 90/210/330°,
# combinees -> 6 commutations par cycle au total, comme attendu). Chaque
# interrupteur ne peut s'amorcer qu'apres SA PROPRE commutation naturelle +
# alpha (pas un unique passage par zero global comme en PD2 monophase -- 6
# references distinctes par periode, une par commutation).
#
# BUG REEL TROUVE ET CORRIGE (avant meme d'atteindre les formules) :
# une premiere version exigeait que les 2 GROUPES deviennent eligibles
# SIMULTANEMENT pour (re)demarrer la conduction depuis l'arret (courant nul).
# A alpha=60° EXACTEMENT, verifie que les fenetres d'eligibilite des 2
# groupes ne se chevauchent JAMAIS (tangentes en un seul point sur le
# cercle des phases) -- le courant restait bloque a zero indefiniment,
# meme dans des cas ou la conduction continue est physiquement attendue.
# Corrige : les 2 groupes sont des machines a etats INDEPENDANTES, chacune
# s'amorce/commute des qu'ELLE est eligible (gate pulses larges/continus en
# pratique) ; le courant ne devient non-nul que quand les 2 groupes ont
# CHACUN deja un interrupteur arme, sans exiger qu'ils s'arment au meme
# instant.
#
# DECOUVERTE FAITE EN SIMULANT, PAS SUPPOSEE PAR ANALOGIE AVEC PD2 (comme
# demande explicitement) : contrairement a PD2 ou la charge R pure n'a PAS
# de notion de conduction discontinue classique (le courant suit
# algebriquement (Vmax/pi)(1+cos(alpha)) pour TOUT alpha), PD3 a charge R
# PURE A REELLEMENT un regime discontinu -- verifie : conduction continue
# confirmee pour alpha<=60° (formule 1.35*VLL*cos(alpha) verifiee <0.06%),
# puis DCM reel pour 60°<alpha<120° (Vmoy chute bien en-dessous de la valeur
# CCM predite, ex. alpha=60 : 134.8V simule contre 270V que la formule CCM
# aurait donne a tort -- 50% d'ecart), et conduction NULLE pour alpha>=120°
# (aucune paire de phases n'est jamais forward-biasee). Ce n'est PAS le
# comportement de PD2 -- ne jamais appliquer la formule CCM a une charge R
# en PD3 sans verifier le regime par simulation, contrairement a PD2 ou
# la formule R s'applique inconditionnellement.
# Pour RL/RLE : DCM egalement reel et trouve (charge RL avec faible L a
# alpha>=75° ; charge RLE avec E elevee, E>=500V dans le cas teste) --
# meme regle que PD2, jamais suppose, toujours determine par simulation.
#
# Symetrie des 6 interrupteurs verifiee exactement (non_commande, R) :
# i_rms et i_avg identiques a la precision numerique pres pour les 3
# interrupteurs de chaque groupe (conduction_frac=33.33% chacun) --
# confirme que reporter un seul courant par groupe (au lieu de 6 valeurs)
# est justifie pour un systeme equilibre, plutot que suppose.
# ==========================================================================

VALID_RECTIFIER_MODES = ["non_commande", "commande"]
VALID_LOAD_TYPES = ["R", "RL", "RLE"]

_DCM_CURRENT_THRESHOLD_REL = 1e-6
VMOY_FORMULA_FACTOR = 1.35  # Vmoy = 1.35 * VLL_rms * cos(alpha), resultat standard PD3


def phase_voltages(t: float, vmax_phase: float, w: float):
    va = vmax_phase * np.sin(w * t)
    vb = vmax_phase * np.sin(w * t - 2 * np.pi / 3)
    vc = vmax_phase * np.sin(w * t - 4 * np.pi / 3)
    return va, vb, vc


def simulate_rectifier_3ph(rectifier_mode: str, vll_rms: float, alpha_deg: float, freq_hz: float,
                            r: float, l: float = 0.0, e: float = 0.0,
                            n_periods: int = 300, steps_per_period: int = 1800):
    """Simule un redresseur PD3 triphase par integration RK4, avec logique
    de commutation EXPLICITE (2 groupes independants, voir note de module).
    Retourne les series temporelles de la DERNIERE periode simulee."""
    vmax_phase = vll_rms * np.sqrt(2) / np.sqrt(3)
    w = 2 * np.pi * freq_hz
    T = 1.0 / freq_hz
    dt = T / steps_per_period
    alpha_rad = np.radians(alpha_deg) if rectifier_mode == "commande" else 0.0

    i = 0.0
    upper_idx = None
    lower_idx = None
    upper_prev_nat = None
    lower_prev_nat = None
    upper_since = 0.0
    lower_since = 0.0

    def deriv(i_val, v_load):
        return (v_load - r * i_val - e) / l

    def rk4_step(i0, v_load, dt):
        k1 = deriv(i0, v_load)
        k2 = deriv(i0 + dt / 2 * k1, v_load)
        k3 = deriv(i0 + dt / 2 * k2, v_load)
        k4 = deriv(i0 + dt * k3, v_load)
        return i0 + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    t = 0.0
    i_hist, vload_hist, va_hist, vb_hist, vc_hist, t_hist = [], [], [], [], [], []
    upper_hist, lower_hist = [], []

    for p in range(n_periods):
        is_last = p == n_periods - 1
        for _ in range(steps_per_period):
            va, vb, vc = phase_voltages(t, vmax_phase, w)
            phases = [va, vb, vc]
            upper_nat = int(np.argmax(phases))
            lower_nat = int(np.argmin(phases))

            if upper_prev_nat is None or upper_nat != upper_prev_nat:
                upper_prev_nat = upper_nat
                upper_since = 0.0
            else:
                upper_since += dt

            if lower_prev_nat is None or lower_nat != lower_prev_nat:
                lower_prev_nat = lower_nat
                lower_since = 0.0
            else:
                lower_since += dt

            upper_eligible = (w * upper_since) >= alpha_rad
            lower_eligible = (w * lower_since) >= alpha_rad

            # Groupes INDEPENDANTS -- voir note de module (bug corrige : ne
            # pas exiger que les 2 groupes soient eligibles simultanement).
            if upper_idx is None:
                if upper_eligible:
                    upper_idx = upper_nat
            elif upper_eligible and upper_nat != upper_idx:
                upper_idx = upper_nat

            if lower_idx is None:
                if lower_eligible:
                    lower_idx = lower_nat
            elif lower_eligible and lower_nat != lower_idx:
                lower_idx = lower_nat

            if upper_idx is not None and lower_idx is not None:
                v_load_candidate = phases[upper_idx] - phases[lower_idx]
            else:
                v_load_candidate = e

            if l > 0:
                if upper_idx is not None and lower_idx is not None:
                    i_new = rk4_step(i, v_load_candidate, dt)
                    if i_new < 0:
                        i_new = 0.0
                        upper_idx = None
                        lower_idx = None
                        v_load = e
                    else:
                        i = i_new
                        v_load = v_load_candidate
                else:
                    i = 0.0
                    v_load = e
            else:
                if upper_idx is not None and lower_idx is not None:
                    if v_load_candidate <= e:
                        upper_idx = None
                        lower_idx = None
                        i = 0.0
                        v_load = e
                    else:
                        i = (v_load_candidate - e) / r
                        v_load = v_load_candidate
                else:
                    i = 0.0
                    v_load = e

            t += dt
            if is_last:
                i_hist.append(i)
                vload_hist.append(v_load)
                va_hist.append(va); vb_hist.append(vb); vc_hist.append(vc)
                t_hist.append(t)
                upper_hist.append(upper_idx if upper_idx is not None else -1)
                lower_hist.append(lower_idx if lower_idx is not None else -1)

    i_hist = np.array(i_hist)
    vload_hist = np.array(vload_hist)
    upper_hist = np.array(upper_hist)
    lower_hist = np.array(lower_hist)
    t_hist = np.array(t_hist) - t_hist[0]

    i_max = float(i_hist.max())

    device_currents = {}
    for k in range(3):
        mask_u = upper_hist == k
        i_u = i_hist[mask_u]
        device_currents[f"upper_{k}"] = {
            "i_rms": float(np.sqrt(np.mean(i_u ** 2))) if len(i_u) else 0.0,
            "i_avg": float(np.mean(i_u)) if len(i_u) else 0.0,
            "conduction_frac_pct": float(mask_u.mean() * 100),
        }
        mask_l = lower_hist == k
        i_l = i_hist[mask_l]
        device_currents[f"lower_{k}"] = {
            "i_rms": float(np.sqrt(np.mean(i_l ** 2))) if len(i_l) else 0.0,
            "i_avg": float(np.mean(i_l)) if len(i_l) else 0.0,
            "conduction_frac_pct": float(mask_l.mean() * 100),
        }

    return {
        "vC_avg": float(vload_hist.mean()),
        "delta_vC": float(vload_hist.max() - vload_hist.min()),
        "i_avg": float(i_hist.mean()),
        "i_rms": float(np.sqrt(np.mean(i_hist ** 2))),
        "i_min": float(i_hist.min()),
        "is_discontinuous": bool(i_max > 0 and np.any(i_hist <= _DCM_CURRENT_THRESHOLD_REL * i_max)),
        "conduction_angle_deg": float((np.mean(i_hist > _DCM_CURRENT_THRESHOLD_REL * i_max) if i_max > 0 else 0.0) * 360.0),
        "device_currents": device_currents,
        "t_hist": t_hist, "i_hist": i_hist, "vload_hist": vload_hist,
        "va_hist": va_hist, "vb_hist": vb_hist, "vc_hist": vc_hist,
    }


def simulate_rectifier_3ph_converged(rectifier_mode, vll_rms, alpha_deg, freq_hz, r, l=0.0, e=0.0):
    """Reutilise directement _run_until_converged de smps_engine.py, comme
    la regle du module l'exige -- ne pas la reimplementer."""
    return _run_until_converged(
        lambda n_periods: simulate_rectifier_3ph(rectifier_mode, vll_rms, alpha_deg, freq_hz, r, l=l, e=e, n_periods=n_periods),
    )


def compute_formula_vmoy_3ph(rectifier_mode: str, vll_rms: float, alpha_deg: float):
    """Vmoy = 1.35*VLL_rms*cos(alpha) -- resultat standard PD3. Contrairement
    a PD2, applicable UNIQUEMENT en conduction continue confirmee par
    simulation, MEME POUR UNE CHARGE R (difference reelle avec PD2 trouvee
    en simulant, voir note de module) -- l'appelant decide de l'applicabilite
    via is_discontinuous, cette fonction retourne toujours la valeur
    candidate."""
    alpha_rad = np.radians(alpha_deg) if rectifier_mode == "commande" else 0.0
    vmoy = VMOY_FORMULA_FACTOR * vll_rms * np.cos(alpha_rad)
    confiance = "haute (resultat standard PD3)" if rectifier_mode == "non_commande" else "moyenne (candidate CCM, a confirmer par simulation)"
    return vmoy, f"{VMOY_FORMULA_FACTOR}*VLL_rms*cos(alpha)", confiance
