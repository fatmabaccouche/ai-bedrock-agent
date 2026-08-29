import numpy as np
from app.tools.electronics.power_converters.smps_engine import _run_until_converged

# ==========================================================================
# REDRESSEUR PD2 MONOPHASE (pont complet) -- non commande (diodes) ou
# commande (thyristors, angle d'amorcage alpha).
#
# Regle de verification numerique du module (deja etablie) : appliquee ici
# avec un soin particulier -- la formule de Vmoy depend du regime de
# conduction (continue/discontinue), qui depend lui-meme du type de charge
# ET de alpha. PAS de formule fermee unique -- voir compute_formula_vmoy()
# pour le detail de QUAND chaque formule s'applique (verifie par simulation
# avant integration ici, voir rapport de tache).
#
# 2 BUGS REELS trouves et corriges PENDANT la construction de la simulation
# (avant meme d'atteindre les formules fermees) :
# 1. Charge R pure (sans memoire/inertie) : utiliser la meme logique de
#    persistance "conducting_pair" que RL/RLE bloquait le couple sur la
#    tension source BRUTE non redressee (le courant, clampe a max(...,0),
#    ne peut jamais declencher l'extinction naturelle). Corrige : R pur suit
#    algebriquement la tension a chaque instant, sans etat persistant.
# 2. Charge RL/RLE fortement inductive : un nouveau couple eligible (celui
#    du demi-cycle courant) doit pouvoir COMMUTER NATURELLEMENT le couple
#    encore en conduction, pas seulement s'amorcer quand plus rien ne
#    conduit -- sinon un couple reste bloque indefiniment des que
#    l'inductance maintient le courant au-dela du point de commutation
#    naturelle, laissant passer la tension source brute non redressee.
# ==========================================================================

VALID_RECTIFIER_MODES = ["non_commande", "commande"]
VALID_LOAD_TYPES = ["R", "RL", "RLE"]

_DCM_CURRENT_THRESHOLD_REL = 1e-6


def simulate_rectifier(rectifier_mode: str, ve_rms: float, alpha_deg: float, freq_hz: float,
                        r: float, l: float = 0.0, e: float = 0.0,
                        n_periods: int = 300, steps_per_period: int = 2000):
    """Simule un redresseur PD2 monophase par integration RK4 de l'equation
    d'etat du courant de charge, avec logique de commutation explicite
    (naturelle pour les diodes, retardee de alpha pour les thyristors).
    Retourne les series temporelles de la DERNIERE periode simulee."""
    vmax = ve_rms * np.sqrt(2)
    w = 2 * np.pi * freq_hz
    T = 1.0 / freq_hz
    dt = T / steps_per_period
    alpha_rad = np.radians(alpha_deg) if rectifier_mode == "commande" else 0.0

    i = 0.0
    conducting_pair = None
    fired_this_half = False
    last_half_id = None

    def deriv(i_val, v_load):
        return (v_load - r * i_val - e) / l

    def rk4_step(i0, v_load, dt):
        k1 = deriv(i0, v_load)
        k2 = deriv(i0 + dt / 2 * k1, v_load)
        k3 = deriv(i0 + dt / 2 * k2, v_load)
        k4 = deriv(i0 + dt * k3, v_load)
        return i0 + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    t = 0.0
    i_hist, vload_hist, ve_hist, t_hist = [], [], [], []

    for p in range(n_periods):
        is_last = p == n_periods - 1
        for _ in range(steps_per_period):
            theta = (w * t) % (2 * np.pi)
            ve_t = vmax * np.sin(w * t)
            half_id = 0 if theta < np.pi else 1
            if half_id != last_half_id:
                fired_this_half = False
                last_half_id = half_id

            if not fired_this_half:
                natural_pair = "A" if half_id == 0 else "B"
                natural_start = 0.0 if half_id == 0 else np.pi
                elapsed = theta - natural_start
                if elapsed >= alpha_rad:
                    v_candidate = ve_t if natural_pair == "A" else -ve_t
                    if conducting_pair is not None:
                        # Commutation naturelle ENTRE couples deja en
                        # conduction : bug trouve et corrige -- comparer a E
                        # ici (comme pour le demarrage depuis l'arret) bloquait
                        # a tort le relais vers le nouveau couple des que E
                        # etait grand (RLE), laissant l'ancien couple continuer
                        # a fournir une polarite fausse (v_load=-ve_t alors que
                        # ve_t est deja positif, faussant Vmoy). La comparaison
                        # a E ne s'applique QUE pour demarrer une conduction
                        # depuis un etat a l'arret (courant nul) ; une fois le
                        # courant deja etabli, le nouveau couple naturel prend
                        # le relais des qu'il est eligible, independamment de E
                        # (E ne determine que SI un courant peut circuler, pas
                        # LEQUEL des 2 couples le porte une fois qu'il circule).
                        conducting_pair = natural_pair
                        fired_this_half = True
                    elif v_candidate > e:
                        conducting_pair = natural_pair
                        fired_this_half = True

            if l > 0:
                if conducting_pair is not None:
                    v_load_polarity = ve_t if conducting_pair == "A" else -ve_t
                    i_new = rk4_step(i, v_load_polarity, dt)
                    if i_new < 0:
                        i_new = 0.0
                        conducting_pair = None
                        v_load = e
                    else:
                        i = i_new
                        v_load = v_load_polarity
                else:
                    i = 0.0
                    v_load = e
            else:
                if conducting_pair is not None:
                    v_load_polarity = ve_t if conducting_pair == "A" else -ve_t
                    if v_load_polarity <= e:
                        conducting_pair = None
                        i = 0.0
                        v_load = e
                    else:
                        i = (v_load_polarity - e) / r
                        v_load = v_load_polarity
                else:
                    i = 0.0
                    v_load = e

            t += dt
            if is_last:
                i_hist.append(i)
                vload_hist.append(v_load)
                ve_hist.append(ve_t)
                t_hist.append(t)

    i_hist = np.array(i_hist)
    vload_hist = np.array(vload_hist)
    ve_hist = np.array(ve_hist)
    t_hist = np.array(t_hist) - t_hist[0]

    i_max = float(i_hist.max())
    return {
        "vC_avg": float(vload_hist.mean()),
        "delta_vC": float(vload_hist.max() - vload_hist.min()),
        "i_avg": float(i_hist.mean()),
        "i_rms": float(np.sqrt(np.mean(i_hist ** 2))),
        "i_min": float(i_hist.min()),
        "is_discontinuous": bool(i_max > 0 and np.any(i_hist <= _DCM_CURRENT_THRESHOLD_REL * i_max)),
        "conduction_angle_deg": float((np.mean(i_hist > _DCM_CURRENT_THRESHOLD_REL * i_max)) * 180.0),
        "t_hist": t_hist, "i_hist": i_hist, "vload_hist": vload_hist, "ve_hist": ve_hist,
    }


def simulate_rectifier_converged(rectifier_mode, load_type, ve_rms, alpha_deg, freq_hz, r, l=0.0, e=0.0):
    """Reutilise la detection de convergence adaptative deja etablie dans
    smps_engine.py (_run_until_converged) -- ne pas la reimplementer a la
    main, comme demande. Necessaire car une charge RL/RLE fortement
    inductive peut avoir une constante de temps L/R nettement plus longue
    que quelques periodes reseau."""
    return _run_until_converged(
        lambda n_periods: simulate_rectifier(rectifier_mode, ve_rms, alpha_deg, freq_hz, r, l=l, e=e, n_periods=n_periods),
    )


def compute_formula_vmoy(rectifier_mode: str, load_type: str, ve_rms: float, alpha_deg: float):
    """Retourne (valeur_ou_None, nom_formule_ou_None, statut_confiance) pour
    la formule fermee de Vmoy APPLICABLE (le cas echeant) -- voir le rapport
    de tache pour la derivation/verification complete de chaque cas :
    - 'R' : (Vmax/pi)*(1+cos(alpha)) -- s'applique TOUJOURS (alpha=0 y
      compris pour non_commande, redonne exactement 2*Vmax/pi). Confiance
      haute pour non_commande (resultat standard), moyenne pour commande
      (forme moins connue, verifiee par simulation avant integration ici).
    - 'RL'/'RLE' : (2*Vmax/pi)*cos(alpha) -- candidate SEULEMENT, valable
      UNIQUEMENT si la conduction est confirmee continue par simulation
      (voir simulate_rectifier -- is_discontinuous). Retourne ici comme
      "candidat a verifier", jamais comme valeur finale sans confirmation.
    """
    vmax = ve_rms * np.sqrt(2)
    alpha_rad = np.radians(alpha_deg) if rectifier_mode == "commande" else 0.0

    if load_type == "R":
        confiance = "haute (resultat standard)" if rectifier_mode == "non_commande" else "moyenne (verifiee par simulation)"
        return (vmax / np.pi) * (1 + np.cos(alpha_rad)), "(Vmax/pi)*(1+cos(alpha))", confiance

    # RL / RLE : candidate CCM uniquement, applicabilite decidee par
    # l'appelant en fonction du regime detecte par simulation.
    return (2 * vmax / np.pi) * np.cos(alpha_rad), "(2*Vmax/pi)*cos(alpha)", "candidate CCM (a confirmer par simulation)"
