import numpy as np
from app.tools.electronics.power_converters.smps_engine import _run_until_converged

# ==========================================================================
# HACHEUR REVERSIBLE EN COURANT (2 quadrants) et HACHEUR EN PONT (4 quadrants,
# commande BIPOLAIRE uniquement).
#
# CONVENTION UTILISEE ICI -- standard mais PAS verifiee contre un cours
# specifique, a corriger facilement si le cours de l'utilisateur differe
# (plan V-I, sens trigonometrique depuis Quadrant I) :
#   Quadrant I   : V>0, I>0 (traction / marche avant)
#   Quadrant II  : V>0, I<0 (freinage regeneratif, meme polarite tension)
#   Quadrant III : V<0, I<0 (traction sens inverse)
#   Quadrant IV  : V<0, I>0 (freinage regeneratif sens inverse)
# 2 quadrants = I et II uniquement (reversible en courant, PAS en tension --
# Vmoy reste dans [0, Ve]). 4 quadrants = les 4, via pont complet bipolaire.
#
# DIFFERENCE STRUCTURELLE avec chopper_designer (IMPORTANTE) : les 2
# topologies ici utilisent des paires interrupteur+diode antiparallele
# COMPLEMENTAIRES (jamais toutes les deux bloquees) -- quel que soit le signe
# du courant, l'un des deux (transistor ou sa diode) conduit TOUJOURS. La
# tension de sortie ne depend donc QUE de la commande (le rapport cyclique),
# JAMAIS du courant -- pas de notion de conduction discontinue ici, a la
# difference du hacheur simple a diode unique. Verifie explicitement par
# simulation (voir tests) : le courant traverse zero sans que v_load change
# de comportement a cet instant.
#
# Formules Vmoy et delta_iL verifiees par simulation (voir rapport de
# tache) : toutes exactes (ecart <0.01%, y compris le facteur 2 du 4
# quadrants, qui s'est avere CORRECT cette fois -- contrairement au facteur 2
# errone trouve precedemment pour delta_Vs boost/buck-boost). Point non
# anticipe verifie separement : la convention initialement envisagee
# ("E negatif -> quadrant II") s'est averee FAUSSE a la verification -- c'est
# une valeur de E POSITIVE et superieure a Vmoy qui produit un courant
# negatif (quadrant II), pas une valeur negative. Documente et corrige ici.
# ==========================================================================

VALID_TOPOLOGIES = ["2_quadrants", "4_quadrants"]
DEFAULT_RIPPLE_TARGET = 0.20


def simulate_reversible(topology: str, ve: float, alpha: float, f: float, r: float, l: float,
                         e: float = 0.0, n_periods: int = 200, steps_per_period: int = 400):
    """Simule le hacheur reversible : v_load(t) determine PUREMENT par le
    minuteur PWM (alpha*T a Ve ou -Ve/0, le reste a 0 ou -Ve selon la
    topologie), jamais par le signe du courant -- voir note de module.
    Pas de temps UNIQUE sur toute la periode (pas un pas different par phase)
    pour que la moyenne temporelle des echantillons soit correcte quel que
    soit alpha (bug trouve et corrige pendant la verification : des pas
    differents par phase ON/OFF avec le meme nombre d'echantillons chacun
    rendent une moyenne simple faussee des que alpha != 0.5)."""
    T = 1.0 / f
    dt = T / steps_per_period
    v_off = 0.0 if topology == "2_quadrants" else -ve

    i = 0.0
    i_hist, vload_hist, t_hist = [], [], []

    def deriv(i_val, v_load):
        return (v_load - r * i_val - e) / l

    def rk4(i0, v_load, dt):
        k1 = deriv(i0, v_load)
        k2 = deriv(i0 + dt / 2 * k1, v_load)
        k3 = deriv(i0 + dt / 2 * k2, v_load)
        k4 = deriv(i0 + dt * k3, v_load)
        return i0 + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    t = 0.0
    for p in range(n_periods):
        is_last = p == n_periods - 1
        for _ in range(steps_per_period):
            t_in_period = t % T
            v_load = ve if t_in_period < alpha * T else v_off
            i = rk4(i, v_load, dt)
            t += dt
            if is_last:
                i_hist.append(i)
                vload_hist.append(v_load)
                t_hist.append(t)

    i_hist = np.array(i_hist)
    vload_hist = np.array(vload_hist)
    t_hist = np.array(t_hist) - t_hist[0]

    return {
        "vC_avg": float(vload_hist.mean()),
        "delta_vC": float(vload_hist.max() - vload_hist.min()),
        "delta_iL": float(i_hist.max() - i_hist.min()),
        "i_avg": float(i_hist.mean()),
        "i_rms": float(np.sqrt(np.mean(i_hist ** 2))),
        "i_min": float(i_hist.min()),
        "i_max": float(i_hist.max()),
        "t_hist": t_hist, "i_hist": i_hist, "vload_hist": vload_hist,
    }


def simulate_reversible_converged(topology, ve, alpha, f, r, l, e=0.0):
    """Reutilise la detection de convergence adaptative de smps_engine.py."""
    return _run_until_converged(
        lambda n_periods: simulate_reversible(topology, ve, alpha, f, r, l, e=e, n_periods=n_periods),
    )


def compute_formulas(topology: str, ve: float, alpha: float, f: float, l: float):
    T = 1.0 / f
    if topology == "2_quadrants":
        vmoy = alpha * ve
        delta_il = ve * alpha * (1 - alpha) * T / l
    else:
        vmoy = ve * (2 * alpha - 1)
        delta_il = 2 * ve * alpha * (1 - alpha) * T / l
    return vmoy, delta_il


def suggest_inductance(topology: str, ve: float, alpha: float, f: float, r: float, e: float = 0.0,
                        ripple_target: float = DEFAULT_RIPPLE_TARGET) -> float:
    """Suggere L pour une ondulation cible (~20% du courant moyen dans L),
    estime via i_avg=(Vmoy-E)/R (loi d'Ohm en moyenne, meme principe que les
    autres outils du module)."""
    vmoy, _ = compute_formulas(topology, ve, alpha, f, 1.0)  # L=1 placeholder, non utilise pour vmoy
    i_avg_est = (vmoy - e) / r
    i_avg_est = i_avg_est if abs(i_avg_est) > 1e-6 else 1e-6
    T = 1.0 / f
    target_delta = ripple_target * abs(i_avg_est)
    factor = 1.0 if topology == "2_quadrants" else 2.0
    return factor * ve * alpha * (1 - alpha) * T / target_delta


def detect_quadrants(vload_hist: np.ndarray, i_hist: np.ndarray, tol: float = 1e-9):
    """Determine le(s) quadrant(s) EFFECTIVEMENT visite(s) sur le cycle
    simule, a partir du signe REEL instantane de v_load et i (jamais suppose
    depuis les parametres d'entree). Retourne un set de labels ('I','II',
    'III','IV') et la fraction de temps passee dans chacun."""
    v_thresh = tol * max(np.abs(vload_hist).max(), 1.0)
    i_thresh = tol * max(np.abs(i_hist).max(), 1.0)
    mask_valid = np.abs(vload_hist) > v_thresh  # exclut v_load=0 (pas de quadrant defini)

    quadrants = np.full(len(vload_hist), "", dtype=object)
    q1 = mask_valid & (vload_hist > 0) & (i_hist > i_thresh)
    q2 = mask_valid & (vload_hist > 0) & (i_hist < -i_thresh)
    q3 = mask_valid & (vload_hist < 0) & (i_hist < -i_thresh)
    q4 = mask_valid & (vload_hist < 0) & (i_hist > i_thresh)
    quadrants[q1] = "I"
    quadrants[q2] = "II"
    quadrants[q3] = "III"
    quadrants[q4] = "IV"

    n_total = len(vload_hist)
    fractions = {}
    for label, mask in [("I", q1), ("II", q2), ("III", q3), ("IV", q4)]:
        frac = float(mask.sum()) / n_total
        if frac > 0:
            fractions[label] = frac
    return fractions
