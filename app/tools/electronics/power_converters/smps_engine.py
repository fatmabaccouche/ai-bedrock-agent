import numpy as np
from app.tools.electronics.power_converters.chopper_engine import simulate_chopper

# ==========================================================================
# ALIMENTATIONS A DECOUPAGE ISOLEES (flyback / forward) -- moteur de calcul.
#
# Modele : transformateur ideal + inductance magnetisante ramenee au primaire
# (flyback) ou transfert direct + filtre LC secondaire (forward). Toutes les
# formules ci-dessous ont ete VERIFIEES par simulation temporelle (RK4)
# AVANT d'etre retenues -- regle permanente pour ce module (voir rapport de
# tache). Un ecart reel a ete trouve pendant la verification, PAS dans une
# formule mais dans le nombre de periodes de simulation necessaires pour
# converger : Lm (flyback) et le filtre LC (forward) peuvent avoir des
# constantes de temps nettement plus longues que celles de chopper_designer,
# necessitant largement plus de 250 periodes pour un regime etabli fiable --
# d'ou la detection de convergence adaptative ci-dessous (_run_until_converged),
# plutot qu'un nombre de periodes fixe.
#
# Limite explicite (Flyback) : transformateur ideal, inductance de FUITE non
# modelisee -- en conception reelle, la fuite cause un pic de tension au
# blocage necessitant un snubber RCD ou un clamp actif, non couvert ici.
# ==========================================================================

VALID_TOPOLOGIES = ["flyback", "forward"]

DEFAULT_RIPPLE_TARGET = 0.20


def simulate_flyback(ve, d, f, lm, r, n, c, n_periods, steps_per_phase=150):
    """Simule un flyback (magnetisante ramenee au primaire, transfo ideal).
    ON : Lm*dImag/dt = Ve ; secondaire isole (diode bloquee), C se decharge
    sur R seul. OFF : Lm*dImag/dt = -(Vs/n) ; secondaire conduit,
    I_sec = Imag/n alimente C||R. Retourne aussi les series temporelles de
    la derniere periode simulee pour trace graphique."""
    T = 1.0 / f
    t_on, t_off = d * T, (1 - d) * T
    dt_on, dt_off = t_on / steps_per_phase, t_off / steps_per_phase

    imag, vc = 0.0, 0.0
    imag_hist, vc_hist, t_hist = [], [], []

    def deriv_on(imag, vc):
        return ve / lm, (-vc / r) / c

    def deriv_off(imag, vc):
        return (-(vc / n)) / lm, (imag / n - vc / r) / c

    def rk4(i0, v0, deriv, dt):
        k1 = deriv(i0, v0)
        k2 = deriv(i0 + dt / 2 * k1[0], v0 + dt / 2 * k1[1])
        k3 = deriv(i0 + dt / 2 * k2[0], v0 + dt / 2 * k2[1])
        k4 = deriv(i0 + dt * k3[0], v0 + dt * k3[1])
        i_new = i0 + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        v_new = v0 + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        if i_new < 0:
            i_new = 0.0
        return i_new, v_new

    t = 0.0
    for p in range(n_periods):
        is_last = p == n_periods - 1
        for _ in range(steps_per_phase):
            imag, vc = rk4(imag, vc, deriv_on, dt_on)
            t += dt_on
            if is_last:
                imag_hist.append(imag); vc_hist.append(vc); t_hist.append(t)
        for _ in range(steps_per_phase):
            imag, vc = rk4(imag, vc, deriv_off, dt_off)
            t += dt_off
            if is_last:
                imag_hist.append(imag); vc_hist.append(vc); t_hist.append(t)

    imag_hist = np.array(imag_hist)
    vc_hist = np.array(vc_hist)
    t_hist = np.array(t_hist) - t_hist[0]
    return {
        "iL_avg": float(imag_hist.mean()), "iL_min": float(imag_hist.min()),
        "iL_max": float(imag_hist.max()), "delta_iL": float(imag_hist.max() - imag_hist.min()),
        "vC_avg": float(vc_hist.mean()), "delta_vC": float(vc_hist.max() - vc_hist.min()),
        "t_hist": t_hist, "iL_hist": imag_hist, "vC_hist": vc_hist,
        "is_discontinuous": bool(imag_hist.min() <= 1e-9 * max(imag_hist.max(), 1e-9)),
    }


def _run_until_converged(sim_func, start_periods=300, max_periods=6000, tol=0.005, **kwargs):
    """Execute sim_func(n_periods=..., **kwargs) avec un nombre de periodes
    croissant (doublement) jusqu'a ce que vC_avg et delta_vC (grandeurs les
    plus sensibles a la convergence, verifie empiriquement) varient de moins
    de `tol` (relatif) par rapport a l'execution precedente, ou jusqu'a
    max_periods. Necessaire car Lm (flyback) ou le filtre LC (forward)
    peuvent avoir des constantes de temps nettement plus longues que celles
    deja rencontrees dans chopper_designer -- verifie que 250 periodes
    (suffisant pour buck/boost/buck-boost) pouvait laisser un ecart de
    plusieurs dizaines de % non converge pour ces topologies isolees."""
    n_periods = start_periods
    prev = None
    while True:
        result = sim_func(n_periods=n_periods, **kwargs)
        if prev is not None:
            vs_change = abs(result["vC_avg"] - prev["vC_avg"]) / max(abs(prev["vC_avg"]), 1e-9)
            dv_change = abs(result["delta_vC"] - prev["delta_vC"]) / max(abs(prev["delta_vC"]), 1e-9)
            if vs_change < tol and dv_change < tol:
                return result
        if n_periods >= max_periods:
            return result
        prev = result
        n_periods = min(n_periods * 2, max_periods)


def simulate_flyback_converged(ve, d, f, lm, r, n, c):
    return _run_until_converged(
        lambda n_periods: simulate_flyback(ve, d, f, lm, r, n, c, n_periods=n_periods),
    )


def simulate_forward_converged(ve, d, f, l, r, n, c):
    """Forward = filtre LC de sortie identique (dans sa forme) au buck deja
    verifie dans chopper_engine.py, avec Ve_effectif = n*Ve (tension
    redressee cote secondaire pendant la conduction) -- reutilise directement
    simulate_chopper('buck', ...) plutot que de dupliquer la logique deja
    validee. Verifie explicitement que cette reutilisation est numeriquement
    correcte pour ce cas (ecart < 1% une fois converge, voir rapport)."""
    ve_eff = n * ve
    return _run_until_converged(
        lambda n_periods: simulate_chopper(
            "buck", "R_LC_filtre", ve_eff, d, f, l, r, c=c, n_periods=n_periods,
        ),
    )


def compute_formulas_flyback(ve, d, f, lm, r, n, c):
    T = 1.0 / f
    vs = ve * n * d / (1 - d)
    delta_ilm = ve * d * T / lm
    delta_vs = (vs / r) * d / (f * c)
    # L_crit derive et verifie par simulation (bissection, ecart < 0.3% sur
    # plusieurs cas) -- PAS une formule devinee/supposee, voir rapport pour
    # la derivation complete (bilan de puissance Pin=Pout + condition
    # imag_min=0 a la limite CCM/DCM).
    l_crit = r * (1 - d) ** 2 / (2 * n ** 2 * f)
    return {"vs": vs, "delta_iL": delta_ilm, "delta_vs": delta_vs, "l_crit": l_crit}


def compute_formulas_forward(ve, d, f, l, r, n, c):
    ve_eff = n * ve
    T = 1.0 / f
    vs = ve_eff * d
    delta_il = (ve_eff - vs) * d * T / l
    delta_vs = delta_il / (8 * f * c)
    l_crit = (1 - d) * r / (2 * f)  # identique au buck (meme filtre LC, formule deja verifiee)
    return {"vs": vs, "delta_iL": delta_il, "delta_vs": delta_vs, "l_crit": l_crit}


def suggest_lm_flyback(ve, d, f, r, n, ripple_target=DEFAULT_RIPPLE_TARGET):
    """Suggere Lm pour une ondulation cible (~20% du courant magnetisant
    moyen), estime via bilan de puissance ideal Pin=Pout : imag_avg =
    Vs^2/(R*Ve*D)."""
    vs = ve * n * d / (1 - d)
    imag_avg_est = max(vs ** 2 / (r * ve * d), 1e-6)
    T = 1.0 / f
    target_delta = ripple_target * imag_avg_est
    return ve * d * T / target_delta


def suggest_l_forward(ve, d, f, r, n, ripple_target=DEFAULT_RIPPLE_TARGET):
    """Suggere L (filtre de sortie) pour une ondulation cible (~20% du
    courant de sortie moyen Vs/R) -- meme principe que le buck standard."""
    ve_eff = n * ve
    vs = ve_eff * d
    iL_avg_est = max(vs / r, 1e-6)
    T = 1.0 / f
    target_delta = ripple_target * iL_avg_est
    return (ve_eff - vs) * d * T / target_delta


def duty_cycle_from_vs_target(topology, ve, vs_target, n):
    vs_target = abs(vs_target)
    if topology == "flyback":
        d = vs_target / (ve * n + vs_target)
    else:  # forward
        d = vs_target / (ve * n)
    if not (0.0 < d < 1.0):
        raise ValueError(
            f"vs_target_v={vs_target} irrealisable pour topology='{topology}' avec ve_v={ve}, "
            f"turns_ratio={n} (D calcule = {d:.4f}, doit etre strictement entre 0 et 1)."
        )
    return d
