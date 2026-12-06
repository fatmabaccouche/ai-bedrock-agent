import numpy as np

# ==========================================================================
# HACHEURS (buck / boost / buck_boost) -- moteur de calcul + simulation.
#
# UNIQUEMENT les versions non-reversibles / 1 quadrant sont couvertes
# (hacheur serie, parallele, a stockage inductif). Les versions reversibles
# / 4 quadrants sont EXPLICITEMENT hors scope (convention de quadrants a
# confirmer avec des supports de cours pas encore fournis).
#
# Toutes les formules fermees ci-dessous ont ete VERIFIEES par simulation
# temporelle (integration RK4 des equations d'etat sur plusieurs periodes de
# decoupage jusqu'a regime etabli) avant d'etre retenues -- voir le rapport
# de tache pour le detail. Un ecart reel a ete trouve et corrige (voir
# _delta_vs_formula ci-dessous).
# ==========================================================================

VALID_TOPOLOGIES = ["buck", "boost", "buck_boost"]
VALID_LOAD_TYPES = ["RLE", "R_LC_filtre"]

# Ripple cible par defaut pour suggerer une valeur de L quand elle n'est pas
# fournie (10-20% du courant moyen dans L est une plage usuelle en
# electronique de puissance pour rester en conduction continue avec une
# marge raisonnable -- 20% retenu ici, valeur documentee, pas une regle
# universelle).
DEFAULT_RIPPLE_TARGET = 0.20


# --------------------------------------------------------------------
# Modele de charge RLE -- NOTE DE MODELISATION IMPORTANTE (a documenter
# dans la sortie de l'outil, pas seulement ici) :
#
# Pour 'buck', inductance_h EST directement l'inductance de la charge
# (typiquement l'inductance propre d'induit d'un moteur a courant continu) :
# aucune inductance de lissage separee n'est modelisee, cas standard et sans
# ambiguite (le hacheur serie alimentant un moteur a courant continu est LE
# montage pedagogique classique pour ce cas).
#
# Pour 'boost' et 'buck_boost', la topologie exige structurellement sa
# propre inductance (chargee directement depuis Ve pendant la fermeture de
# l'interrupteur, independamment de la charge -- c'est ce que les formules
# d'ondulation donnees decrivent sans ambiguite). Le schema d'entree ne
# fournissant qu'UNE seule valeur d'inductance, inductance_h est traitee ici
# comme l'inductance PROPRE du hacheur, et la charge RLE (R, E) est placee
# directement apres la diode, SANS condensateur de filtrage. Consequence
# physique reelle (pas un artefact de modelisation) : le courant de charge
# est alors NUL pendant la phase ou l'interrupteur est ferme (la diode
# bloque, isolant la charge), et ne circule que pendant la phase ou la
# diode conduit -- courant de charge intrinsequement discontinu par
# construction pour ces 2 topologies sans condensateur. Ceci est signale
# explicitement dans la sortie de l'outil (pas cache), avec la recommandation
# usuelle qu'un moteur reel a besoin d'un filtrage supplementaire avec ces
# topologies pour un fonctionnement lisse.
# --------------------------------------------------------------------


def _deriv_rle(topology, phase, iL, ve, r, e, l):
    if topology == "buck":
        if phase == "on":
            return (ve - r * iL - e) / l
        return (-r * iL - e) / l
    if topology == "boost":
        if phase == "on":
            return ve / l
        return (ve - r * iL - e) / l
    # buck_boost
    if phase == "on":
        return ve / l
    return -(r * iL + e) / l


def _deriv_r_lc(topology, phase, iL, vC, ve, r, c, l):
    if topology == "buck":
        diL = (ve - vC) / l if phase == "on" else (-vC) / l
        dvC = (iL - vC / r) / c
        return diL, dvC
    # boost / buck_boost : diode bloque pendant ON -> L charge de Ve seul,
    # C se decharge sur R seul (pas d'apport du cote L)
    if phase == "on":
        diL = ve / l
        dvC = (-vC / r) / c
    else:
        diL = (ve - vC) / l if topology == "boost" else (-vC) / l
        dvC = (iL - vC / r) / c
    return diL, dvC


def simulate_chopper(
    topology: str, load_type: str, ve: float, alpha: float, f: float,
    l: float, r: float, e: float = 0.0, c: float = None,
    n_periods: int = 250, steps_per_phase: int = 150,
):
    """Simule le hacheur (integration RK4 des equations d'etat) sur
    n_periods periodes de decoupage et extrait les grandeurs en regime
    etabli (derniere periode). Retourne aussi les series temporelles de la
    derniere periode pour trace graphique.

    Le courant est clampe a 0 (diode ideale, pas de conduction inverse) --
    detecte donc naturellement la conduction discontinue (DCM).
    """
    T = 1.0 / f
    t_on = alpha * T
    t_off = (1 - alpha) * T
    dt_on = t_on / steps_per_phase
    dt_off = t_off / steps_per_phase
    is_rle = load_type == "RLE"

    iL, vC = 0.0, 0.0
    iL_hist, vC_hist, t_hist = [], [], []

    def deriv(phase, iL, vC):
        if is_rle:
            return _deriv_rle(topology, phase, iL, ve, r, e, l), 0.0
        return _deriv_r_lc(topology, phase, iL, vC, ve, r, c, l)

    def rk4_step(iL, vC, phase, dt):
        k1 = deriv(phase, iL, vC)
        k2 = deriv(phase, iL + dt / 2 * k1[0], vC + dt / 2 * k1[1])
        k3 = deriv(phase, iL + dt / 2 * k2[0], vC + dt / 2 * k2[1])
        k4 = deriv(phase, iL + dt * k3[0], vC + dt * k3[1])
        iL_new = iL + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        vC_new = vC + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        if iL_new < 0:
            iL_new = 0.0
        return iL_new, vC_new

    t = 0.0
    for p in range(n_periods):
        is_last = p == n_periods - 1
        for _ in range(steps_per_phase):
            iL, vC = rk4_step(iL, vC, "on", dt_on)
            t += dt_on
            if is_last:
                iL_hist.append(iL)
                vC_hist.append(vC)
                t_hist.append(t)
        for _ in range(steps_per_phase):
            iL, vC = rk4_step(iL, vC, "off", dt_off)
            t += dt_off
            if is_last:
                iL_hist.append(iL)
                vC_hist.append(vC)
                t_hist.append(t)

    iL_hist = np.array(iL_hist)
    vC_hist = np.array(vC_hist)
    t_hist = np.array(t_hist) - t_hist[0]

    return {
        "iL_avg": float(iL_hist.mean()),
        "iL_min": float(iL_hist.min()),
        "iL_max": float(iL_hist.max()),
        "delta_iL": float(iL_hist.max() - iL_hist.min()),
        "vC_avg": float(vC_hist.mean()) if not is_rle else None,
        "delta_vC": float(vC_hist.max() - vC_hist.min()) if not is_rle else None,
        "t_hist": t_hist,
        "iL_hist": iL_hist,
        "vC_hist": vC_hist if not is_rle else None,
        "is_discontinuous": bool(iL_hist.min() <= 1e-9 * max(iL_hist.max(), 1e-9)),
    }


def _vs_formula(topology: str, ve: float, alpha: float) -> float:
    if topology == "buck":
        return alpha * ve
    if topology == "boost":
        return ve / (1 - alpha)
    return ve * alpha / (1 - alpha)  # buck_boost (magnitude ; polarite inversee reelle)


def _delta_il_formula(topology: str, ve: float, alpha: float, f: float, l: float) -> float:
    T = 1.0 / f
    if topology == "buck":
        return ve * alpha * (1 - alpha) * T / l
    return ve * alpha * T / l  # boost, buck_boost


def _l_crit_formula(topology: str, alpha: float, r: float, f: float) -> float:
    if topology == "buck":
        return (1 - alpha) * r / (2 * f)
    if topology == "boost":
        return (1 - alpha) ** 2 * alpha * r / (2 * f)
    return (1 - alpha) ** 2 * r / (2 * f)  # buck_boost


def _delta_vs_formula(topology: str, vs: float, alpha: float, f: float, r: float, c: float, delta_iL: float) -> float:
    """Ondulation de tension de sortie (R_LC_filtre uniquement).

    ECART TROUVE ET CORRIGE PAR VERIFICATION NUMERIQUE (voir rapport de
    tache) : la formule delta_Vs = delta_iL/(8*f*C) initialement proposee
    est LA FORMULE STANDARD DU BUCK (ondulation triangulaire du courant
    d'inductance chargeant/dechargeant C de facon symetrique) -- verifiee
    correcte pour 'buck' (ecart < 0.2% vs simulation), mais FAUSSE pour
    'boost'/'buck_boost' (ecart mesure de 165% a 584% vs simulation),
    car pour ces 2 topologies, le condensateur ne se charge QUE pendant la
    conduction de la diode et se decharge sur R SEUL pendant la fermeture
    de l'interrupteur (la diode bloque) -- mecanisme physique different,
    pas une simple ondulation triangulaire. Formule corrigee, derivee de la
    decharge de C sur R pendant la duree alpha*T ou la diode est bloquee :
    delta_Vs = (Vs/R) * alpha / (f*C) -- verifiee (ecart < 3% vs simulation
    sur plusieurs cas testes).
    """
    if topology == "buck":
        return delta_iL / (8 * f * c)
    return (vs / r) * alpha / (f * c)


def compute_formulas(topology: str, load_type: str, ve: float, alpha: float, f: float, l: float, r: float, c: float = None):
    vs = _vs_formula(topology, ve, alpha)
    delta_iL = _delta_il_formula(topology, ve, alpha, f, l)
    l_crit = _l_crit_formula(topology, alpha, r, f)
    delta_vs = None
    if load_type == "R_LC_filtre" and c:
        delta_vs = _delta_vs_formula(topology, vs, alpha, f, r, c, delta_iL)
    return {"vs": vs, "delta_iL": delta_iL, "l_crit": l_crit, "delta_vs": delta_vs}


def suggest_inductance(topology: str, load_type: str, ve: float, alpha: float, f: float, r: float, e: float = 0.0,
                        ripple_target: float = DEFAULT_RIPPLE_TARGET) -> float:
    """Suggere une valeur de L pour un ondulation cible (defaut 20% du
    courant moyen dans L), a partir d'une estimation du courant moyen :
    - R_LC_filtre : bilan de puissance ideal Pin=Pout par topologie.
    - RLE : (Vs_moyen - E) / R (loi d'Ohm sur la charge en moyenne).
    Valeur indicative pour demarrer un dimensionnement, pas une valeur
    finale garantie -- l'ondulation reelle est de toute facon recalculee et
    validee par simulation avec la valeur (suggeree ou fournie par
    l'utilisateur) effectivement utilisee.
    """
    vs = _vs_formula(topology, ve, alpha)
    if load_type == "RLE":
        iL_avg_est = max((vs - e) / r, 1e-6)
    else:
        if topology == "buck":
            iL_avg_est = vs / r
        elif topology == "boost":
            iL_avg_est = ve / ((1 - alpha) ** 2 * r)
        else:
            iL_avg_est = ve * alpha ** 2 / ((1 - alpha) ** 2 * r)
        iL_avg_est = max(iL_avg_est, 1e-6)

    T = 1.0 / f
    target_delta_iL = ripple_target * iL_avg_est
    if topology == "buck":
        l = ve * alpha * (1 - alpha) * T / target_delta_iL
    else:
        l = ve * alpha * T / target_delta_iL
    return l


def alpha_from_vs_target(topology: str, ve: float, vs_target: float) -> float:
    """Inverse la formule Vs_moyen(alpha) pour trouver alpha a partir d'une
    tension de sortie visee. Leve ValueError si hors plage physique."""
    vs_target = abs(vs_target)
    if topology == "buck":
        alpha = vs_target / ve
    elif topology == "boost":
        alpha = 1 - ve / vs_target
    else:  # buck_boost
        alpha = vs_target / (ve + vs_target)
    if not (0.0 < alpha < 1.0):
        raise ValueError(
            f"vs_target_v={vs_target} irrealisable pour topology='{topology}' avec ve_v={ve} "
            f"(alpha calcule = {alpha:.4f}, doit etre strictement entre 0 et 1)."
        )
    return alpha
