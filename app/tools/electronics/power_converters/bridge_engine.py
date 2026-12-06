from app.tools.electronics.power_converters.chopper_engine import (
    compute_formulas as _buck_compute_formulas,
    simulate_chopper as _buck_simulate,
)
from app.tools.electronics.power_converters.smps_engine import (
    _run_until_converged,
    DEFAULT_RIPPLE_TARGET,
)

# ==========================================================================
# ALIMENTATIONS A DECOUPAGE ISOLEES A TRANSFORMATEUR EXCITE DES 2 COTES
# (push-pull, demi-pont, pont complet -- commande symetrique D<0.5 par
# interrupteur, dead-time entre chaque impulsion).
#
# CE QUI EST GENUINEMENT NOUVEAU vs smps_isolated_designer (Forward) : le
# primaire alterne entre deux valeurs de tension (au lieu d'un simple ON/OFF)
# -- mais cote FILTRE DE SORTIE, le mecanisme reste EXACTEMENT celui d'un
# buck (deja verifie dans chopper_engine.py). Verifie par simulation (voir
# rapport de tache) que le secondaire redresse de ces 3 topologies EQUIVAUT
# EXACTEMENT (ecart <0.01%) a un buck classique fonctionnant a :
#   - frequence DOUBLEE (2*switching_freq_hz) -- confirme le point souleve
#     dans la demande (2 impulsions par periode primaire, pas 1) ;
#   - rapport cyclique DOUBLE (2*D) -- le filtre "voit" les 2 impulsions de
#     duree D*T chacune comme une seule impulsion de duree 2*D*(T/2) dans sa
#     propre periode T/2.
# D'ou la reutilisation DIRECTE du moteur buck deja teste/valide
# (chopper_engine.py), plutot que d'ecrire un nouveau moteur de simulation --
# comme demande explicitement.
#
# Vs_moyen : verifie exact (ecart 0.000%) pour les 3 topologies :
#   - push_pull et pont_complet : Vs = 2*n*Ve*D (meme excursion primaire
#     +-Ve, verifie INDEPENDAMMENT pour pont_complet malgre la ressemblance
#     structurelle avec push-pull -- voir rapport, meme forme d'onde
#     secondaire dans les 2 cas justifie la meme formule, pas une simple
#     supposition par analogie).
#   - demi_pont : Vs = n*Ve*D (excursion primaire +-Ve/2, moitie de
#     push-pull/pont_complet -- facteur 1 au lieu de 2, coherent).
#
# Contrainte D<0.5 (par interrupteur) : necessaire pour les 3 topologies afin
# d'eviter le chevauchement des impulsions (pas assez de temps dans une
# demi-periode T/2 pour D*T si D>=0.5) -- rejetee explicitement, comme pour
# Forward.
#
# HORS SCOPE explicite (connu, volontairement non modelise) :
#   - Desequilibre de flux (push-pull) : transformateur suppose ideal et
#     parfaitement symetrique -- un desequilibre reel des volts-secondes
#     entre les 2 moities causerait un risque de saturation du noyau, non
#     modelise ici.
#   - Temps mort / anti-chevauchement (demi-pont, pont complet) : necessaire
#     en pratique pour eviter un court-circuit direct de Ve, commutation
#     ideale instantanee supposee ici.
#   - Inductance de fuite, snubbers : meme limite deja documentee pour le
#     flyback (smps_isolated_designer), s'applique ici aussi.
# ==========================================================================

VALID_TOPOLOGIES = ["push_pull", "demi_pont", "pont_complet"]


def primary_amplitude(topology: str, ve: float, n: float) -> float:
    """Amplitude de la tension secondaire (V_amp = n * tension primaire
    effective) pendant une impulsion de conduction :
    - push_pull / pont_complet : excursion primaire complete +-Ve -> n*Ve.
    - demi_pont : excursion primaire +-Ve/2 -> n*Ve/2.
    """
    if topology == "demi_pont":
        return n * ve / 2.0
    return n * ve


def compute_formulas(topology: str, ve: float, d: float, f: float, l: float, r: float, n: float, c: float):
    """Reutilise directement les formules buck deja verifiees
    (chopper_engine.compute_formulas), appliquees a l'equivalent
    (V_amp, 2*D, 2*f) -- voir note de module."""
    v_amp = primary_amplitude(topology, ve, n)
    return _buck_compute_formulas("buck", "R_LC_filtre", v_amp, 2 * d, 2 * f, l, r, c)


def simulate_converged(topology: str, ve: float, d: float, f: float, l: float, r: float, n: float, c: float):
    """Reutilise directement le moteur de simulation buck deja verifie
    (chopper_engine.simulate_chopper), avec detection de convergence
    adaptative (smps_engine._run_until_converged) plutot qu'un nombre de
    periodes fixe -- ce module peut avoir des constantes de temps plus
    longues que celles pour lesquelles chopper_designer avait ete calibre."""
    v_amp = primary_amplitude(topology, ve, n)
    return _run_until_converged(
        lambda n_periods: _buck_simulate(
            "buck", "R_LC_filtre", v_amp, 2 * d, 2 * f, l, r, c=c, n_periods=n_periods,
        ),
    )


def suggest_inductance(topology: str, ve: float, d: float, f: float, r: float, n: float,
                        ripple_target: float = DEFAULT_RIPPLE_TARGET) -> float:
    """Suggere L pour une ondulation cible (~20%), meme principe que les
    autres outils du module -- reutilise l'estimation de courant moyen du
    buck equivalent (iL_avg = Vs/R)."""
    v_amp = primary_amplitude(topology, ve, n)
    vs = v_amp * 2 * d
    iL_avg_est = max(vs / r, 1e-6)
    T_eff = 1.0 / (2 * f)
    target_delta = ripple_target * iL_avg_est
    return v_amp * (2 * d) * (1 - 2 * d) * T_eff / target_delta


def duty_cycle_from_vs_target(topology: str, ve: float, vs_target: float, n: float) -> float:
    """Inverse la formule Vs_moyen(D) pour trouver D. Leve ValueError si
    D>=0.5 (chevauchement impossible) ou hors plage."""
    vs_target = abs(vs_target)
    v_amp = primary_amplitude(topology, ve, n)
    d = vs_target / (2 * v_amp)
    if not (0.0 < d < 0.5):
        raise ValueError(
            f"vs_target_v={vs_target} irrealisable pour topology='{topology}' avec ve_v={ve}, "
            f"turns_ratio={n} (D calcule = {d:.4f}, doit etre strictement entre 0 et 0.5 -- "
            f"D>=0.5 causerait un chevauchement des impulsions, physiquement impossible avec "
            f"ce schema de commande)."
        )
    return d
