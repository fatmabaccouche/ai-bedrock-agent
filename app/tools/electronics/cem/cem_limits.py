# ==========================
# LIMITES CEM (EN 55032 / CISPR 22)
# ==========================

# Ces tables representent les limites Classe A/B communes a EN 55032 et
# CISPR 22 (memes gabarits pour les emissions conduites/rayonnees). Aucune
# autre norme (ex: EN 55011, dont les limites ISM sont reellement differentes)
# n'est representee ici -- ne jamais accepter une valeur de `standard` hors de
# cette liste sans ajouter sa propre table, sous peine de renvoyer un verdict
# associe a tort a une norme jamais realement verifiee.
NORMES_SUPPORTEES = ["EN55032", "CISPR22"]


def norme_est_valide(standard: str) -> bool:
    """Verifie que `standard` correspond a une norme supportee. Tolere un
    suffixe annotatif apres le nom de la norme (ex: 'EN55032 [MODE SIMULATION
    — DONNEES SYNTHETIQUES]', utilise par scpi_sweep_request pour etiqueter
    les mesures simulees) -- seul le PREFIXE doit correspondre exactement a
    une norme de NORMES_SUPPORTEES, pas le nom complet."""
    s = standard.strip().upper()
    return any(s.startswith(norme) for norme in NORMES_SUPPORTEES)

# Format : (freq_min_MHz, freq_max_MHz, limite_classe_A_dBuV, limite_classe_B_dBuV)
#
# SIMPLIFICATION CONNUE ET ASSUMEE (documentee le 2026-09-14 apres
# verification valeur par valeur contre le support de cours reel,
# docs/cem_cours/chap1_introduction_cem.md) : pour la Classe B, bande
# 0,15-0,50 MHz, la vraie limite EN55022/CISPR22 decroit LINEAIREMENT avec
# le logarithme de la frequence (66 dBuV a 0,15 MHz jusqu'a 56 dBuV a
# 0,50 MHz), ce n'est pas une valeur constante. Le code ci-dessous utilise
# 66 (constante) sur toute la bande -- exact seulement a 0,15 MHz, trop
# permissif au-dela (jusqu'a 0,50 MHz ou la vraie limite est 56). Ecart
# signale explicitement a l'utilisatrice, qui a choisi de le documenter
# ici plutot que de le corriger -- ne pas "corriger" cette valeur sans
# nouvelle confirmation explicite.
LIMITES_CONDUITES = [
    (0.15,  0.50,  79, 66),
    (0.50,  5.00,  73, 56),
    (5.00,  30.0,  73, 60),
]

# Format : (freq_min_MHz, freq_max_MHz, limite_classe_A_dBuVm, limite_classe_B_dBuVm)
LIMITES_RAYONNEES = [
    (30,   230,  40, 30),
    (230, 1000,  47, 37),
]


def get_limite_conduite(freq_mhz: float, classe: str) -> float:
    """Retourne la limite d'emission conduite en dBµV pour une frequence donnee."""
    # EDGE CASE CONNU ET ASSUME (documente le 2026-09-14) : le cours precise
    # que la limite INFERIEURE doit s'appliquer exactement a la frequence de
    # transition. Comme les bandes ci-dessus ont des bornes inclusives des
    # deux cotes, a freq_mhz=0.50 MHz pile, cette boucle retourne la valeur
    # de la PREMIERE bande (79/66) au lieu de la bande suivante (73/56, la
    # valeur inferieure attendue par le cours a cette frequence exacte).
    # Cas limite improbable en pratique (mesure a exactement 0.500000 MHz) --
    # signale a l'utilisatrice, non corrige a sa demande.
    for fmin, fmax, lim_a, lim_b in LIMITES_CONDUITES:
        if fmin <= freq_mhz <= fmax:
            return lim_a if classe.upper() == "A" else lim_b
    return None


def get_limite_rayonnee(freq_mhz: float, classe: str) -> float:
    """Retourne la limite d'emission rayonnee en dBµV/m pour une frequence donnee."""
    for fmin, fmax, lim_a, lim_b in LIMITES_RAYONNEES:
        if fmin <= freq_mhz <= fmax:
            return lim_a if classe.upper() == "A" else lim_b
    return None
