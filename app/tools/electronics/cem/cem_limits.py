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
