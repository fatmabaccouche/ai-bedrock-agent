import re


def suggere_causes_solutions(analysis_result: dict) -> list:
    """Suggere des causes probables et verifications, selon une logique
    deterministe codee en dur (pas via le LLM) -- meme principe que
    suggere_solution() dans app/tools/electronics/cem/cem_study.py.

    analysis_result attendu avec des cles optionnelles :
      - "n_anomalies": int (nombre d'anomalies detectees, 0 ou absent si non applicable)
      - "trend_label": str ("croissante"/"decroissante"/"stable", absent si non applicable)
      - "unit": str (unite de mesure optionnelle, ex: 'V', '°C')
    Retourne une liste de suggestions (vide si rien de notable a signaler).
    """
    suggestions = []

    n_anom = analysis_result.get("n_anomalies", 0)
    if n_anom and n_anom > 0:
        suggestions.extend([
            "Verifier les connexions et le cablage du capteur",
            "Verifier la stabilite de l'alimentation electrique du capteur",
            "Interference electromagnetique possible a proximite -- si les "
            "anomalies sont periodiques ou coincident avec la mise en marche "
            "d'un equipement proche (moteur, variateur), utiliser cem_checker "
            "ou etude_compatibilite pour verifier",
            "Choc mecanique ou vibration externe si le capteur est de type "
            "position/acceleration",
        ])

    trend_label = analysis_result.get("trend_label")
    if trend_label in ("croissante", "decroissante"):
        unit_lower = (analysis_result.get("unit") or "").strip().lower()
        # Tokenise en mots complets (separes par espace/ponctuation/°) plutot
        # qu'un test de sous-chaine sur toute la chaine -- "cm"/"cd" restent un
        # seul token (pas de faux positif), mais une unite composee comme
        # "degres Celsius" ou "deg C" est bien reconnue via son token "celsius"/
        # "c", ce qu'une comparaison d'egalite stricte sur la chaine entiere
        # aurait manque.
        tokens = re.findall(r"[a-z]+", unit_lower.replace("°", " "))
        temp_tokens = {"c", "celsius", "f", "fahrenheit", "k", "kelvin", "degc", "degf", "degk"}
        volt_tokens = {"v", "volt", "volts", "mv", "millivolt"}
        is_temp = any(t in temp_tokens for t in tokens) or "temp" in unit_lower
        is_volt = any(t in volt_tokens for t in tokens)

        if trend_label == "croissante" and is_temp:
            suggestions.append(
                "Derive thermique possible, verifier le refroidissement ou une "
                "source de chaleur a proximite"
            )
        elif trend_label == "decroissante" and is_volt:
            suggestions.append(
                "Possible decharge de batterie si le capteur est sans fil/autonome"
            )
        else:
            suggestions.append(
                "Derive de calibration possible, envisager un recalibrage du "
                "capteur ; usure mecanique si le capteur est electromecanique"
            )

    return suggestions


def format_causes_section(causes: list) -> str:
    if not causes:
        return ""
    return "\n\nCauses probables et verifications suggerees :\n" + "\n".join(
        f"- {c}" for c in causes
    )
