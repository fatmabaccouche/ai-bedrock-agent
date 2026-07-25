import io
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field
from langchain_core.tools import tool
import app.tools.python_tool as pt


# ==========================
# LIMITES CEM (EN 55032 / CISPR 22)
# ==========================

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


class CEMCheckerInput(BaseModel):
    emission_type: str = Field(
        description="Type d'emission : 'conduite' (150kHz-30MHz) ou 'rayonnee' (30MHz-1GHz)"
    )
    frequency_mhz: float = Field(
        description="Frequence de mesure en MHz (ex: 0.15 pour 150kHz, 100 pour 100MHz)"
    )
    measured_level: float = Field(
        description="Niveau mesure en dBµV (pour conduite) ou dBµV/m (pour rayonnee)"
    )
    equipment_class: str = Field(
        description="Classe de l'equipement : 'A' (industriel) ou 'B' (residentiel)"
    )
    standard: str = Field(
        default="EN55032",
        description="Norme de reference : 'EN55032', 'CISPR22', 'EN55011'"
    )


@tool(args_schema=CEMCheckerInput)
def cem_checker(
    emission_type: str,
    frequency_mhz: float,
    measured_level: float,
    equipment_class: str,
    standard: str = "EN55032",
) -> str:
    """
    Verifie la conformite CEM d'un equipement selon les normes EN 55032 / CISPR 22.
    Compare le niveau d'emission mesure avec les limites normatives.
    Retourne un verdict CONFORME ou NON CONFORME avec la marge et un graphique.
    Utiliser pour toute verification de conformite electromagnetique.
    """

    # Validation
    if emission_type not in ["conduite", "rayonnee"]:
        return (
            "ERREUR DE FORMAT : emission_type doit etre 'conduite' ou 'rayonnee'."
        )

    if equipment_class.upper() not in ["A", "B"]:
        return (
            "ERREUR DE FORMAT : equipment_class doit etre 'A' ou 'B'."
        )

    classe = equipment_class.upper()

    try:
        # Recuperer la limite normative
        if emission_type == "conduite":
            if not (0.15 <= frequency_mhz <= 30):
                return (
                    f"ERREUR : Pour les emissions conduites, la frequence doit etre "
                    f"entre 0.15 MHz et 30 MHz. Valeur recue : {frequency_mhz} MHz."
                )
            limite = get_limite_conduite(frequency_mhz, classe)
            unite = "dBµV"
            type_label = "Emission conduite"
        else:
            if not (30 <= frequency_mhz <= 1000):
                return (
                    f"ERREUR : Pour les emissions rayonnees, la frequence doit etre "
                    f"entre 30 MHz et 1000 MHz. Valeur recue : {frequency_mhz} MHz."
                )
            limite = get_limite_rayonnee(frequency_mhz, classe)
            unite = "dBµV/m"
            type_label = "Emission rayonnee"

        if limite is None:
            return (
                f"ERREUR : Aucune limite trouvee pour {frequency_mhz} MHz "
                f"en {emission_type}."
            )

        # Calcul de la marge
        marge = limite - measured_level
        conforme = marge >= 0

        # Verdict
        verdict = "CONFORME" if conforme else "NON CONFORME"
        marge_str = (
            f"+{marge:.1f} dB en dessous de la limite"
            if conforme
            else f"{abs(marge):.1f} dB au-dessus de la limite"
        )

        # Graphique
        plt.close("all")
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor('#1a1a1a')
        ax.set_facecolor('#141414')

        # Tracer les limites sur la plage de frequences
        if emission_type == "conduite":
            freqs = np.logspace(
                np.log10(0.15), np.log10(30), 500
            )
            limites_a = [get_limite_conduite(f, "A") for f in freqs]
            limites_b = [get_limite_conduite(f, "B") for f in freqs]
        else:
            freqs = np.logspace(
                np.log10(30), np.log10(1000), 500
            )
            limites_a = [get_limite_rayonnee(f, "A") for f in freqs]
            limites_b = [get_limite_rayonnee(f, "B") for f in freqs]

        ax.plot(freqs, limites_a, color='#f97316', linewidth=1.5,
                linestyle='--', label='Limite Classe A', alpha=0.7)
        ax.plot(freqs, limites_b, color='#6366f1', linewidth=1.5,
                linestyle='--', label='Limite Classe B', alpha=0.7)

        # Point de mesure
        color_point = '#22c55e' if conforme else '#ef4444'
        ax.scatter(
            [frequency_mhz], [measured_level],
            color=color_point, s=150, zorder=5,
            label=f'Mesure : {measured_level} {unite}'
        )
        ax.axvline(
            x=frequency_mhz, color=color_point,
            linestyle=':', linewidth=1, alpha=0.5
        )
        ax.axhline(
            y=limite, color='#6366f1' if classe == 'B' else '#f97316',
            linestyle=':', linewidth=1, alpha=0.5
        )

        # Zone de marge
        if conforme:
            ax.fill_between(
                [frequency_mhz * 0.8, frequency_mhz * 1.2],
                [measured_level, measured_level],
                [limite, limite],
                color='#22c55e', alpha=0.1,
                label=f'Marge : {marge:.1f} dB'
            )
        else:
            ax.fill_between(
                [frequency_mhz * 0.8, frequency_mhz * 1.2],
                [limite, limite],
                [measured_level, measured_level],
                color='#ef4444', alpha=0.1,
                label=f'Depassement : {abs(marge):.1f} dB'
            )

        # Titre et labels
        verdict_color = '#22c55e' if conforme else '#ef4444'
        ax.set_title(
            f'{type_label} — {standard} Classe {classe} — {verdict}',
            color=verdict_color, fontsize=13, fontweight='bold'
        )
        ax.set_xlabel('Frequence (MHz)', color='#a3a3a3')
        ax.set_ylabel(f'Niveau ({unite})', color='#a3a3a3')
        ax.set_xscale('log')
        ax.tick_params(colors='#a3a3a3')
        for spine in ax.spines.values():
            spine.set_color('#2a2a2a')
        ax.grid(True, color='#2a2a2a', linestyle='--', alpha=0.5, which='both')
        ax.legend(
            facecolor='#1a1a1a', edgecolor='#2a2a2a',
            labelcolor='#a3a3a3', fontsize=10
        )

        plt.tight_layout()

        # Sauvegarde
        buf = io.BytesIO()
        plt.savefig(
            buf, format="png", dpi=150,
            bbox_inches="tight", facecolor='#1a1a1a'
        )
        plt.close("all")
        pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

        return (
            f"VERIFICATION CEM — {standard} Classe {classe}\n\n"
            f"Type d'emission : {type_label}\n"
            f"Frequence : {frequency_mhz} MHz "
            f"({frequency_mhz * 1000:.0f} kHz)\n"
            f"Niveau mesure : {measured_level} {unite}\n"
            f"Limite normative : {limite} {unite}\n"
            f"Marge : {marge_str}\n\n"
            f"VERDICT : {verdict}\n\n"
            f"GRAPH_GENERATED — Graphique de conformite affiche."
        )

    except Exception as e:
        return f"ERREUR CEM : {e}."


class CEMSweepCheckerInput(BaseModel):
    csv_content: str = Field(
        description="Contenu du CSV en texte (pas un chemin de fichier), avec les "
        "colonnes 'frequency_mhz' et 'measured_level'"
    )
    emission_type: str = Field(
        description="Type d'emission : 'conduite' (150kHz-30MHz) ou 'rayonnee' (30MHz-1GHz)"
    )
    equipment_class: str = Field(
        description="Classe de l'equipement : 'A' (industriel) ou 'B' (residentiel)"
    )
    standard: str = Field(
        default="EN55032",
        description="Norme de reference : 'EN55032', 'CISPR22', 'EN55011'"
    )


@tool(args_schema=CEMSweepCheckerInput)
def cem_sweep_checker(
    csv_content: str,
    emission_type: str,
    equipment_class: str,
    standard: str = "EN55032",
) -> str:
    """
    Verifie la conformite CEM sur une serie de mesures (balayage en frequence)
    fournies via un CSV avec les colonnes frequency_mhz et measured_level.
    Compare chaque point aux limites normatives EN 55032 / CISPR 22 et retourne
    un verdict global CONFORME/NON CONFORME avec un graphique du balayage complet.
    Utiliser des qu'un utilisateur fournit ou mentionne plusieurs mesures CEM
    (un CSV) plutot que cem_checker qui ne traite qu'un seul point.
    """

    if emission_type not in ["conduite", "rayonnee"]:
        return "ERREUR DE FORMAT : emission_type doit etre 'conduite' ou 'rayonnee'."

    if equipment_class.upper() not in ["A", "B"]:
        return "ERREUR DE FORMAT : equipment_class doit etre 'A' ou 'B'."

    classe = equipment_class.upper()

    try:
        df = pd.read_csv(io.StringIO(csv_content))
    except Exception as e:
        return f"ERREUR CSV : impossible de lire le contenu fourni ({e})."

    if "frequency_mhz" not in df.columns or "measured_level" not in df.columns:
        return (
            "ERREUR DE FORMAT : le CSV doit contenir exactement les colonnes "
            "'frequency_mhz' et 'measured_level'. "
            f"Colonnes recues : {list(df.columns)}."
        )

    if emission_type == "conduite":
        freq_min, freq_max = 0.15, 30.0
        get_limite = get_limite_conduite
        unite = "dBµV"
        type_label = "Emission conduite"
    else:
        freq_min, freq_max = 30.0, 1000.0
        get_limite = get_limite_rayonnee
        unite = "dBµV/m"
        type_label = "Emission rayonnee"

    points = []
    ignored = 0

    for _, row in df.iterrows():
        try:
            freq = float(row["frequency_mhz"])
            level = float(row["measured_level"])
        except (TypeError, ValueError):
            ignored += 1
            continue

        if not (freq_min <= freq <= freq_max):
            ignored += 1
            continue

        limite = get_limite(freq, classe)
        if limite is None:
            ignored += 1
            continue

        marge = limite - level
        points.append({
            "freq": freq, "level": level,
            "limite": limite, "marge": marge,
            "conforme": marge >= 0,
        })

    if not points:
        return (
            "ERREUR : aucun point valide exploitable dans le CSV pour ce type "
            f"d'emission ({freq_min}-{freq_max} MHz). "
            f"{ignored} ligne(s) ignoree(s)."
        )

    n_total = len(points)
    echecs = [p for p in points if not p["conforme"]]
    n_echecs = len(echecs)
    conforme_global = n_echecs == 0
    verdict = "CONFORME" if conforme_global else "NON CONFORME"

    pire = min(points, key=lambda p: p["marge"]) if not conforme_global else None

    try:
        plt.close("all")
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor('#1a1a1a')
        ax.set_facecolor('#141414')

        freqs_courbe = np.logspace(np.log10(freq_min), np.log10(freq_max), 500)
        limites_a = [get_limite(f, "A") for f in freqs_courbe]
        limites_b = [get_limite(f, "B") for f in freqs_courbe]
        ax.plot(freqs_courbe, limites_a, color='#f97316', linewidth=1.5,
                linestyle='--', label='Limite Classe A', alpha=0.7)
        ax.plot(freqs_courbe, limites_b, color='#6366f1', linewidth=1.5,
                linestyle='--', label='Limite Classe B', alpha=0.7)

        points_sorted = sorted(points, key=lambda p: p["freq"])
        xs = [p["freq"] for p in points_sorted]
        ys = [p["level"] for p in points_sorted]
        ax.plot(xs, ys, color='#a3a3a3', linewidth=1.2, alpha=0.6,
                label='Mesures (balayage)', zorder=4)

        xs_ok = [p["freq"] for p in points_sorted if p["conforme"]]
        ys_ok = [p["level"] for p in points_sorted if p["conforme"]]
        xs_ko = [p["freq"] for p in points_sorted if not p["conforme"]]
        ys_ko = [p["level"] for p in points_sorted if not p["conforme"]]

        if xs_ok:
            ax.scatter(xs_ok, ys_ok, color='#22c55e', s=60, zorder=5,
                       label=f'Conformes ({len(xs_ok)})')
        if xs_ko:
            ax.scatter(xs_ko, ys_ko, color='#ef4444', s=60, zorder=5,
                       label=f'Non conformes ({len(xs_ko)})')

        verdict_color = '#22c55e' if conforme_global else '#ef4444'
        ax.set_title(
            f'{type_label} — {standard} Classe {classe} — Balayage — {verdict}',
            color=verdict_color, fontsize=13, fontweight='bold'
        )
        ax.set_xlabel('Frequence (MHz)', color='#a3a3a3')
        ax.set_ylabel(f'Niveau ({unite})', color='#a3a3a3')
        ax.set_xscale('log')
        ax.tick_params(colors='#a3a3a3')
        for spine in ax.spines.values():
            spine.set_color('#2a2a2a')
        ax.grid(True, color='#2a2a2a', linestyle='--', alpha=0.5, which='both')
        ax.legend(
            facecolor='#1a1a1a', edgecolor='#2a2a2a',
            labelcolor='#a3a3a3', fontsize=9
        )

        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
        plt.close("all")
        pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

    except Exception as e:
        return f"ERREUR GRAPHIQUE : {e}."

    resume = (
        f"VERIFICATION CEM PAR BALAYAGE — {standard} Classe {classe}\n\n"
        f"Type d'emission : {type_label}\n"
        f"Points testes : {n_total}"
        + (f" ({ignored} ligne(s) ignoree(s) hors plage ou invalide(s))" if ignored else "")
        + f"\nPoints en echec : {n_echecs}\n\n"
        f"VERDICT GLOBAL : {verdict}\n"
    )

    if pire is not None:
        resume += (
            f"\nPire depassement : {pire['freq']} MHz, mesure {pire['level']} {unite}, "
            f"limite {pire['limite']} {unite}, depassement de {abs(pire['marge']):.1f} dB\n"
        )

    resume += "\nGRAPH_GENERATED — Courbe de balayage avec limites Classe A/B affichee."

    return resume


# ==========================
# SUGGESTIONS DE SOLUTIONS CORRECTIVES (deterministe, pas via le LLM)
# ==========================

def suggere_solution(emission_type: str, frequency_mhz: float) -> str:
    """Suggere une solution corrective typique selon le type d'emission et la
    frequence du point non conforme. Regle deterministe, facilement modifiable ici."""
    if emission_type == "conduite":
        if frequency_mhz < 0.5:
            return "filtre secteur (self de mode commun) + condensateurs de decouplage"
        return "ferrites sur les cables + filtre secteur haute frequence"
    # rayonnee
    if frequency_mhz < 230:
        return "verifier le filtrage mode commun + blindage des cables"
    return "blindage du boitier + optimisation du routage PCB (boucles de masse, decouplage local)"


def _plot_emission_subplot(ax, type_label, unite, freq_min, freq_max, get_limite, classe, points):
    """Dessine un balayage (mesures + limites Classe A/B) sur un axe matplotlib
    existant, meme style visuel que cem_sweep_checker."""
    ax.set_facecolor('#141414')

    freqs_courbe = np.logspace(np.log10(freq_min), np.log10(freq_max), 500)
    limites_a = [get_limite(f, "A") for f in freqs_courbe]
    limites_b = [get_limite(f, "B") for f in freqs_courbe]
    ax.plot(freqs_courbe, limites_a, color='#f97316', linewidth=1.5,
            linestyle='--', label='Limite Classe A', alpha=0.7)
    ax.plot(freqs_courbe, limites_b, color='#6366f1', linewidth=1.5,
            linestyle='--', label='Limite Classe B', alpha=0.7)

    points_sorted = sorted(points, key=lambda p: p["freq"])
    xs = [p["freq"] for p in points_sorted]
    ys = [p["level"] for p in points_sorted]
    ax.plot(xs, ys, color='#a3a3a3', linewidth=1.2, alpha=0.6,
            label='Mesures', zorder=4)

    xs_ok = [p["freq"] for p in points_sorted if p["conforme"]]
    ys_ok = [p["level"] for p in points_sorted if p["conforme"]]
    xs_ko = [p["freq"] for p in points_sorted if not p["conforme"]]
    ys_ko = [p["level"] for p in points_sorted if not p["conforme"]]

    if xs_ok:
        ax.scatter(xs_ok, ys_ok, color='#22c55e', s=60, zorder=5,
                   label=f'Conformes ({len(xs_ok)})')
    if xs_ko:
        ax.scatter(xs_ko, ys_ko, color='#ef4444', s=60, zorder=5,
                   label=f'Non conformes ({len(xs_ko)})')

    ax.set_title(type_label, color='#e5e5e5', fontsize=12, fontweight='bold')
    ax.set_xlabel('Frequence (MHz)', color='#a3a3a3')
    ax.set_ylabel(f'Niveau ({unite})', color='#a3a3a3')
    ax.set_xscale('log')
    ax.tick_params(colors='#a3a3a3')
    for spine in ax.spines.values():
        spine.set_color('#2a2a2a')
    ax.grid(True, color='#2a2a2a', linestyle='--', alpha=0.5, which='both')
    ax.legend(facecolor='#1a1a1a', edgecolor='#2a2a2a', labelcolor='#a3a3a3', fontsize=9)


class EtudeCompatibiliteInput(BaseModel):
    csv_content: str = Field(
        description="Contenu du CSV en texte, avec les colonnes 'emission_type' "
        "('conduite' ou 'rayonnee'), 'frequency_mhz' et 'measured_level'. Permet "
        "de melanger des mesures conduites et rayonnees dans le meme fichier."
    )
    equipment_class: str = Field(
        description="Classe de l'equipement : 'A' (industriel) ou 'B' (residentiel)"
    )
    standard: str = Field(
        default="EN55032",
        description="Norme de reference : 'EN55032', 'CISPR22', 'EN55011'"
    )


@tool(args_schema=EtudeCompatibiliteInput)
def etude_compatibilite(
    csv_content: str,
    equipment_class: str,
    standard: str = "EN55032",
) -> str:
    """
    Etude de compatibilite electromagnetique complete a partir d'un CSV melangeant
    des mesures conduites ET rayonnees (colonnes emission_type, frequency_mhz,
    measured_level). Verifie chaque point, retourne un verdict global, et surtout
    suggere automatiquement une solution corrective pour chaque point non conforme
    (filtre mode commun, ferrites, blindage, routage PCB selon le cas). Genere un
    ou deux graphiques (conduite/rayonnee). Utiliser pour une etude de compatibilite
    complete avec demande de solutions, plutot que cem_checker ou cem_sweep_checker
    seuls (qui ne traitent qu'un type d'emission a la fois sans suggestion de
    solution).
    """

    if equipment_class.upper() not in ["A", "B"]:
        return "ERREUR DE FORMAT : equipment_class doit etre 'A' ou 'B'."
    classe = equipment_class.upper()

    try:
        df = pd.read_csv(io.StringIO(csv_content))
    except Exception as e:
        return f"ERREUR CSV : impossible de lire le contenu fourni ({e})."

    colonnes_requises = {"emission_type", "frequency_mhz", "measured_level"}
    if not colonnes_requises.issubset(df.columns):
        return (
            "ERREUR DE FORMAT : le CSV doit contenir les colonnes 'emission_type', "
            f"'frequency_mhz' et 'measured_level'. Colonnes recues : {list(df.columns)}."
        )

    CONFIG = {
        "conduite": {
            "freq_min": 0.15, "freq_max": 30.0,
            "get_limite": get_limite_conduite,
            "unite": "dBµV", "label": "Emission conduite",
        },
        "rayonnee": {
            "freq_min": 30.0, "freq_max": 1000.0,
            "get_limite": get_limite_rayonnee,
            "unite": "dBµV/m", "label": "Emission rayonnee",
        },
    }

    points_par_type = {"conduite": [], "rayonnee": []}
    ignored = 0

    for _, row in df.iterrows():
        etype = str(row.get("emission_type", "")).strip().lower()
        if etype not in CONFIG:
            ignored += 1
            continue
        try:
            freq = float(row["frequency_mhz"])
            level = float(row["measured_level"])
        except (TypeError, ValueError):
            ignored += 1
            continue

        cfg = CONFIG[etype]
        if not (cfg["freq_min"] <= freq <= cfg["freq_max"]):
            ignored += 1
            continue

        limite = cfg["get_limite"](freq, classe)
        if limite is None:
            ignored += 1
            continue

        marge = limite - level
        points_par_type[etype].append({
            "freq": freq, "level": level, "limite": limite,
            "marge": marge, "conforme": marge >= 0,
        })

    types_presents = [t for t in ("conduite", "rayonnee") if points_par_type[t]]
    if not types_presents:
        return (
            "ERREUR : aucun point valide exploitable dans le CSV "
            f"({ignored} ligne(s) ignoree(s))."
        )

    # Verdict global + suggestions de solutions par point non conforme
    echecs = []
    n_total = 0
    for etype in types_presents:
        for p in points_par_type[etype]:
            n_total += 1
            if not p["conforme"]:
                echecs.append({
                    "type": etype,
                    "freq": p["freq"],
                    "depassement": abs(p["marge"]),
                    "solution": suggere_solution(etype, p["freq"]),
                })

    conforme_global = len(echecs) == 0
    verdict = "CONFORME" if conforme_global else "NON CONFORME"

    # Graphiques : un ou deux subplots cote a cote selon les types presents
    try:
        plt.close("all")
        n_plots = len(types_presents)
        fig, axes = plt.subplots(1, n_plots, figsize=(10 * n_plots, 5))
        fig.patch.set_facecolor('#1a1a1a')
        if n_plots == 1:
            axes = [axes]

        for ax, etype in zip(axes, types_presents):
            cfg = CONFIG[etype]
            _plot_emission_subplot(
                ax, cfg["label"], cfg["unite"], cfg["freq_min"], cfg["freq_max"],
                cfg["get_limite"], classe, points_par_type[etype],
            )

        verdict_color = '#22c55e' if conforme_global else '#ef4444'
        fig.suptitle(
            f'Etude de compatibilite CEM — {standard} Classe {classe} — {verdict}',
            color=verdict_color, fontsize=14, fontweight='bold'
        )
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
        plt.close("all")
        pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

    except Exception as e:
        return f"ERREUR GRAPHIQUE : {e}."

    # Texte recapitulatif
    resume = (
        f"ETUDE DE COMPATIBILITE CEM — {standard} Classe {classe}\n\n"
        f"Points testes : {n_total}"
        + (f" ({ignored} ligne(s) ignoree(s) hors plage ou invalide(s))" if ignored else "")
        + f"\nPoints en echec : {len(echecs)}\n\n"
        f"VERDICT GLOBAL : {verdict}\n"
    )

    if echecs:
        echecs_tries = sorted(echecs, key=lambda e: e["freq"])
        resume += "\nPoints non conformes et solutions suggerees :\n"
        resume += f"{'Frequence (MHz)':<18}{'Type':<12}{'Depassement (dB)':<20}Solution suggeree\n"
        for e in echecs_tries:
            resume += (
                f"{e['freq']:<18}{e['type']:<12}{e['depassement']:<20.1f}{e['solution']}\n"
            )

        # Detection d'une cause commune : echec conduite ET rayonnee a des
        # frequences proches (ratio <= 3, seuil simple et modifiable ici).
        echecs_conduite = [e for e in echecs if e["type"] == "conduite"]
        echecs_rayonnee = [e for e in echecs if e["type"] == "rayonnee"]
        cause_commune = False
        for ec in echecs_conduite:
            for er in echecs_rayonnee:
                lo, hi = sorted([ec["freq"], er["freq"]])
                if lo > 0 and hi / lo <= 3:
                    cause_commune = True
                    break
            if cause_commune:
                break

        if cause_commune:
            resume += (
                "\nATTENTION : des points non conformes en emission conduite ET "
                "rayonnee apparaissent a des frequences proches. Cela suggere "
                "souvent une cause commune (ex: un mode commun mal filtre en "
                "conduction se re-rayonne via les cables) — traiter en priorite "
                "le filtrage mode commun avant d'agir separement sur chaque type.\n"
            )

    resume += "\nGRAPH_GENERATED — Graphique(s) de l'etude de compatibilite affiche(s)."

    return resume