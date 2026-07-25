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

# Palette utilisee pour distinguer plusieurs capteurs sur un meme graphique
# (mode multi-colonnes). Cyclee si plus de couleurs que de capteurs.
_MULTI_COLORS = ['#6366f1', '#f97316', '#22c55e', '#ec4899', '#eab308', '#06b6d4']

# Seuil de significativite d'une tendance : la variation totale predite par la
# regression sur toute la periode doit depasser K fois l'ecart-type des
# residus pour etre consideree croissante/decroissante plutot que "stable".
_TREND_THRESHOLD_K = 2.0


class SensorAnalyzerInput(BaseModel):
    analysis_type: str = Field(
        description="Type d'analyse : 'summary' (statistiques descriptives), "
        "'anomalies' (detection de valeurs aberrantes), 'fft' (analyse "
        "frequentielle), ou 'trend' (detection de derive/tendance progressive)"
    )
    column: str = Field(
        default="",
        description="Nom de la colonne numerique a analyser (pour 'anomalies', "
        "'fft', 'trend'). Si laisse vide et que le CSV contient plusieurs "
        "colonnes numeriques, toutes sont analysees separement (multi-capteurs)."
    )
    sampling_rate_hz: float = Field(
        default=1.0,
        description="Frequence d'echantillonnage des donnees en Hz, utilisee pour 'fft'"
    )
    unit: str = Field(
        default="",
        description="Unite de mesure optionnelle (ex: 'V', '°C', 'g'), utilisee "
        "pour afficher la variation totale en mode 'trend'"
    )


def _compute_anomalies(values: np.ndarray):
    mean, std = values.mean(), values.std()
    z = (values - mean) / std if std > 0 else np.zeros_like(values)
    mask = np.abs(z) > 3
    return mean, std, mask, int(mask.sum())


def _compute_trend(values: np.ndarray):
    """Regression lineaire (numpy.polyfit degre 1) + classification de tendance."""
    idx = np.arange(len(values))
    slope, intercept = np.polyfit(idx, values, 1)
    fitted = slope * idx + intercept
    residual_std = (values - fitted).std()
    total_variation = slope * (len(values) - 1)
    threshold = _TREND_THRESHOLD_K * residual_std

    if residual_std == 0 or abs(total_variation) <= threshold:
        label = "stable"
    elif total_variation > 0:
        label = "croissante"
    else:
        label = "decroissante"

    return slope, intercept, fitted, total_variation, label


def suggere_causes_solutions(analysis_result: dict) -> list:
    """Suggere des causes probables et verifications, selon une logique
    deterministe codee en dur (pas via le LLM) -- meme principe que
    suggere_solution() dans cem_tool.py.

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
        is_temp = any(k in unit_lower for k in ["°c", "c", "temp"])
        is_volt = any(k in unit_lower for k in ["v", "volt"])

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


def _format_causes_section(causes: list) -> str:
    if not causes:
        return ""
    return "\n\nCauses probables et verifications suggerees :\n" + "\n".join(
        f"- {c}" for c in causes
    )


def _style_dark_axes(ax):
    ax.set_facecolor('#141414')
    ax.tick_params(colors='#a3a3a3')
    ax.xaxis.label.set_color('#a3a3a3')
    ax.yaxis.label.set_color('#a3a3a3')
    ax.title.set_color('#e5e5e5')
    for spine in ax.spines.values():
        spine.set_color('#2a2a2a')
    ax.grid(True, color='#2a2a2a', linestyle='--', alpha=0.5)


def create_sensor_analyzer_tool(data_container: dict):
    """
    data_container est un dict mutable partage avec l'uploader CSV de la
    sidebar (ex: {'df': None, 'filename': None}), permettant au tool de lire
    le fichier le plus recemment uploade par l'utilisateur.
    """

    @tool(args_schema=SensorAnalyzerInput)
    def sensor_data_analyzer(
        analysis_type: str,
        column: str = "",
        sampling_rate_hz: float = 1.0,
        unit: str = "",
    ) -> str:
        """
        Analyse un fichier CSV de releves de capteurs uploade par l'utilisateur
        dans la sidebar. 'summary' donne les statistiques descriptives de toutes
        les colonnes numeriques. 'anomalies' detecte les valeurs aberrantes
        (au-dela de 3 ecarts-types) sur une colonne donnee. 'fft' effectue une
        analyse frequentielle (transformee de Fourier) sur une colonne donnee
        et identifie les frequences dominantes. 'trend' detecte une derive
        progressive (capteur qui se degrade ou derive lentement dans le temps,
        par opposition aux pics ponctuels detectes par 'anomalies') via une
        regression lineaire. Pour 'anomalies', 'fft' et 'trend' : si aucune
        colonne n'est precisee et que le CSV contient plusieurs colonnes
        numeriques (plusieurs capteurs mesures simultanement), toutes les
        colonnes sont analysees separement avec un graphique commun. Utiliser
        pour toute demande d'analyse de donnees de capteurs.
        """
        df = data_container.get("df")
        if df is None:
            return (
                "ERREUR : aucun fichier CSV n'a ete uploade. Demande a "
                "l'utilisateur d'uploader un CSV de capteurs via la sidebar "
                "(section 'Sensor Data') avant de relancer cette analyse."
            )

        atype = analysis_type.strip().lower()
        valid_types = ["summary", "anomalies", "fft", "trend"]
        if atype not in valid_types:
            return f"ERREUR DE FORMAT : analysis_type doit etre parmi {valid_types}."

        filename = data_container.get("filename", "fichier.csv")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        try:
            if atype == "summary":
                if not numeric_cols:
                    return "Aucune colonne numerique exploitable dans ce CSV."

                lines = [f"RESUME STATISTIQUE — {filename} ({len(df)} lignes)\n"]
                for col in numeric_cols:
                    s = df[col].dropna()
                    lines.append(
                        f"- {col} : moyenne={s.mean():.3f}, ecart-type={s.std(ddof=0):.3f}, "
                        f"min={s.min():.3f}, max={s.max():.3f}, n={len(s)}"
                    )
                lines.append(f"\nColonnes disponibles pour 'anomalies'/'fft'/'trend' : {numeric_cols}")
                return "\n".join(lines)

            # Resolution des colonnes cibles pour anomalies/fft/trend. Si aucune
            # colonne n'est precisee, on auto-selectionne : la seule colonne
            # numerique disponible s'il n'y en a qu'une, ou TOUTES si le CSV a
            # plusieurs capteurs (mode multi-capteurs).
            if column:
                if column not in df.columns:
                    return (
                        f"ERREUR DE FORMAT : column doit etre l'une de {numeric_cols}. "
                        f"Valeur recue : '{column}'"
                    )
                target_cols = [column]
            elif numeric_cols:
                target_cols = numeric_cols
            else:
                return "Aucune colonne numerique exploitable dans ce CSV."

            plt.close("all")
            multi = len(target_cols) > 1

            if atype == "anomalies":
                if not multi:
                    col = target_cols[0]
                    series = pd.to_numeric(df[col], errors="coerce").dropna()
                    if series.empty:
                        return f"ERREUR : la colonne '{col}' ne contient pas de valeurs numeriques."
                    values = series.to_numpy()

                    mean, std, anomaly_mask, n_anom = _compute_anomalies(values)

                    fig, ax = plt.subplots(figsize=(10, 5))
                    fig.patch.set_facecolor('#1a1a1a')
                    ax.set_facecolor('#141414')
                    idx = np.arange(len(values))
                    ax.plot(idx, values, color='#6366f1', linewidth=1, label=col)
                    ax.scatter(
                        idx[anomaly_mask], values[anomaly_mask],
                        color='#ef4444', s=40, zorder=5, label=f'Anomalies ({n_anom})'
                    )
                    ax.axhline(mean, color='#404040', linestyle='--', linewidth=1)
                    ax.set_title(
                        f'Detection d\'anomalies — {col} ({n_anom} sur {len(values)})',
                        color='#e5e5e5', fontsize=13, fontweight='bold'
                    )
                    ax.set_xlabel('Index')
                    ax.set_ylabel(col)
                    ax.tick_params(colors='#a3a3a3')
                    for spine in ax.spines.values():
                        spine.set_color('#2a2a2a')
                    ax.grid(True, color='#2a2a2a', linestyle='--', alpha=0.5)
                    ax.legend(facecolor='#1a1a1a', edgecolor='#2a2a2a', labelcolor='#a3a3a3', fontsize=9)
                    plt.tight_layout()

                    buf = io.BytesIO()
                    plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
                    plt.close("all")
                    pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

                    causes_txt = _format_causes_section(
                        suggere_causes_solutions({"n_anomalies": n_anom})
                    )
                    return (
                        f"DETECTION D'ANOMALIES — {col} ({filename})\n\n"
                        f"Moyenne : {mean:.3f}, ecart-type : {std:.3f}\n"
                        f"Anomalies detectees (|z| > 3) : {n_anom} sur {len(values)} points\n\n"
                        f"GRAPH_GENERATED — Serie temporelle avec anomalies surlignees affichee."
                        f"{causes_txt}"
                    )

                # Mode multi-capteurs
                fig, ax = plt.subplots(figsize=(10, 5.5))
                fig.patch.set_facecolor('#1a1a1a')
                _style_dark_axes(ax)
                lines_txt = [f"DETECTION D'ANOMALIES MULTI-CAPTEURS — {filename} ({len(target_cols)} capteurs)\n"]
                total_anom = 0

                for i, col in enumerate(target_cols):
                    series = pd.to_numeric(df[col], errors="coerce").dropna()
                    if series.empty:
                        lines_txt.append(f"- {col} : ERREUR (pas de valeurs numeriques exploitables)")
                        continue
                    values = series.to_numpy()
                    mean, std, anomaly_mask, n_anom = _compute_anomalies(values)
                    total_anom += n_anom
                    color = _MULTI_COLORS[i % len(_MULTI_COLORS)]
                    idx = np.arange(len(values))
                    # Normalise (z-score) pour l'affichage : des capteurs d'echelles
                    # tres differentes (ex: pression ~1000 vs temperature ~20) sur un
                    # meme axe lineaire ecraseraient visuellement les plus petites
                    # valeurs sinon. Les statistiques du texte restent en unites reelles.
                    normalized = (values - mean) / std if std > 0 else np.zeros_like(values)
                    ax.plot(idx, normalized, color=color, linewidth=1, label=col)
                    ax.scatter(
                        idx[anomaly_mask], normalized[anomaly_mask],
                        color='#ef4444', s=35, zorder=5,
                        label=f'{col} anomalies ({n_anom})' if n_anom else None,
                    )
                    lines_txt.append(
                        f"- {col} : moyenne={mean:.3f}, ecart-type={std:.3f}, "
                        f"anomalies={n_anom} sur {len(values)} points"
                    )

                ax.set_title(
                    f'Detection d\'anomalies multi-capteurs ({len(target_cols)} colonnes, valeurs normalisees)',
                    color='#e5e5e5', fontsize=13, fontweight='bold'
                )
                ax.set_xlabel('Index')
                ax.set_ylabel('Valeur normalisee (z-score)')
                ax.legend(facecolor='#1a1a1a', edgecolor='#2a2a2a', labelcolor='#a3a3a3', fontsize=8)
                plt.tight_layout()

                buf = io.BytesIO()
                plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
                plt.close("all")
                pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

                lines_txt.append(
                    "\nGRAPH_GENERATED — Series temporelles superposees, anomalies surlignees par capteur."
                )
                causes_txt = _format_causes_section(
                    suggere_causes_solutions({"n_anomalies": total_anom})
                )
                return "\n".join(lines_txt) + causes_txt

            if atype == "trend":
                if not multi:
                    col = target_cols[0]
                    series = pd.to_numeric(df[col], errors="coerce").dropna()
                    if series.empty:
                        return f"ERREUR : la colonne '{col}' ne contient pas de valeurs numeriques."
                    values = series.to_numpy()

                    slope, _intercept, fitted, total_variation, label = _compute_trend(values)
                    idx = np.arange(len(values))

                    fig, ax = plt.subplots(figsize=(10, 5))
                    fig.patch.set_facecolor('#1a1a1a')
                    _style_dark_axes(ax)
                    ax.plot(idx, values, color='#6366f1', linewidth=1, label=col)
                    ax.plot(idx, fitted, color='#22c55e', linestyle='--', linewidth=1.5, label='Tendance (regression)')
                    ax.set_title(
                        f'Analyse de tendance — {col} ({label})',
                        color='#e5e5e5', fontsize=13, fontweight='bold'
                    )
                    ax.set_xlabel('Index')
                    ax.set_ylabel(col)
                    ax.legend(facecolor='#1a1a1a', edgecolor='#2a2a2a', labelcolor='#a3a3a3', fontsize=9)
                    plt.tight_layout()

                    buf = io.BytesIO()
                    plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
                    plt.close("all")
                    pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

                    unit_str = f" {unit}" if unit else ""
                    causes_txt = _format_causes_section(
                        suggere_causes_solutions({"trend_label": label, "unit": unit})
                    )
                    return (
                        f"ANALYSE DE TENDANCE — {col} ({filename})\n\n"
                        f"Tendance detectee : {label}, variation totale estimee sur la periode : "
                        f"{total_variation:.3f}{unit_str}\n"
                        f"(pente : {slope:.4f}{unit_str}/echantillon)\n\n"
                        f"GRAPH_GENERATED — Signal temporel avec droite de regression affichee."
                        f"{causes_txt}"
                    )

                # Mode multi-capteurs
                fig, ax = plt.subplots(figsize=(10, 5.5))
                fig.patch.set_facecolor('#1a1a1a')
                _style_dark_axes(ax)
                unit_str = f" {unit}" if unit else ""
                lines_txt = [f"ANALYSE DE TENDANCE MULTI-CAPTEURS — {filename} ({len(target_cols)} capteurs)\n"]
                significant = []

                for i, col in enumerate(target_cols):
                    series = pd.to_numeric(df[col], errors="coerce").dropna()
                    if series.empty:
                        lines_txt.append(f"- {col} : ERREUR (pas de valeurs numeriques exploitables)")
                        continue
                    values = series.to_numpy()
                    slope, _intercept, fitted, total_variation, label = _compute_trend(values)
                    if label != "stable":
                        significant.append((col, label))
                    color = _MULTI_COLORS[i % len(_MULTI_COLORS)]
                    idx = np.arange(len(values))
                    # Normalise (z-score) pour l'affichage, meme raison que pour le
                    # mode 'anomalies' multi-capteurs : echelles/unites trop
                    # differentes entre capteurs sinon. Transformation lineaire donc
                    # la droite de regression normalisee reste une droite.
                    mean_v, std_v = values.mean(), values.std()
                    if std_v > 0:
                        normalized = (values - mean_v) / std_v
                        fitted_norm = (fitted - mean_v) / std_v
                    else:
                        normalized = np.zeros_like(values)
                        fitted_norm = np.zeros_like(values)
                    ax.plot(idx, normalized, color=color, linewidth=1, label=col)
                    ax.plot(idx, fitted_norm, color=color, linestyle='--', linewidth=1.5, alpha=0.8)
                    lines_txt.append(
                        f"- {col} : tendance {label}, variation totale estimee : "
                        f"{total_variation:.3f}{unit_str} (pente : {slope:.4f}{unit_str}/echantillon)"
                    )

                ax.set_title(
                    f'Analyse de tendance multi-capteurs ({len(target_cols)} colonnes, valeurs normalisees)',
                    color='#e5e5e5', fontsize=13, fontweight='bold'
                )
                ax.set_xlabel('Index')
                ax.set_ylabel('Valeur normalisee (z-score)')
                ax.legend(facecolor='#1a1a1a', edgecolor='#2a2a2a', labelcolor='#a3a3a3', fontsize=8)
                plt.tight_layout()

                buf = io.BytesIO()
                plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
                plt.close("all")
                pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

                lines_txt.append(
                    "\nGRAPH_GENERATED — Series temporelles superposees avec droites de regression par capteur."
                )

                if significant:
                    causes_lines = ["\n\nCauses probables et verifications suggerees :"]
                    for col, label in significant:
                        causes = suggere_causes_solutions({"trend_label": label, "unit": unit})
                        causes_lines.append(f"  Pour {col} ({label}) :")
                        causes_lines.extend(f"  - {c}" for c in causes)
                    lines_txt.append("\n".join(causes_lines))

                return "\n".join(lines_txt)

            # atype == "fft"
            if not multi:
                col = target_cols[0]
                series = pd.to_numeric(df[col], errors="coerce").dropna()
                if series.empty:
                    return f"ERREUR : la colonne '{col}' ne contient pas de valeurs numeriques."
                values = series.to_numpy()

                n = len(values)
                detrended = values - values.mean()
                freqs = np.fft.rfftfreq(n, d=1.0 / sampling_rate_hz)
                spectrum = np.abs(np.fft.rfft(detrended))

                top_idx = np.argsort(spectrum[1:])[::-1][:3] + 1
                dominant_freqs = sorted(
                    [(float(freqs[i]), float(spectrum[i])) for i in top_idx],
                    key=lambda x: -x[1]
                )

                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
                fig.patch.set_facecolor('#1a1a1a')
                for ax in [ax1, ax2]:
                    _style_dark_axes(ax)

                ax1.plot(np.arange(n) / sampling_rate_hz, values, color='#6366f1', linewidth=1)
                ax1.set_title(f'Signal temporel — {col}', fontsize=12, fontweight='bold')
                ax1.set_xlabel('Temps (s)')
                ax1.set_ylabel(col)

                ax2.plot(freqs, spectrum, color='#f97316', linewidth=1.2)
                for f, _amp in dominant_freqs:
                    ax2.axvline(x=f, color='#22c55e', linestyle='--', linewidth=1, alpha=0.7)
                ax2.set_title('Spectre en frequence (FFT)', fontsize=12, fontweight='bold')
                ax2.set_xlabel('Frequence (Hz)')
                ax2.set_ylabel('Amplitude')

                plt.tight_layout(pad=2.0)

                buf = io.BytesIO()
                plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
                plt.close("all")
                pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

                freqs_str = ", ".join([f"{f:.3f} Hz" for f, _ in dominant_freqs])

                return (
                    f"ANALYSE FFT — {col} ({filename})\n\n"
                    f"Nombre d'echantillons : {n}, frequence d'echantillonnage : {sampling_rate_hz} Hz\n"
                    f"Frequences dominantes : {freqs_str}\n\n"
                    f"GRAPH_GENERATED — Signal temporel + spectre en frequence affiches."
                )

            # FFT multi-capteurs
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.5))
            fig.patch.set_facecolor('#1a1a1a')
            for ax in [ax1, ax2]:
                _style_dark_axes(ax)
            lines_txt = [f"ANALYSE FFT MULTI-CAPTEURS — {filename} ({len(target_cols)} capteurs)\n"]

            for i, col in enumerate(target_cols):
                series = pd.to_numeric(df[col], errors="coerce").dropna()
                if series.empty:
                    lines_txt.append(f"- {col} : ERREUR (pas de valeurs numeriques exploitables)")
                    continue
                values = series.to_numpy()
                n = len(values)
                detrended = values - values.mean()
                freqs = np.fft.rfftfreq(n, d=1.0 / sampling_rate_hz)
                spectrum = np.abs(np.fft.rfft(detrended))
                top_idx = np.argsort(spectrum[1:])[::-1][:3] + 1
                dominant_freqs = sorted(
                    [(float(freqs[i]), float(spectrum[i])) for i in top_idx],
                    key=lambda x: -x[1]
                )
                color = _MULTI_COLORS[i % len(_MULTI_COLORS)]
                # Normalise (z-score pour le signal, division par le max pour le
                # spectre) : meme raison que les autres modes multi-capteurs, des
                # unites/echelles trop differentes ecraseraient sinon visuellement
                # les capteurs de plus faible amplitude.
                std_v = values.std()
                normalized_values = (values - values.mean()) / std_v if std_v > 0 else np.zeros_like(values)
                spec_max = spectrum.max()
                normalized_spectrum = spectrum / spec_max if spec_max > 0 else spectrum
                ax1.plot(np.arange(n) / sampling_rate_hz, normalized_values, color=color, linewidth=1, label=col)
                ax2.plot(freqs, normalized_spectrum, color=color, linewidth=1.2, label=col)

                freqs_str = ", ".join([f"{f:.3f} Hz" for f, _ in dominant_freqs])
                lines_txt.append(f"- {col} : {n} echantillons, frequences dominantes : {freqs_str}")

            ax1.set_title('Signal temporel — multi-capteurs (valeurs normalisees)', fontsize=12, fontweight='bold')
            ax1.set_xlabel('Temps (s)')
            ax1.set_ylabel('Valeur normalisee (z-score)')
            ax1.legend(facecolor='#1a1a1a', edgecolor='#2a2a2a', labelcolor='#a3a3a3', fontsize=8)
            ax2.set_title('Spectre en frequence (FFT) — multi-capteurs (normalise)', fontsize=12, fontweight='bold')
            ax2.set_xlabel('Frequence (Hz)')
            ax2.set_ylabel('Amplitude relative')
            ax2.legend(facecolor='#1a1a1a', edgecolor='#2a2a2a', labelcolor='#a3a3a3', fontsize=8)

            plt.tight_layout(pad=2.0)

            buf = io.BytesIO()
            plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
            plt.close("all")
            pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

            lines_txt.append("\nGRAPH_GENERATED — Signaux temporels + spectres en frequence superposes.")
            return "\n".join(lines_txt)

        except Exception as e:
            return f"ERREUR analyse capteurs : {e}."

    return sensor_data_analyzer
