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


class SensorAnalyzerInput(BaseModel):
    analysis_type: str = Field(
        description="Type d'analyse : 'summary' (statistiques descriptives), "
        "'anomalies' (detection de valeurs aberrantes), ou 'fft' (analyse frequentielle)"
    )
    column: str = Field(
        default="",
        description="Nom de la colonne numerique a analyser (requis pour 'anomalies' et 'fft')"
    )
    sampling_rate_hz: float = Field(
        default=1.0,
        description="Frequence d'echantillonnage des donnees en Hz, utilisee pour 'fft'"
    )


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
    ) -> str:
        """
        Analyse un fichier CSV de releves de capteurs uploade par l'utilisateur
        dans la sidebar. 'summary' donne les statistiques descriptives de toutes
        les colonnes numeriques. 'anomalies' detecte les valeurs aberrantes
        (au-dela de 3 ecarts-types) sur une colonne donnee. 'fft' effectue une
        analyse frequentielle (transformee de Fourier) sur une colonne donnee
        et identifie les frequences dominantes. Utiliser pour toute demande
        d'analyse de donnees de capteurs.
        """
        df = data_container.get("df")
        if df is None:
            return (
                "ERREUR : aucun fichier CSV n'a ete uploade. Demande a "
                "l'utilisateur d'uploader un CSV de capteurs via la sidebar "
                "(section 'Sensor Data') avant de relancer cette analyse."
            )

        atype = analysis_type.strip().lower()
        valid_types = ["summary", "anomalies", "fft"]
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
                        f"- {col} : moyenne={s.mean():.3f}, ecart-type={s.std():.3f}, "
                        f"min={s.min():.3f}, max={s.max():.3f}, n={len(s)}"
                    )
                lines.append(f"\nColonnes disponibles pour 'anomalies'/'fft' : {numeric_cols}")
                return "\n".join(lines)

            if not column or column not in df.columns:
                return (
                    f"ERREUR DE FORMAT : column doit etre l'une de {numeric_cols}. "
                    f"Valeur recue : '{column}'"
                )

            series = pd.to_numeric(df[column], errors="coerce").dropna()
            if series.empty:
                return f"ERREUR : la colonne '{column}' ne contient pas de valeurs numeriques."

            values = series.to_numpy()

            plt.close("all")

            if atype == "anomalies":
                mean, std = values.mean(), values.std()
                z = (values - mean) / std if std > 0 else np.zeros_like(values)
                anomaly_mask = np.abs(z) > 3
                n_anom = int(anomaly_mask.sum())

                fig, ax = plt.subplots(figsize=(10, 5))
                fig.patch.set_facecolor('#1a1a1a')
                ax.set_facecolor('#141414')
                idx = np.arange(len(values))
                ax.plot(idx, values, color='#6366f1', linewidth=1, label=column)
                ax.scatter(
                    idx[anomaly_mask], values[anomaly_mask],
                    color='#ef4444', s=40, zorder=5, label=f'Anomalies ({n_anom})'
                )
                ax.axhline(mean, color='#404040', linestyle='--', linewidth=1)
                ax.set_title(
                    f'Detection d\'anomalies — {column} ({n_anom} sur {len(values)})',
                    color='#e5e5e5', fontsize=13, fontweight='bold'
                )
                ax.set_xlabel('Index')
                ax.set_ylabel(column)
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

                return (
                    f"DETECTION D'ANOMALIES — {column} ({filename})\n\n"
                    f"Moyenne : {mean:.3f}, ecart-type : {std:.3f}\n"
                    f"Anomalies detectees (|z| > 3) : {n_anom} sur {len(values)} points\n\n"
                    f"GRAPH_GENERATED — Serie temporelle avec anomalies surlignees affichee."
                )

            # atype == "fft"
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
                ax.set_facecolor('#141414')
                ax.tick_params(colors='#a3a3a3')
                ax.xaxis.label.set_color('#a3a3a3')
                ax.yaxis.label.set_color('#a3a3a3')
                ax.title.set_color('#e5e5e5')
                for spine in ax.spines.values():
                    spine.set_color('#2a2a2a')
                ax.grid(True, color='#2a2a2a', linestyle='--', alpha=0.5)

            ax1.plot(np.arange(n) / sampling_rate_hz, values, color='#6366f1', linewidth=1)
            ax1.set_title(f'Signal temporel — {column}', fontsize=12, fontweight='bold')
            ax1.set_xlabel('Temps (s)')
            ax1.set_ylabel(column)

            ax2.plot(freqs, spectrum, color='#f97316', linewidth=1.2)
            for f, amp in dominant_freqs:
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
                f"ANALYSE FFT — {column} ({filename})\n\n"
                f"Nombre d'echantillons : {n}, frequence d'echantillonnage : {sampling_rate_hz} Hz\n"
                f"Frequences dominantes : {freqs_str}\n\n"
                f"GRAPH_GENERATED — Signal temporel + spectre en frequence affiches."
            )

        except Exception as e:
            return f"ERREUR analyse capteurs : {e}."

    return sensor_data_analyzer
