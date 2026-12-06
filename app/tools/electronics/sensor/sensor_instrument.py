import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from app.tools.electronics.sensor.sensor_analyzer import create_sensor_analyzer_tool

try:
    import serial
    PYSERIAL_AVAILABLE = True
except Exception:
    serial = None
    PYSERIAL_AVAILABLE = False


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def connect_to_sensor_serial(port: str, baudrate: int = 9600, timeout: float = 2.0):
    """Tente une connexion serie reelle et verifie qu'un flux de donnees
    numeriques coherent arrive (quelques lignes lues, valeurs separees par
    virgule ou saut de ligne). Retourne (succes: bool, message_ou_erreur: str).

    Non teste contre un capteur physique (aucun materiel disponible dans cet
    environnement) -- la logique de lecture est generique (nombres separes par
    virgule/point-virgule/saut de ligne) mais reste a valider en conditions
    reelles selon le firmware exact du capteur.
    """
    if not PYSERIAL_AVAILABLE:
        return False, "pyserial n'est pas installe sur cette machine."
    try:
        with serial.Serial(port, baudrate=baudrate, timeout=timeout) as ser:
            lines = []
            for _ in range(3):
                raw = ser.readline().decode(errors="ignore").strip()
                if raw:
                    lines.append(raw)
            if not lines:
                return False, f"Aucune donnee recue sur {port} apres {timeout}s."

            for line in lines:
                parts = [p.strip() for p in line.replace(";", ",").split(",") if p.strip()]
                if parts and all(_is_number(p) for p in parts):
                    return True, f"Connexion OK sur {port} ({baudrate} bauds), flux numerique detecte."

            return False, f"Flux recu sur {port} mais non numerique/coherent : {lines[0]!r}"
    except Exception as e:
        return False, f"Connexion echouee sur '{port}' : {e}"


def _read_real_samples(port: str, baudrate: int, n_samples: int, timeout: float = 2.0):
    """Lit n_samples valeurs numeriques depuis le port serie reel."""
    values = []
    with serial.Serial(port, baudrate=baudrate, timeout=timeout) as ser:
        while len(values) < n_samples:
            raw = ser.readline().decode(errors="ignore").strip()
            if not raw:
                continue
            parts = [p.strip() for p in raw.replace(";", ",").split(",") if p.strip()]
            for p in parts:
                if _is_number(p):
                    values.append(float(p))
                if len(values) >= n_samples:
                    break
    return values


def _generate_simulated_readings(n_samples: int):
    """Genere des lectures synthetiques plausibles : bruit de fond + 2-3
    anomalies simulees (pics ponctuels), meme principe que
    cem_instrument_tool._generate_simulated_sweep."""
    rng = np.random.default_rng()
    baseline = 25.0
    values = baseline + rng.normal(0, 1.5, n_samples)

    n_anom = min(3, max(2, n_samples // 10))
    anomaly_idx = rng.choice(n_samples, size=n_anom, replace=False)
    for idx in anomaly_idx:
        sign = rng.choice([-1, 1])
        values[idx] += sign * rng.uniform(15, 25)

    return values.tolist()


class LiveSensorReadingInput(BaseModel):
    port: str = Field(
        default="SIMULATION",
        description="Port serie (ex: 'COM3', '/dev/ttyUSB0'). Utilise 'SIMULATION' si "
        "aucun capteur physique n'est connecte."
    )
    baudrate: int = Field(default=9600, description="Vitesse de communication en bauds")
    n_samples: int = Field(default=30, description="Nombre d'echantillons a lire (2 a 500)")
    unit: str = Field(
        default="",
        description="Unite de mesure optionnelle (ex: 'V', '°C'), transmise a l'analyse"
    )
    confirmed: bool = Field(
        default=False,
        description="Ne JAMAIS mettre a True de ta propre initiative : uniquement apres "
        "que l'utilisateur a explicitement confirme (ex: 'oui', 'confirme', 'lance') dans "
        "un message suivant sa demande initiale."
    )


def create_live_sensor_reading_tool(data_container: dict):
    """
    data_container est le MEME dict partage utilise par l'uploader CSV et
    sensor_data_analyzer (voir app/sensor_uploader.py et app/tools/sensor_tool.py).
    Une lecture reelle/simulee remplace le contenu de ce dict comme si un CSV
    venait d'etre uploade, pour reutiliser directement la logique d'analyse de
    sensor_data_analyzer (stats + anomalies + causes) sans la dupliquer.
    """

    @tool(args_schema=LiveSensorReadingInput)
    def live_sensor_reading(
        port: str = "SIMULATION",
        baudrate: int = 9600,
        n_samples: int = 30,
        unit: str = "",
        confirmed: bool = False,
    ) -> str:
        """
        Lit des donnees en direct depuis un capteur physique connecte en port serie
        (ex: Arduino, module USB), avec confirmation humaine obligatoire avant toute
        lecture reelle. Fonctionne en 2 etapes : le premier appel (confirmed=False)
        ne lit rien, il decrit ce qui sera fait et demande confirmation. Le second
        appel (confirmed=True, uniquement apres accord explicite de l'utilisateur)
        lit reellement n_samples echantillons puis transmet le resultat a
        sensor_data_analyzer pour une analyse complete (statistiques, anomalies,
        causes probables). Si aucun port n'est disponible (port='SIMULATION' ou
        pyserial absent), bascule automatiquement en mode simulation avec des
        donnees synthetiques clairement etiquetees comme telles. Utiliser pour
        toute demande de lecture/connexion en temps reel a un capteur physique --
        jamais pour analyser un CSV deja disponible (utiliser sensor_data_analyzer
        dans ce cas).
        """
        if not (2 <= n_samples <= 500):
            return "ERREUR DE FORMAT : n_samples doit etre compris entre 2 et 500."

        simulation_mode = (not PYSERIAL_AVAILABLE) or port.strip().upper() == "SIMULATION"

        if not confirmed:
            if simulation_mode:
                mode_note = (
                    "Aucun capteur physique disponible (port 'SIMULATION' ou pyserial "
                    "indisponible) : la lecture sera SIMULEE (donnees synthetiques, pas "
                    "une lecture reelle).\n\n"
                )
            else:
                mode_note = ""
            unit_line = f"- Unite : {unit}\n" if unit else ""
            return (
                f"DEMANDE DE LECTURE CAPTEUR PREPAREE :\n\n"
                f"- Port : {port}\n"
                f"- Vitesse : {baudrate} bauds\n"
                f"- Nombre d'echantillons : {n_samples}\n"
                f"{unit_line}\n"
                f"{mode_note}"
                f"CONFIRMATION REQUISE : repondez 'oui, lance la lecture' pour continuer, "
                f"ou modifiez les parametres."
            )

        # ETAPE B : confirmation obtenue, lecture reelle ou simulee
        if simulation_mode:
            values = _generate_simulated_readings(n_samples)
            banniere = (
                "MODE SIMULATION — DONNEES SYNTHETIQUES, PAS UNE LECTURE REELLE\n"
                "(aucun capteur physique connecte ; resultats generes artificiellement "
                "pour illustrer le workflow)\n\n"
            )
            filename = "lecture_simulee_capteur.csv"
        else:
            ok, info = connect_to_sensor_serial(port, baudrate)
            if not ok:
                return f"ERREUR CONNEXION CAPTEUR : {info}"
            try:
                values = _read_real_samples(port, baudrate, n_samples)
            except Exception as e:
                return f"ERREUR LECTURE CAPTEUR : {e}"
            if len(values) < n_samples:
                return (
                    f"ERREUR : seulement {len(values)}/{n_samples} echantillons "
                    f"numeriques recus sur {port} avant expiration du delai."
                )
            banniere = f"Capteur connecte : {info}\n\n"
            filename = f"lecture_reelle_{port.replace('/', '_')}.csv"

        data_container["df"] = pd.DataFrame({"value": values})
        data_container["filename"] = filename

        analyzer = create_sensor_analyzer_tool(data_container)
        resultat = analyzer.invoke({
            "analysis_type": "anomalies", "column": "value", "unit": unit,
        })

        return banniere + resultat

    return live_sensor_reading

