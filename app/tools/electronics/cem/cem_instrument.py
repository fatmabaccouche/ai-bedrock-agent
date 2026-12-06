import numpy as np
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from app.tools.electronics.cem.cem_sweep import cem_sweep_checker

try:
    import pyvisa
    PYVISA_AVAILABLE = True
except Exception:
    pyvisa = None
    PYVISA_AVAILABLE = False


def connect_to_instrument(address: str):
    """Tente une connexion SCPI reelle a un analyseur/recepteur EMI.

    Retourne (succes: bool, nom_modele_ou_erreur: str). Non teste contre un
    instrument physique (aucun materiel disponible dans cet environnement) --
    la sequence de commandes SCPI (*IDN?) est standard mais reste a valider
    en conditions reelles.
    """
    if not PYVISA_AVAILABLE:
        return False, (
            "pyvisa n'est pas installe ou aucun backend VISA n'est disponible "
            "sur cette machine."
        )
    try:
        rm = pyvisa.ResourceManager()
        inst = rm.open_resource(address, timeout=5000)
        idn = inst.query("*IDN?").strip()
        inst.close()
        return True, idn
    except Exception as e:
        return False, f"Connexion echouee a '{address}' : {e}"


def _run_real_sweep(address: str, freq_start_mhz: float, freq_stop_mhz: float, n_points: int):
    """Sequence SCPI standard pour un balayage sur un analyseur/recepteur EMI.

    Non teste contre un instrument physique. Commandes basees sur le sous-ensemble
    SCPI commun aux analyseurs de spectre/recepteurs EMI (ex: familles Rohde &
    Schwarz / Keysight) ; a adapter/valider selon le modele reel utilise.
    """
    rm = pyvisa.ResourceManager()
    inst = rm.open_resource(address, timeout=15000)
    try:
        inst.write(f":FREQ:STAR {freq_start_mhz}MHZ")
        inst.write(f":FREQ:STOP {freq_stop_mhz}MHZ")
        inst.write(f":SWE:POIN {n_points}")
        inst.write(":INIT:IMM")
        inst.query("*OPC?")
        raw = inst.query(":TRAC:DATA? TRACE1")
        levels = [float(v) for v in raw.strip().split(",") if v.strip()]
        freqs = np.linspace(freq_start_mhz, freq_stop_mhz, len(levels)).tolist()
        return freqs, levels
    finally:
        inst.close()


def _generate_simulated_sweep(freq_start_mhz: float, freq_stop_mhz: float, n_points: int, emission_type: str):
    """Genere un balayage synthetique plausible : bruit de fond + pics simules
    a des frequences typiques de sources de perturbation (ex: alimentation a
    decoupage vers 1-2MHz)."""
    rng = np.random.default_rng()
    freqs = np.linspace(freq_start_mhz, freq_stop_mhz, n_points)
    base = 45.0 if emission_type == "conduite" else 25.0
    levels = base + rng.normal(0, 2.5, n_points)

    span = freq_stop_mhz - freq_start_mhz
    for peak_freq, amplitude in [(1.2, (15, 25)), (1.8, (10, 18))]:
        if freq_start_mhz <= peak_freq <= freq_stop_mhz:
            width = max(0.02 * span, 0.05)
            bump = np.exp(-0.5 * ((freqs - peak_freq) / width) ** 2)
            levels += bump * rng.uniform(*amplitude)

    return freqs.tolist(), levels.tolist()


class SCPISweepInput(BaseModel):
    instrument_address: str = Field(
        default="SIMULATION",
        description="Adresse VISA de l'instrument (ex: 'TCPIP::192.168.1.100::INSTR'). "
        "Utilise 'SIMULATION' si aucun instrument reel n'est disponible."
    )
    freq_start_mhz: float = Field(description="Frequence de debut du balayage en MHz")
    freq_stop_mhz: float = Field(description="Frequence de fin du balayage en MHz")
    n_points: int = Field(default=50, description="Nombre de points du balayage (2 a 2000)")
    emission_type: str = Field(
        description="Type d'emission : 'conduite' (150kHz-30MHz) ou 'rayonnee' (30MHz-1GHz)"
    )
    equipment_class: str = Field(description="Classe de l'equipement : 'A' (industriel) ou 'B' (residentiel)")
    confirmed: bool = Field(
        default=False,
        description="Ne JAMAIS mettre a True de ta propre initiative : uniquement apres "
        "que l'utilisateur a explicitement confirme (ex: 'oui', 'confirme', 'lance') "
        "dans un message suivant sa demande initiale."
    )


@tool(args_schema=SCPISweepInput)
def scpi_sweep_request(
    instrument_address: str = "SIMULATION",
    freq_start_mhz: float = 0.15,
    freq_stop_mhz: float = 30.0,
    n_points: int = 50,
    emission_type: str = "conduite",
    equipment_class: str = "B",
    confirmed: bool = False,
) -> str:
    """
    Pilote un instrument de mesure CEM (analyseur de spectre / recepteur EMI) via
    SCPI pour lancer un balayage automatise, avec confirmation humaine obligatoire
    avant toute action reelle sur l'instrument. Fonctionne en 2 etapes : le premier
    appel (confirmed=False) ne fait jamais de mesure, il decrit ce qui sera fait et
    demande une confirmation explicite. Le second appel (confirmed=True, uniquement
    apres accord explicite de l'utilisateur dans la conversation) execute reellement
    la sequence. Si aucun instrument n'est disponible (instrument_address='SIMULATION'
    ou pyvisa absent), bascule automatiquement en mode simulation avec des donnees
    synthetiques clairement etiquetees comme telles. Utiliser pour toute demande de
    connexion a un instrument physique ou de mesure CEM automatisee.
    """

    if emission_type not in ["conduite", "rayonnee"]:
        return "ERREUR DE FORMAT : emission_type doit etre 'conduite' ou 'rayonnee'."
    if equipment_class.upper() not in ["A", "B"]:
        return "ERREUR DE FORMAT : equipment_class doit etre 'A' ou 'B'."
    if freq_start_mhz >= freq_stop_mhz:
        return "ERREUR DE FORMAT : freq_start_mhz doit etre strictement inferieure a freq_stop_mhz."
    if not (2 <= n_points <= 2000):
        return "ERREUR DE FORMAT : n_points doit etre compris entre 2 et 2000."

    simulation_mode = (not PYVISA_AVAILABLE) or instrument_address.strip().upper() == "SIMULATION"
    classe = equipment_class.upper()

    if not confirmed:
        if simulation_mode:
            mode_note = (
                "Aucun instrument reel disponible (adresse 'SIMULATION' ou pyvisa "
                "indisponible) : la mesure sera SIMULEE (donnees synthetiques, pas "
                "une mesure reelle).\n\n"
            )
        else:
            mode_note = ""
        return (
            f"DEMANDE DE MESURE CEM PREPAREE :\n\n"
            f"- Adresse instrument : {instrument_address}\n"
            f"- Plage de frequence : {freq_start_mhz} MHz a {freq_stop_mhz} MHz\n"
            f"- Nombre de points : {n_points}\n"
            f"- Type d'emission : {emission_type}\n"
            f"- Classe : {classe}\n\n"
            f"{mode_note}"
            f"CONFIRMATION REQUISE : repondez 'oui, lance la mesure' pour continuer, "
            f"ou modifiez les parametres."
        )

    # ETAPE B : confirmation obtenue, execution reelle de la sequence
    if simulation_mode:
        freqs, levels = _generate_simulated_sweep(
            freq_start_mhz, freq_stop_mhz, n_points, emission_type
        )
        standard_label = "EN55032 [MODE SIMULATION — DONNEES SYNTHETIQUES]"
        banniere = (
            "MODE SIMULATION — DONNEES SYNTHETIQUES, PAS UNE MESURE REELLE\n"
            "(aucun instrument physique connecte ; resultats generes artificiellement "
            "pour illustrer le workflow)\n\n"
        )
    else:
        ok, info = connect_to_instrument(instrument_address)
        if not ok:
            return f"ERREUR CONNEXION INSTRUMENT : {info}"
        try:
            freqs, levels = _run_real_sweep(
                instrument_address, freq_start_mhz, freq_stop_mhz, n_points
            )
        except Exception as e:
            return f"ERREUR SWEEP INSTRUMENT : {e}"
        standard_label = "EN55032"
        banniere = f"Instrument connecte : {info}\n\n"

    csv_content = "frequency_mhz,measured_level\n" + "\n".join(
        f"{f},{l}" for f, l in zip(freqs, levels)
    )

    resultat = cem_sweep_checker.invoke({
        "csv_content": csv_content,
        "emission_type": emission_type,
        "equipment_class": classe,
        "standard": standard_label,
    })

    return banniere + resultat
