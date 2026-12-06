import numpy as np
from pydantic import BaseModel, Field
from langchain_core.tools import tool

try:
    import pyvisa
    PYVISA_AVAILABLE = True
except Exception:
    pyvisa = None
    PYVISA_AVAILABLE = False


def connect_to_instrument(address: str):
    """Identique a cem_instrument.connect_to_instrument (meme sequence SCPI
    *IDN? standard) -- dupliquee ici plutot qu'importee depuis le module cem/
    pour garder ce sous-dossier communication/ autonome, meme convention que
    les autres sous-dossiers electronics/ (cem/, filter/, sensor/,
    power_converters/) qui ne dependent pas les uns des autres.

    Retourne (succes: bool, nom_modele_ou_erreur: str). Non teste contre un
    instrument physique (aucun materiel disponible dans cet environnement).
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


def _configure_and_read_am(generator_address, scope_address, carrier_freq_hz, modulating_freq_hz, modulation_index):
    """Sequence SCPI standard pour configurer une modulation AM sur un
    generateur de fonctions et lire Vmax/Vmin sur un oscilloscope.

    Non teste contre un instrument physique. Commandes basees sur le
    sous-ensemble SCPI commun aux generateurs de fonctions/oscilloscopes
    (ex: familles Keysight/Rigol) ; a adapter/valider selon le modele reel
    utilise -- meme caveat que cem_instrument._run_real_sweep.
    """
    rm = pyvisa.ResourceManager()
    gen = rm.open_resource(generator_address, timeout=15000)
    scope = rm.open_resource(scope_address, timeout=15000)
    try:
        gen.write(f":FREQ {carrier_freq_hz}")
        gen.write(":AM:INT:FUNC:SHAP SIN")
        gen.write(f":AM:INT:FREQ {modulating_freq_hz}")
        gen.write(f":AM:DEPT {modulation_index * 100}")
        gen.write(":AM:STAT ON")
        scope.query("*OPC?")
        vmax = float(scope.query(":MEAS:VMAX?"))
        vmin = float(scope.query(":MEAS:VMIN?"))
        return vmax, vmin
    finally:
        gen.close()
        scope.close()


def _configure_and_read_fm(generator_address, scope_address, carrier_freq_hz, modulating_freq_hz, modulation_index, n_samples=20):
    """Sequence SCPI standard pour configurer une modulation FM et estimer
    l'excursion de frequence Delta_f en echantillonnant la frequence
    instantanee sur l'oscilloscope (frequencemetre integre) sur environ une
    periode du signal modulant. Non teste contre un instrument physique --
    meme caveat que _configure_and_read_am."""
    rm = pyvisa.ResourceManager()
    gen = rm.open_resource(generator_address, timeout=15000)
    scope = rm.open_resource(scope_address, timeout=15000)
    try:
        delta_f_hz = modulation_index * modulating_freq_hz
        gen.write(f":FREQ {carrier_freq_hz}")
        gen.write(":FM:INT:FUNC:SHAP SIN")
        gen.write(f":FM:INT:FREQ {modulating_freq_hz}")
        gen.write(f":FM:DEV {delta_f_hz}")
        gen.write(":FM:STAT ON")
        scope.query("*OPC?")
        freqs_sample = [float(scope.query(":MEAS:FREQ?")) for _ in range(n_samples)]
        return (max(freqs_sample) - min(freqs_sample)) / 2
    finally:
        gen.close()
        scope.close()


def _generate_simulated_am_measurement(carrier_amplitude_v: float, modulation_index: float):
    """Genere une mesure Vmax/Vmin synthetique plausible : valeurs
    theoriques Vc(1+m)/Vc(1-m) plus un leger bruit gaussien realiste (~2%
    de Vc), meme esprit que cem_instrument._generate_simulated_sweep."""
    rng = np.random.default_rng()
    vmax_demande = carrier_amplitude_v * (1 + modulation_index)
    vmin_demande = carrier_amplitude_v * (1 - modulation_index)
    noise_std = max(0.02 * carrier_amplitude_v, 1e-6)
    vmax_mesure = vmax_demande + rng.normal(0, noise_std)
    vmin_mesure = vmin_demande + rng.normal(0, noise_std)
    return vmax_mesure, vmin_mesure


def _generate_simulated_fm_measurement(modulation_index: float, modulating_freq_hz: float):
    """Genere une excursion de frequence synthetique plausible : valeur
    theorique Delta_f = mf*fm plus un leger bruit gaussien realiste (~2%),
    meme esprit que _generate_simulated_am_measurement."""
    rng = np.random.default_rng()
    delta_f_demande = modulation_index * modulating_freq_hz
    noise_std = max(0.02 * delta_f_demande, 1e-6)
    return delta_f_demande + rng.normal(0, noise_std)


_TOLERANCE_PCT = 5.0


class SCPIModulationBenchInput(BaseModel):
    generator_address: str = Field(
        default="SIMULATION",
        description="Adresse VISA du generateur de fonctions (ex: 'TCPIP::192.168.1.101::INSTR'). "
        "Utilise 'SIMULATION' si aucun generateur reel disponible."
    )
    scope_address: str = Field(
        default="SIMULATION",
        description="Adresse VISA de l'oscilloscope (ex: 'TCPIP::192.168.1.102::INSTR'). "
        "Utilise 'SIMULATION' si aucun oscilloscope reel disponible."
    )
    modulation_type: str = Field(description="Type de modulation a tester : 'AM' ou 'FM'.")
    carrier_freq_hz: float = Field(description="Frequence de la porteuse fp en Hz.")
    modulating_freq_hz: float = Field(description="Frequence du signal modulant fm en Hz.")
    modulation_index: float = Field(
        description="Indice/profondeur de modulation demande : m pour AM "
        "(ideal 0 < m <= 1, m > 1 = surmodulation), mf pour FM (= Delta_f / fm)."
    )
    carrier_amplitude_v: float = Field(
        default=1.0,
        description="Amplitude de la porteuse Vc en volts. Utilisee uniquement pour AM "
        "(calcul de Vmax/Vmin attendus)."
    )
    confirmed: bool = Field(
        default=False,
        description="Ne JAMAIS mettre a True de ta propre initiative : uniquement apres "
        "que l'utilisateur a explicitement confirme (ex: 'oui', 'confirme', 'lance') "
        "dans un message suivant sa demande initiale."
    )


@tool(args_schema=SCPIModulationBenchInput)
def scpi_modulation_bench(
    generator_address: str = "SIMULATION",
    scope_address: str = "SIMULATION",
    modulation_type: str = "AM",
    carrier_freq_hz: float = 1000.0,
    modulating_freq_hz: float = 100.0,
    modulation_index: float = 0.5,
    carrier_amplitude_v: float = 1.0,
    confirmed: bool = False,
) -> str:
    """
    Pilote un banc de TP modulation (generateur de fonctions + oscilloscope) via
    SCPI, avec confirmation humaine obligatoire avant toute action reelle sur les
    instruments. Configure le generateur (frequence porteuse, frequence/amplitude
    modulante, type AM ou FM, indice/profondeur de modulation), lit sur
    l'oscilloscope Vmax/Vmin (AM, calcul de m comme dans le cours : m =
    (Vmax-Vmin)/(Vmax+Vmin)) ou l'excursion de frequence Delta_f (FM, mf =
    Delta_f/fm), et compare la valeur mesuree a la valeur demandee (verdict +
    marge, tolerance 5%). Fonctionne en 2 appels obligatoires : le premier
    (confirmed=False) ne fait jamais de mesure, il decrit ce qui sera fait et
    demande une confirmation explicite. Le second appel (confirmed=True,
    uniquement apres accord explicite de l'utilisateur) execute reellement la
    sequence. Si aucun instrument n'est disponible (adresse 'SIMULATION' ou
    pyvisa absent), bascule automatiquement en mode simulation avec des donnees
    synthetiques clairement etiquetees comme telles.
    """
    mtype = modulation_type.strip().upper()
    if mtype not in ("AM", "FM"):
        return "ERREUR DE FORMAT : modulation_type doit etre 'AM' ou 'FM'."
    if carrier_freq_hz <= 0 or modulating_freq_hz <= 0:
        return "ERREUR DE FORMAT : carrier_freq_hz et modulating_freq_hz doivent etre strictement positifs."
    if modulation_index <= 0:
        return "ERREUR DE FORMAT : modulation_index doit etre strictement positif."
    if mtype == "AM" and carrier_amplitude_v <= 0:
        return "ERREUR DE FORMAT : carrier_amplitude_v doit etre strictement positif pour AM."

    simulation_mode = (
        not PYVISA_AVAILABLE
        or generator_address.strip().upper() == "SIMULATION"
        or scope_address.strip().upper() == "SIMULATION"
    )

    if not confirmed:
        detail = (
            f"- Frequence porteuse : {carrier_freq_hz} Hz\n"
            f"- Frequence modulante : {modulating_freq_hz} Hz\n"
            f"- Type de modulation : {mtype}\n"
            f"- Indice/profondeur de modulation demande : {modulation_index}\n"
        )
        if mtype == "AM":
            detail += f"- Amplitude porteuse Vc : {carrier_amplitude_v} V\n"
        if simulation_mode:
            mode_note = (
                "Aucun generateur/oscilloscope reel disponible (adresse 'SIMULATION' ou "
                "pyvisa indisponible) : la mesure sera SIMULEE (donnees synthetiques, pas "
                "une mesure reelle).\n\n"
            )
        else:
            mode_note = ""
        return (
            f"DEMANDE DE CONFIGURATION BANC MODULATION PREPAREE :\n\n"
            f"{detail}\n"
            f"{mode_note}"
            f"CONFIRMATION REQUISE : repondez 'oui, lance la mesure' pour continuer, "
            f"ou modifiez les parametres."
        )

    # ETAPE B : confirmation obtenue, execution reelle ou simulee
    if simulation_mode:
        banniere = (
            "MODE SIMULATION — DONNEES SYNTHETIQUES, PAS UNE MESURE REELLE\n"
            "(aucun generateur/oscilloscope physique connecte ; resultats generes "
            "artificiellement pour illustrer le workflow)\n\n"
        )
        if mtype == "AM":
            vmax_mesure, vmin_mesure = _generate_simulated_am_measurement(carrier_amplitude_v, modulation_index)
        else:
            delta_f_mesure = _generate_simulated_fm_measurement(modulation_index, modulating_freq_hz)
    else:
        ok_gen, info_gen = connect_to_instrument(generator_address)
        if not ok_gen:
            return f"ERREUR CONNEXION GENERATEUR : {info_gen}"
        ok_scope, info_scope = connect_to_instrument(scope_address)
        if not ok_scope:
            return f"ERREUR CONNEXION OSCILLOSCOPE : {info_scope}"
        try:
            if mtype == "AM":
                vmax_mesure, vmin_mesure = _configure_and_read_am(
                    generator_address, scope_address, carrier_freq_hz, modulating_freq_hz, modulation_index
                )
            else:
                delta_f_mesure = _configure_and_read_fm(
                    generator_address, scope_address, carrier_freq_hz, modulating_freq_hz, modulation_index
                )
        except Exception as e:
            return f"ERREUR MESURE INSTRUMENT : {e}"
        banniere = f"Generateur connecte : {info_gen}\nOscilloscope connecte : {info_scope}\n\n"

    if mtype == "AM":
        if (vmax_mesure + vmin_mesure) == 0:
            return banniere + "ERREUR DE MESURE : Vmax + Vmin = 0, calcul de m impossible."
        m_mesure = (vmax_mesure - vmin_mesure) / (vmax_mesure + vmin_mesure)
        ecart_pct = abs(m_mesure - modulation_index) / modulation_index * 100
        verdict = "CONFORME" if ecart_pct <= _TOLERANCE_PCT else "NON CONFORME"
        return (
            banniere +
            f"RESULTAT MESURE AM :\n"
            f"- Vmax mesure : {vmax_mesure:.4f} V\n"
            f"- Vmin mesure : {vmin_mesure:.4f} V\n"
            f"- m mesure (Vmax-Vmin)/(Vmax+Vmin) : {m_mesure:.4f}\n"
            f"- m demande : {modulation_index:.4f}\n"
            f"- Ecart : {ecart_pct:.2f}%\n"
            f"- Verdict : {verdict} (tolerance {_TOLERANCE_PCT}%)"
        )
    else:
        mf_mesure = delta_f_mesure / modulating_freq_hz
        ecart_pct = abs(mf_mesure - modulation_index) / modulation_index * 100
        verdict = "CONFORME" if ecart_pct <= _TOLERANCE_PCT else "NON CONFORME"
        return (
            banniere +
            f"RESULTAT MESURE FM :\n"
            f"- Excursion de frequence mesuree (Delta_f) : {delta_f_mesure:.2f} Hz\n"
            f"- mf mesure (Delta_f/fm) : {mf_mesure:.4f}\n"
            f"- mf demande : {modulation_index:.4f}\n"
            f"- Ecart : {ecart_pct:.2f}%\n"
            f"- Verdict : {verdict} (tolerance {_TOLERANCE_PCT}%)"
        )
