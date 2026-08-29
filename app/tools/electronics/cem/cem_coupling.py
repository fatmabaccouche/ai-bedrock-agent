import math
from pydantic import BaseModel, Field
from langchain_core.tools import tool


class CEMInductiveCouplingInput(BaseModel):
    aggressor_current_a: float = Field(
        description="Courant CRETE (pas efficace/RMS) du cable agresseur, en A. "
        "Si tu ne disposes que d'un courant efficace (RMS), utilise is_rms=True "
        "plutot que de convertir toi-meme."
    )
    is_rms: bool = Field(
        default=False,
        description="Mettre a True si aggressor_current_a est une valeur efficace "
        "(RMS) plutot qu'une valeur crete : le courant sera alors multiplie par "
        "sqrt(2) avant le calcul pour obtenir le courant de crete reel."
    )
    aggressor_frequency_khz: float = Field(
        description="Frequence du signal agresseur en kHz (convention CEM du "
        "projet, plage typique 150kHz-30MHz pour les emissions conduites)"
    )
    mutual_inductance_uh_per_m: float = Field(
        description="Inductance mutuelle par metre entre les deux cables, en uH/m"
    )
    cable_length_m: float = Field(
        description="Longueur de couplage parallele entre les deux cables, en m"
    )
    immunity_limit_v: float = Field(
        description="Seuil d'immunite a respecter, en V"
    )
    victim_load_impedance_ohm: float = Field(
        default=0.0,
        description="Impedance de charge du cable victime, en ohms (optionnel). "
        "Si fournie (>0), calcule aussi le courant induit I=V/Z en information "
        "supplementaire -- n'affecte jamais le verdict."
    )


@tool(args_schema=CEMInductiveCouplingInput)
def cem_inductive_coupling(
    aggressor_current_a: float,
    aggressor_frequency_khz: float,
    mutual_inductance_uh_per_m: float,
    cable_length_m: float,
    immunity_limit_v: float,
    is_rms: bool = False,
    victim_load_impedance_ohm: float = 0.0,
) -> str:
    """
    Calcule la tension induite par couplage inductif (mutuel) entre un cable
    agresseur (parcouru par un courant variable) et un cable victime parallele,
    via la loi de Faraday : V_induit = M * di/dt, avec di/dt de crete = I_crete *
    2*pi*frequence pour un signal sinusoidal. Compare la tension induite calculee
    a un seuil d'immunite et retourne un verdict CONFORME/NON CONFORME. Utiliser
    OBLIGATOIREMENT cet outil pour toute question de couplage inductif entre
    cables paralleles (jamais de calcul manuel ou via python_executor) -- le di/dt
    de crete d'un signal sinusoidal vaut I*2*pi*f, PAS I*f.
    """
    if aggressor_current_a <= 0:
        return "ERREUR DE FORMAT : aggressor_current_a doit etre strictement positif."

    if aggressor_frequency_khz <= 0:
        return "ERREUR DE FORMAT : aggressor_frequency_khz doit etre strictement positive."

    if mutual_inductance_uh_per_m < 0:
        return "ERREUR DE FORMAT : mutual_inductance_uh_per_m ne peut pas etre negative."

    if cable_length_m <= 0:
        return "ERREUR DE FORMAT : cable_length_m doit etre strictement positive."

    if immunity_limit_v <= 0:
        return "ERREUR DE FORMAT : immunity_limit_v doit etre strictement positive."

    if victim_load_impedance_ohm < 0:
        return "ERREUR DE FORMAT : victim_load_impedance_ohm ne peut pas etre negative."

    try:
        courant_crete = aggressor_current_a * math.sqrt(2) if is_rms else aggressor_current_a

        mutuelle_totale_h = mutual_inductance_uh_per_m * cable_length_m * 1e-6
        di_dt_crete = courant_crete * 2 * math.pi * (aggressor_frequency_khz * 1000)
        v_induit_crete = mutuelle_totale_h * di_dt_crete

        marge = immunity_limit_v - v_induit_crete
        conforme = v_induit_crete <= immunity_limit_v
        verdict = "CONFORME" if conforme else "NON CONFORME"
        marge_str = (
            f"+{marge:.3f} V en dessous du seuil"
            if conforme
            else f"{abs(marge):.3f} V au-dessus du seuil"
        )

        courant_str = (
            f"{aggressor_current_a} A efficace (RMS) -> {courant_crete:.3f} A crete"
            if is_rms
            else f"{aggressor_current_a} A crete"
        )

        courant_induit_str = ""
        if victim_load_impedance_ohm > 0:
            courant_induit_a = v_induit_crete / victim_load_impedance_ohm
            courant_induit_str = (
                f"Courant induit estime (I=V/Z) : {courant_induit_a:.4f} A "
                f"(pour Z={victim_load_impedance_ohm} ohms)\n"
            )

        return (
            f"COUPLAGE INDUCTIF ENTRE CABLES PARALLELES\n\n"
            f"Courant agresseur : {courant_str}\n"
            f"Frequence agresseur : {aggressor_frequency_khz} kHz\n"
            f"Inductance mutuelle : {mutual_inductance_uh_per_m} uH/m sur "
            f"{cable_length_m} m (M total = {mutuelle_totale_h * 1e6:.3f} uH)\n"
            f"di/dt de crete : {di_dt_crete:.3e} A/s\n\n"
            f"Tension induite de crete calculee : {v_induit_crete:.3f} V\n"
            f"Seuil d'immunite : {immunity_limit_v} V\n"
            f"Marge : {marge_str}\n"
            f"{courant_induit_str}\n"
            f"VERDICT : {verdict}"
        )

    except Exception as e:
        return f"ERREUR couplage inductif : {e}."
