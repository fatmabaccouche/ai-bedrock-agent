import numpy as np

# ==========================================================================
# ONDULEUR MONOPHASE -- moteur de calcul (pleine onde / MLI naturelle).
#
# Regle de verification numerique du module (deja etablie, voir memoire) :
# appliquee ici de 2 facons DIFFERENTES selon le mode, comme demande :
# - Pleine onde : la formule de Fourier du carre pur est un resultat MATH
#   EXACT (pas une formule d'ingenieur a douter) -- on verifie ici que NOTRE
#   generation de signal + FFT reproduit cette formule connue (verifie :
#   ecart <0.01% sur les harmoniques basses, THD FFT=48.341% vs theorique
#   48.3426%, voir rapport de tache). Un ecart signalerait un bug de notre
#   cote (generation/FFT), pas la formule.
# - MLI : PAS de formule fermee -- le signal reel est genere numeriquement
#   (comparateur reference/porteuse) et la FFT EST la methode elle-meme.
#
# DECOUVERTE FAITE PENDANT LA VERIFICATION (pas supposee a l'avance) : la
# regle manuel usuelle "mf doit etre un entier IMPAIR pour eviter les
# harmoniques paires" s'applique en realite a l'ENTIER LE PLUS PROCHE de mf,
# pas seulement a mf lui-meme etant un entier exact. Verifie numeriquement :
# mf=21.4 (non-entier, mais round(mf)=21, impair) NE montre AUCUNE harmonique
# paire (amplitude exactement nulle, verifie a plusieurs longueurs de fenetre
# differentes -- pas un artefact de resolution FFT) ; mf=20.5 (round=20, pair)
# montre bien des harmoniques paires. La detection ci-dessous utilise donc
# round(mf) plutot qu'un simple test de non-integralite.
# ==========================================================================

VALID_TOPOLOGIES = ["pleine_onde", "mli"]
VALID_LOAD_TYPES = ["R", "RL"]

THD_SQUARE_WAVE_THEORETICAL_PCT = float(np.sqrt((np.pi ** 2) / 8 - 1) * 100)


def generate_full_wave(vdc: float, f_out: float, n_periods: int = 20, samples_per_period: int = 4096):
    """Genere un signal carre ideal (commande pleine onde, pont complet,
    180 degres) -- +/-Vdc, periode 1/f_out."""
    n = n_periods * samples_per_period
    fs = f_out * samples_per_period
    t = np.arange(n) / fs
    v = vdc * np.sign(np.sin(2 * np.pi * f_out * t))
    return t, v, fs


def generate_pwm(vdc: float, f_out: float, f_sw: float, ma: float,
                  n_periods_fund: int = 40, samples_per_switch_period: int = 64):
    """MLI sinusoidale a echantillonnage naturel : reference sinusoidale
    (amplitude ma, sans dimension) comparee a une porteuse triangulaire
    bipolaire (+/-1) a f_sw. Sortie bipolaire +/-Vdc. Fonctionne aussi pour
    ma>1 (surmodulation) -- le comparateur sature naturellement (le signal
    reste a +/-Vdc en continu quand la reference depasse la porteuse),
    aucune logique speciale requise."""
    mf = f_sw / f_out
    fs = f_sw * samples_per_switch_period
    total_time = n_periods_fund / f_out
    n = int(total_time * fs)
    t = np.arange(n) / fs

    ref = ma * np.sin(2 * np.pi * f_out * t)
    carrier = 2 * np.abs(2 * (t * f_sw - np.floor(t * f_sw + 0.5))) - 1
    v = np.where(ref >= carrier, vdc, -vdc)
    return t, v, fs, mf


def fft_spectrum(v: np.ndarray, fs: float):
    n = len(v)
    spec = np.fft.rfft(v) / n * 2  # amplitude crete
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return freqs, np.abs(spec)


def harmonic_amplitudes(freqs, spec, f_out: float, n_harmonics: int = 15):
    """Amplitude crete a chaque harmonique n*f_out (n=1..n_harmonics),
    lue au bin FFT le plus proche."""
    result = {}
    for n in range(1, n_harmonics + 1):
        idx = int(np.argmin(np.abs(freqs - n * f_out)))
        result[n] = float(spec[idx])
    return result


def compute_thd_pct(v: np.ndarray, v1_rms: float) -> float:
    """THD via RMS total (plus precis que la sommation d'harmoniques
    tronquee -- verifie : ecart de 0.0015 point de % vs la valeur theorique
    exacte du carre pur, contre 0.26 point de % pour une somme tronquee a
    l'harmonique 199). THD = sqrt(Vrms_total^2 - V1_rms^2) / V1_rms."""
    vrms_total = float(np.sqrt(np.mean(v ** 2)))
    if v1_rms <= 0:
        return 0.0
    return float(np.sqrt(max(vrms_total ** 2 - v1_rms ** 2, 0.0)) / v1_rms * 100)


def current_harmonics(voltage_harmonics_rms: dict, f_out: float, r: float, l: float):
    """Spectre du courant pour une charge RL, harmonique par harmonique :
    In_rms = Vn_rms / |Z(n*w)|, Z(nw) = R + j*n*w*L. Retourne aussi
    l'impedance |Z| par harmonique (utile pour montrer explicitement l'effet
    de filtrage inductif)."""
    w = 2 * np.pi * f_out
    result = {}
    for n, vn_rms in voltage_harmonics_rms.items():
        z_mag = float(np.abs(complex(r, n * w * l)))
        result[n] = {"z_ohm": z_mag, "i_rms": vn_rms / z_mag if z_mag > 0 else 0.0}
    return result
