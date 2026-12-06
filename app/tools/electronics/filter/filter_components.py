import math
import numpy as np
import scipy.signal as signal
from pydantic import BaseModel, Field
from langchain_core.tools import tool

# ==========================
# SERIES DE COMPOSANTS NORMALISES (IEC 60063)
# ==========================
# Generees par la formule standard 10^(k/n) arrondie a n chiffres significatifs
# (E24 -> 2 chiffres, E96 -> 3 chiffres). Peut differer de quelques valeurs
# tres marginalement par rapport a la table IEC officielle recopiee a la main,
# mais suit la methode de construction standard.

def _generate_e_series(n: int, sig_figs: int):
    values = set()
    for k in range(n):
        v = 10 ** (k / n)
        rounded = float(f"%.{sig_figs - 1}g" % v)
        values.add(rounded)
    return sorted(values)


E24 = _generate_e_series(24, 2)
E96 = _generate_e_series(96, 3)


def _round_to_series(value: float, series: list) -> float:
    """Arrondit `value` a la valeur la plus proche de `series` (definie sur
    [1,10)), en respectant la decade (puissance de 10) d'origine."""
    if value <= 0:
        return value
    exponent = math.floor(math.log10(value))
    mantissa = value / (10 ** exponent)
    nearest = min(series, key=lambda s: abs(s - mantissa))
    return round(nearest * (10 ** exponent), 12)


# ==========================
# PROTOTYPE ANALOGIQUE + DENORMALISATION
# ==========================

def _analog_prototype(design_method: str, order: int):
    """Retourne (z, p, k) du prototype analogique normalise (wc=1 rad/s)."""
    if design_method == "butter":
        return signal.buttap(order)
    elif design_method == "cheby1":
        return signal.cheb1ap(order, 1)  # rp=1dB, coherent avec filter_tool.py
    elif design_method == "bessel":
        return signal.besselap(order, norm="delay")
    else:
        raise ValueError(f"design_method '{design_method}' non gere par _analog_prototype")


def _group_poles(poles: np.ndarray):
    """Groupe les poles en sections : paires complexes conjuguees (2e ordre)
    et poles reels isoles (1er ordre). Retourne une liste de listes (1 ou 2
    poles par groupe)."""
    remaining = list(poles)
    groups = []
    while remaining:
        p = remaining.pop(0)
        if abs(p.imag) < 1e-9:
            groups.append([p])
        else:
            # Cherche le conjugue le plus proche parmi les restants
            conj_idx = min(
                range(len(remaining)),
                key=lambda i: abs(remaining[i] - np.conj(p))
            )
            p_conj = remaining.pop(conj_idx)
            groups.append([p, p_conj])
    return groups


# ==========================
# SYNTHESE SALLEN-KEY (tout-pole : Butterworth / Chebyshev I / Bessel)
# ==========================

_R_TARGET_CANDIDATES = [1_000.0, 2_200.0, 4_700.0, 10_000.0, 22_000.0, 47_000.0, 100_000.0]


def _synthesize_2nd_order_lp(omega0: float, q: float):
    """Sallen-Key passe-bas, gain unitaire, resistances egales (R1=R2=R).
    C2 = 4*Q^2*C1, R = 1/(2*Q*omega0*C1). Essaie plusieurs valeurs de depart
    pour C1 (correspondant a differentes resistances cibles typiques) et
    garde celle qui minimise l'erreur relative combinee sur omega0/Q apres
    arrondi E24/E96 -- l'arrondi aux series normalisees est la principale
    source d'erreur, ce choix la reduit sans changer la topologie/formule."""
    f0 = omega0 / (2 * math.pi)
    best = None
    for r_target in _R_TARGET_CANDIDATES:
        c1_theo = 1.0 / (2 * math.pi * f0 * r_target)
        c1_theo = min(max(c1_theo, 1e-9), 100e-9)
        c1 = _round_to_series(c1_theo, E24)
        c2_theo = 4 * q ** 2 * c1
        c2 = _round_to_series(c2_theo, E24)
        r_theo = 1.0 / (2 * q * omega0 * c1)
        r = _round_to_series(r_theo, E96)

        omega0_reel = 1.0 / (r * math.sqrt(c1 * c2))
        q_reel = math.sqrt(c2 / c1) / 2.0
        err = abs(omega0_reel / omega0 - 1) + abs(q_reel / q - 1)
        if best is None or err < best[0]:
            best = (err, r, c1, c2, omega0_reel, q_reel)

    _, r, c1, c2, omega0_reel, q_reel = best
    return {
        "topologie": "Sallen-Key passe-bas (gain unitaire, R1=R2)",
        "R1": r, "R2": r, "C1": c1, "C2": c2,
        "omega0_theo": omega0, "q_theo": q,
        "omega0_reel": omega0_reel, "q_reel": q_reel,
    }


def _synthesize_2nd_order_hp(omega0: float, q: float):
    """Sallen-Key passe-haut, gain unitaire, capacites egales (C1=C2=C).
    R1 = 4*Q^2*R2, C = 1/(2*Q*omega0*R2) -- dual du passe-bas. Meme recherche
    multi-candidats que le passe-bas pour minimiser l'erreur d'arrondi."""
    f0 = omega0 / (2 * math.pi)
    best = None
    for r2_target in _R_TARGET_CANDIDATES:
        c_theo = 1.0 / (2 * math.pi * f0 * r2_target)
        c_theo = min(max(c_theo, 1e-9), 100e-9)
        c = _round_to_series(c_theo, E24)
        r2_theo = 1.0 / (2 * q * omega0 * c)
        r2 = _round_to_series(r2_theo, E96)
        r1_theo = 4 * q ** 2 * r2
        r1 = _round_to_series(r1_theo, E96)

        omega0_reel = 1.0 / (c * math.sqrt(r1 * r2))
        q_reel = math.sqrt(r1 / r2) / 2.0
        err = abs(omega0_reel / omega0 - 1) + abs(q_reel / q - 1)
        if best is None or err < best[0]:
            best = (err, r1, r2, c, omega0_reel, q_reel)

    _, r1, r2, c, omega0_reel, q_reel = best
    return {
        "topologie": "Sallen-Key passe-haut (gain unitaire, C1=C2)",
        "R1": r1, "R2": r2, "C1": c, "C2": c,
        "omega0_theo": omega0, "q_theo": q,
        "omega0_reel": omega0_reel, "q_reel": q_reel,
    }


def _synthesize_1st_order(omega0: float, is_highpass: bool):
    """Section RC du 1er ordre pour un pole reel isole (ordre impair)."""
    f0 = omega0 / (2 * math.pi)
    c_theo = 1.0 / (2 * math.pi * f0 * 10_000.0)
    c_theo = min(max(c_theo, 1e-9), 100e-9)
    c = _round_to_series(c_theo, E24)
    r_theo = 1.0 / (omega0 * c)
    r = _round_to_series(r_theo, E96)
    omega0_reel = 1.0 / (r * c)
    return {
        "topologie": f"RC 1er ordre ({'passe-haut' if is_highpass else 'passe-bas'})",
        "R1": r, "C1": c,
        "omega0_theo": omega0, "q_theo": None,
        "omega0_reel": omega0_reel, "q_reel": None,
    }


def _section_response(section: dict, w: np.ndarray, is_highpass: bool, use_real: bool):
    """Reponse en frequence (complexe) d'une section, a partir de ses valeurs
    theoriques ou reelles (arrondies), suivant use_real."""
    suffix = "reel" if use_real else "theo"
    omega0 = section[f"omega0_{suffix}"]
    q = section.get(f"q_{suffix}")
    s = 1j * w
    kind = section.get("kind", "lp_hp")
    if kind == "bandpass":
        gain = section[f"gain_{suffix}"]
        # Cellule MFB reelle inverseuse (signe negatif) -- sans consequence en
        # cascade bandpass pure (seule |H| est validee), mais OBLIGATOIRE pour
        # le notch ci-dessous ou le signe relatif entre "1" et h_bp compte
        # algebriquement (H_bp(j*omega0) doit valoir -gain, pas +gain, pour
        # que -(1+h_bp) s'annule exactement quand gain=1).
        return -gain * (omega0 / q) * s / (s ** 2 + (omega0 / q) * s + omega0 ** 2)
    if kind == "notch":
        gain = section[f"gain_{suffix}"]
        h_bp = -gain * (omega0 / q) * s / (s ** 2 + (omega0 / q) * s + omega0 ** 2)
        return -(1.0 + h_bp)
    if q is None:
        # 1er ordre
        if is_highpass:
            return s / (s + omega0)
        return omega0 / (s + omega0)
    if is_highpass:
        return s ** 2 / (s ** 2 + (omega0 / q) * s + omega0 ** 2)
    return omega0 ** 2 / (s ** 2 + (omega0 / q) * s + omega0 ** 2)


# ==========================
# SYNTHESE MFB PASSE-BANDE + NOTCH (bandpass/bandstop, tout-pole)
# ==========================
# Topologie MFB passe-bande retenue (verifiee par analyse nodale symbolique et
# recoupement numerique) : R1 (Vin->Va), R3 (Va->GND), C1 (Va->Vn), R2 (Vn->Vout,
# Vn = masse virtuelle), C2 (Va->Vout, contre-reaction directe en plus de R2).
# Avec C1=C2=C : R1=Q/(C*G*w0), R2=2*Q/(C*w0), R3=Q/(C*w0*(2*Q^2-G)) ou G est le
# gain (sans dimension) au centre de bande. Contrainte de realisabilite : 2*Q^2>G.
#
# Le passe-coupe (notch) reutilise cette meme cellule MFB (avec G=1 nominal) en
# sommant Vin et sa version filtree passe-bande dans un amplificateur sommateur
# inverseur a resistances egales (Ra=Rb=Rf) : Vout = -(Vin + Vbp). Ce choix (plutot
# qu'un Twin-T) reutilise les formules MFB deja validees (moins de risque qu'une
# nouvelle topologie) et evite la sensibilite du Twin-T a l'appariement precis de
# composants, plus fragile face a l'arrondi E24/E96.

_C_TARGET_CANDIDATES = [1e-9, 4.7e-9, 10e-9, 22e-9, 47e-9, 100e-9]


def _mfb_bp_real_response(R1: float, R2: float, R3: float, C: float):
    """Calcule omega0_reel, q_reel, gain_reel a partir des composants (arrondis
    ou non), en resolvant les coefficients du denominateur du 2nd ordre :
    den(s) = C^2*R1*R2*R3*s^2 + 2*C*R1*R3*s + (R1+R3), et en evaluant le gain
    reel par H(j*omega0_reel) (methode directe, pas de derivation algebrique
    supplementaire a verifier a la main)."""
    a = C ** 2 * R1 * R2 * R3
    b = 2 * C * R1 * R3
    c = R1 + R3
    omega0_reel = math.sqrt(c / a)
    q_reel = math.sqrt(a * c) / b

    def h(s):
        num = -C * R2 * R3 * s
        den = C ** 2 * R1 * R2 * R3 * s ** 2 + C * R1 * R3 * s + C * R1 * R3 * s + (R1 + R3)
        return num / den

    gain_reel = abs(h(1j * omega0_reel))
    return omega0_reel, q_reel, gain_reel


def _synthesize_2nd_order_bandpass(omega0: float, q: float, gain_nominal: float = 1.0):
    """Cellule MFB passe-bande, C1=C2=C. Recherche multi-candidats sur C
    (analogue a _R_TARGET_CANDIDATES pour Sallen-Key) pour minimiser l'erreur
    combinee sur omega0/Q/gain apres arrondi E24 (C) / E96 (R). Le gain cible
    est reduit sous 1.0 si necessaire pour respecter 2*Q^2 > G (sections a Q
    faible) ; une correction de gain globale (cascade) compense cet ecart."""
    gain = min(gain_nominal, 1.9 * q ** 2)
    best = None
    for c_target in _C_TARGET_CANDIDATES:
        c = _round_to_series(c_target, E24)
        r1_theo = q / (c * gain * omega0)
        r2_theo = 2 * q / (c * omega0)
        r3_theo = q / (c * omega0 * (2 * q ** 2 - gain))
        r1 = _round_to_series(r1_theo, E96)
        r2 = _round_to_series(r2_theo, E96)
        r3 = _round_to_series(r3_theo, E96)

        omega0_reel, q_reel, gain_reel = _mfb_bp_real_response(r1, r2, r3, c)
        err = (
            abs(omega0_reel / omega0 - 1)
            + abs(q_reel / q - 1)
            + abs(gain_reel / gain - 1)
        )
        if best is None or err < best[0]:
            best = (err, r1, r2, r3, c, omega0_reel, q_reel, gain_reel)

    _, r1, r2, r3, c, omega0_reel, q_reel, gain_reel = best
    return {
        "kind": "bandpass",
        "topologie": "MFB (Multiple-Feedback) passe-bande, C1=C2",
        "R1": r1, "R2": r2, "R3": r3, "C1": c, "C2": c,
        "omega0_theo": omega0, "q_theo": q, "gain_theo": gain,
        "omega0_reel": omega0_reel, "q_reel": q_reel, "gain_reel": gain_reel,
    }


def _synthesize_2nd_order_notch(omega0: float, q: float):
    """Cellule notch = cellule MFB passe-bande (gain nominal 1.0, reduit si
    Q faible) + amplificateur sommateur inverseur a resistances egales
    (Ra=Rb=Rf=10 kohms, valeur E24 exacte -- aucun arrondi introduit car le
    rapport des resistances, pas leur valeur absolue, determine le gain de
    sommation unitaire). Vout = -(Vin + Vbp) => forme notch ideale quand le
    gain MFB reel vaut 1 exactement ; tout ecart residuel apres arrondi est
    couvert par la validation numerique globale."""
    core = _synthesize_2nd_order_bandpass(omega0, q, gain_nominal=1.0)
    core["kind"] = "notch"
    core["topologie"] = (
        "Notch = cellule MFB passe-bande (gain unitaire) + sommateur inverseur "
        "resistances egales (Ra=Rb=Rf=10k)"
    )
    core["R_sum"] = 10_000.0
    return core


def _narrowband_transform(p: complex, wo: float, bw: float, is_bandstop: bool):
    """Substitution etroite-bande (par pole) : passe-bas -> passe-bande
    s_lp = (s^2+wo^2)/(bw*s), ou passe-bas -> coupe-bande s_lp = bw*s/(s^2+wo^2).
    Retourne les 2 nouveaux poles (racines de la quadratique resultante) pour
    UN pole `p` du prototype passe-bas normalise. Formule et convention (wo,
    bw) identiques a scipy.signal.lp2bp_zpk/lp2bs_zpk (verifie numeriquement
    par recoupement direct des jeux de poles, cf. tests)."""
    if is_bandstop:
        p_scaled = (bw / 2) / p
    else:
        p_scaled = p * (bw / 2)
    r = np.sqrt(p_scaled ** 2 - wo ** 2 + 0j)
    return p_scaled + r, p_scaled - r


def _bp_bs_prototype_sections(p_proto, wo: float, bw: float, is_bandstop: bool):
    """Regroupe les poles du prototype passe-bas (deja groupes par
    _group_poles : singleton reel ou paire conjuguee) et produit, pour chaque
    groupe, la ou les sections du 2nd ordre (omega0_i, q_i) du filtre
    passe-bande/coupe-bande resultant. Un pole reel isole donne 1 section (les
    2 racines de sa propre quadratique sont deja conjuguees) ; une paire
    conjuguee [p, conj(p)] donne 2 sections distinctes, en appariant chaque
    racine de la quadratique de `p` avec son propre conjugue (PAS avec l'autre
    racine de la meme quadratique) -- verifie par recoupement exact avec
    scipy.signal.lp2bp_zpk/lp2bs_zpk (ordre N -> 2N poles, jeux de poles
    identiques a 1e-6 pres)."""
    groupes = _group_poles(list(p_proto))
    sections = []
    for g in groupes:
        if len(g) == 1:
            a, b = _narrowband_transform(g[0], wo, bw, is_bandstop)
            pole = a
        else:
            p = g[0]
            a, b = _narrowband_transform(p, wo, bw, is_bandstop)
            sections.append((float(abs(a)), float(abs(a) / (2 * abs(a.real)))))
            pole = b
        sections.append((float(abs(pole)), float(abs(pole) / (2 * abs(pole.real)))))
    return sections


def _filter_component_values_bp_bs(
    filter_type: str, design_method: str, order: int, cutoff_freq: float, cutoff_freq2: float
) -> str:
    """Synthese bandpass/bandstop : cascade de cellules MFB passe-bande (ou
    notch pour bandstop), une par pole du prototype passe-bas normalise
    (regroupe en singleton reel / paire conjuguee), via la substitution
    etroite-bande standard (lp2bp/lp2bs). L'ordre double : N poles du
    prototype -> N sections du 2nd ordre -> ordre electrique effectif 2N."""
    try:
        is_bandstop = filter_type == "bandstop"

        # Limite de topologie decouverte et verifiee lors du developpement :
        # la cellule notch retenue (MFB passe-bande + sommateur) impose que le
        # zero de transmission coincide avec le pole de SA PROPRE section. Or
        # la cible exacte (scipy lp2bs_zpk) place TOUS les zeros au meme
        # centre de bande, avec des poles differents par section -- une
        # propriete geometrique du prototype tout-pole, pas une approximation.
        # Verifie algebriquement : pour un pole reel isole (ordre 1, un seul
        # pole dans tout le prototype), le pole de la section resultante tombe
        # EXACTEMENT sur le centre de bande (|pole|=wo_center, prouve car le
        # terme r du calcul de pole devient purement imaginaire) -- le zero et
        # le pole coincident alors automatiquement, sans aucune approximation.
        # Des que le prototype contient une paire de poles complexes conjugues
        # (tout ordre >= 2), les 2 sections qui en resultent ont des poles a
        # des frequences differentes du centre -- la topologie notch retenue
        # ne peut alors plus realiser le zero au bon endroit (verifie
        # numeriquement : rejet mesure ~0 dB au lieu d'un null profond).
        # Plutot que de livrer un resultat faux, le bandstop est donc limite a
        # l'ordre 1 dans cette version (corriger le cas general necessiterait
        # une cellule notch a zero independant du pole, ex. state-variable a
        # 4 amplis-op, non derivee/validee ici).
        if is_bandstop and order != 1:
            return (
                "ERREUR : synthese de composants non couverte de facon fiable pour "
                "filter_type='bandstop' avec order != 1 dans cette version. La cellule "
                "notch retenue (MFB passe-bande + sommateur) ne peut placer son zero de "
                "transmission qu'a la meme frequence que son propre pole ; or la cible "
                "exacte (transformation lp2bs) exige un zero commun au centre de bande "
                "mais des poles differents par section des que le prototype contient une "
                "paire de poles complexes (tout ordre >= 2). Verifie numeriquement : le "
                "rejet mesure tombe a ~0 dB au lieu d'un null profond pour order >= 2 -- "
                "resultat rejete plutot qu'invente. Seul order=1 (une section notch "
                "unique, zero=pole=centre de bande, exact) est couvert de facon fiable. "
                "Un bandstop d'ordre superieur necessiterait une cellule notch a zero "
                "independant du pole (ex. state-variable 4 amplis-op), non implementee "
                "dans le temps imparti."
            )

        wp = 2 * math.pi * cutoff_freq
        ws = 2 * math.pi * cutoff_freq2
        wo_center = math.sqrt(wp * ws)
        bw = ws - wp

        z_proto, p_proto, k_proto = _analog_prototype(design_method, order)

        if is_bandstop:
            z_denorm, p_denorm, k_denorm = signal.lp2bs_zpk(z_proto, p_proto, k_proto, wo=wo_center, bw=bw)
        else:
            z_denorm, p_denorm, k_denorm = signal.lp2bp_zpk(z_proto, p_proto, k_proto, wo=wo_center, bw=bw)

        section_specs = _bp_bs_prototype_sections(p_proto, wo_center, bw, is_bandstop)

        sections = []
        for omega0_i, q_i in section_specs:
            if is_bandstop:
                sections.append(_synthesize_2nd_order_notch(omega0_i, q_i))
            else:
                sections.append(_synthesize_2nd_order_bandpass(omega0_i, q_i, gain_nominal=1.0))

        # Correction de gain globale : comparaison EXACTE (pas d'echantillonnage,
        # evaluation analytique a une frequence precise) entre la cascade
        # theorique (composants non arrondis) et la cible denormalisee -- meme
        # principe que le "gain cible" DC/HF du lowpass/highpass. Pour le
        # bandpass, le point de reference naturel est le centre de bande (pic
        # du gain). Pour le bandstop, le centre de bande est au contraire le
        # zero de transmission (gain quasi-nul) : y calibrer le gain n'aurait
        # aucun sens -- on utilise donc un point profond dans la bande passante
        # (tres basse frequence, wp/1000) ou le gain cible correspond au gain
        # DC du prototype passe-bas (preserve par lp2bs_zpk, meme propriete
        # que lp2lp_zpk/lp2hp_zpk).
        w_ref = wo_center if not is_bandstop else wp / 1000.0
        h_target_center = signal.freqs_zpk(z_denorm, p_denorm, k_denorm, worN=[w_ref])[1][0]
        h_cascade_theo = np.complex128(1.0)
        for sec in sections:
            h_cascade_theo *= _section_response(sec, np.array([w_ref]), False, use_real=False)[0]
        gain_correction = float(abs(h_target_center) / abs(h_cascade_theo))
        besoin_correction = abs(gain_correction - 1.0) > 0.01

        # --- Validation numerique : cascade (valeurs arrondies) vs cible theorique ---
        w_valid = np.logspace(
            math.log10(wo_center / 20), math.log10(wo_center * 20), 800
        )
        h_target = signal.freqs_zpk(z_denorm, p_denorm, k_denorm, worN=w_valid)[1]

        h_realized = np.ones_like(w_valid, dtype=complex) * gain_correction
        for sec in sections:
            h_realized *= _section_response(sec, w_valid, False, use_real=True)

        target_db = 20 * np.log10(np.abs(h_target) + 1e-15)
        realized_db = 20 * np.log10(np.abs(h_realized) + 1e-15)
        ecart_db = np.abs(target_db - realized_db)

        # Pres d'un zero de transmission exact (bandstop), la comparaison en dB
        # devient hypersensible : un ecart infime en frequence du null reel
        # (inevitable, cause par l'arrondi E24/E96) produit un ecart en dB
        # enorme entre cible et realise, alors que les deux valeurs sont,
        # physiquement, une attenuation deja tres forte (verifie point par
        # point : l'ecart en dB diverge des que la cible descend sous ~-15 dB,
        # phenomene mathematique inherent a tout notch, pas une erreur de ce
        # circuit precis). On exclut donc de la metrique dB les frequences
        # STRICTEMENT DANS la bande de rejet demandee par l'utilisateur
        # (cutoff_freq a cutoff_freq2) -- une definition non arbitraire, ancree
        # dans la demande elle-meme plutot que dans un seuil dB choisi apres
        # coup. La profondeur de rejet reelle a l'interieur de cette bande est
        # verifiee separement (doit rester sous -20 dB, quality check distinct
        # de la fidelite de forme hors bande).
        if is_bandstop:
            mask = (w_valid < wp) | (w_valid > ws)
            if not np.any(mask):
                mask = np.ones_like(target_db, dtype=bool)
            ecart_db_metrique = ecart_db[mask]
            profondeur_reelle_db = float(np.min(realized_db[~mask])) if np.any(~mask) else float(np.min(realized_db))
            null_ok = profondeur_reelle_db < -20.0
        else:
            ecart_db_metrique = ecart_db
            mask = np.ones_like(target_db, dtype=bool)
            null_ok = True

        ecart_max = float(np.max(ecart_db_metrique))
        idx_max = int(np.argmax(ecart_db_metrique))
        w_metrique = w_valid[mask]
        freq_ecart_max = float(w_metrique[idx_max] / (2 * math.pi))

        validation_ok = ecart_max < 0.5 and null_ok

        # --- Texte de sortie ---
        f_center = wo_center / (2 * math.pi)
        transform_name = "lp2bs_zpk" if is_bandstop else "lp2bp_zpk"
        lines = [
            f"SYNTHESE DE COMPOSANTS REELS — {design_method} {filter_type} ordre {order}\n",
            f"Bande : {cutoff_freq} Hz a {cutoff_freq2} Hz (centre = {f_center:.2f} Hz, "
            f"largeur de bande = {(ws-wp)/(2*math.pi):.2f} Hz)\n",
            f"Transformation {transform_name} (scipy) : le prototype passe-bas d'ordre "
            f"{order} ({order} poles) est denormalise en {filter_type} -- l'ordre "
            f"double par construction (chaque pole passe-bas donne une paire de poles "
            f"{filter_type}). Ordre demande {order} -> cascade de {len(sections)} "
            f"sections du 2nd ordre, ordre electrique effectif {2*order}.\n",
        ]

        for i, sec in enumerate(sections, 1):
            lines.append(f"Section {i} : {sec['topologie']}")
            lines.append(
                f"  R1 = {sec['R1']:.0f} ohms, R2 = {sec['R2']:.0f} ohms, R3 = {sec['R3']:.0f} ohms"
            )
            lines.append(f"  C1 = C2 = {sec['C1']*1e9:.3f} nF")
            if "R_sum" in sec:
                lines.append(
                    f"  Sommateur inverseur : Ra = Rb = Rf = {sec['R_sum']:.0f} ohms"
                )
            q_reel = sec["q_reel"]
            q_theo = sec["q_theo"]
            ecart_q = abs(q_reel - q_theo) / q_theo * 100
            lines.append(
                f"  omega0 theorique = {sec['omega0_theo']:.2f} rad/s "
                f"(f0={sec['omega0_theo']/(2*math.pi):.2f} Hz), "
                f"reel = {sec['omega0_reel']:.2f} rad/s "
                f"(f0={sec['omega0_reel']/(2*math.pi):.2f} Hz)"
            )
            lines.append(f"  Q theorique = {q_theo:.4f}, Q reel = {q_reel:.4f} (ecart {ecart_q:.2f}%)")
            lines.append(
                f"  Gain theorique = {sec['gain_theo']:.4f}, gain reel = {sec['gain_reel']:.4f}"
            )
            lines.append("")

        if besoin_correction:
            lines.append(
                f"GAIN GLOBAL REQUIS : {gain_correction:.4f} ({20*math.log10(gain_correction):.2f} dB) -- "
                f"a implementer en ajustant le gain d'UNE des cellules MFB (parametre G, "
                f"deja realise via R1) plutot qu'un etage supplementaire.\n"
            )

        lines.append(
            f"VALIDATION NUMERIQUE : ecart maximal = {ecart_max:.3f} dB "
            f"(a {freq_ecart_max:.2f} Hz), tolerance = 0.5 dB -> "
            f"{'OK, dans la tolerance' if validation_ok else 'DEPASSEMENT — resultat a considerer comme non fiable'}"
        )
        if is_bandstop:
            lines.append(
                f"(frequences strictement dans la bande de rejet demandee "
                f"[{cutoff_freq:.1f}, {cutoff_freq2:.1f}] Hz exclues de la metrique d'ecart "
                f"dB -- pres d'un zero de transmission, un ecart infime en frequence du null "
                f"reel (arrondi E24/E96) produit un ecart en dB enorme sans indiquer un "
                f"probleme reel. Profondeur de rejet reelle mesuree dans cette bande : "
                f"{profondeur_reelle_db:.1f} dB -- {'OK (< -20 dB)' if null_ok else 'DEPASSEMENT (>= -20 dB)'}.)"
            )

        if not validation_ok:
            lines.append(
                f"\nATTENTION : la combinaison {design_method}/{filter_type}/ordre {order} "
                f"depasse la tolerance de validation. Ne pas considerer ces valeurs de "
                f"composants comme fiables sans verification supplementaire."
            )

        return "\n".join(lines)

    except Exception as e:
        return f"ERREUR synthese composants : {e}."


class FilterComponentValuesInput(BaseModel):
    filter_type: str = Field(
        description="Type de filtre : 'lowpass', 'highpass', 'bandpass' ou 'bandstop'. "
        "Les filtres a zeros finis comme l'elliptique restent hors de portee (voir "
        "design_method='ellip', message d'erreur explicite)."
    )
    design_method: str = Field(
        description="Methode : 'butter', 'cheby1' ou 'bessel' (tout-pole, synthese "
        "Sallen-Key pour lowpass/highpass, MFB/notch pour bandpass/bandstop). "
        "'ellip' n'est pas couvert de facon fiable dans cette version (zeros finis "
        "necessitant une echelle LC ou des sections notch actives) -- retourne un "
        "message explicite plutot qu'un resultat invente."
    )
    order: int = Field(
        description="Ordre du filtre, entre 1 et 8 (circuit analogique reel). Pour "
        "bandpass, l'ordre electrique effectif est le double (cascade de N sections "
        "du 2nd ordre issues des N poles du prototype passe-bas). Pour bandstop, "
        "SEUL order=1 est couvert de facon fiable dans cette version (limite de la "
        "cellule notch retenue -- voir message d'erreur explicite si order != 1)."
    )
    cutoff_freq: float = Field(
        description="Frequence de coupure en Hz (lowpass/highpass), ou borne basse "
        "de la bande (bandpass/bandstop, avec cutoff_freq2)"
    )
    cutoff_freq2: float = Field(
        default=0.0,
        description="Non utilise pour lowpass/highpass. Obligatoire (>cutoff_freq) "
        "pour bandpass/bandstop : borne haute de la bande en Hz."
    )


@tool(args_schema=FilterComponentValuesInput)
def filter_component_values(
    filter_type: str,
    design_method: str,
    order: int,
    cutoff_freq: float,
    cutoff_freq2: float = 0.0,
) -> str:
    """
    Calcule les valeurs de composants reels (R, C) d'un circuit analogique
    realisant un filtre Butterworth/Chebyshev I/Bessel passe-bas, passe-haut,
    passe-bande ou coupe-bande (notch, order=1 uniquement). Lowpass/highpass :
    cascade de sections Sallen-Key gain unitaire (2nd ordre) + section RC 1er
    ordre si l'ordre est impair. Bandpass : cascade de cellules MFB
    (Multiple-Feedback) passe-bande -- l'ordre electrique effectif double (N
    poles du prototype passe-bas -> N sections du 2nd ordre). Bandstop : une
    seule cellule notch (MFB passe-bande + sommateur inverseur), order=1
    seulement -- les ordres superieurs necessiteraient une cellule notch a
    zero de transmission independant du pole (non implementee, voir erreur
    explicite). Les valeurs sont arrondies aux series normalisees E24
    (capacites) et E96 (resistances), et la reponse en frequence reconstruite
    a partir de ces valeurs arrondies est validee numeriquement contre la
    cible theorique (ecart en dB rapporte). Utiliser pour toute demande de
    valeurs de composants, de circuit reel, RLC, ou d'implementation physique
    d'un filtre -- jamais filter_designer (qui ne donne que des coefficients
    numeriques b/a, pas un circuit). Elliptique renvoie une erreur explicite :
    zeros de transmission finis non couverts de facon fiable par cette
    version.
    """
    if filter_type not in ["lowpass", "highpass", "bandpass", "bandstop"]:
        return (
            "ERREUR DE FORMAT : filter_type doit etre parmi "
            f"['lowpass', 'highpass', 'bandpass', 'bandstop']. Valeur recue : '{filter_type}'"
        )

    if design_method not in ["butter", "cheby1", "bessel", "ellip"]:
        return (
            f"ERREUR DE FORMAT : design_method doit etre parmi "
            f"['butter', 'cheby1', 'bessel', 'ellip']. Valeur recue : '{design_method}'"
        )

    if design_method == "ellip":
        return (
            "ERREUR : synthese de composants non couverte de facon fiable pour "
            "design_method='ellip' dans cette version. Un filtre elliptique a des "
            "zeros de transmission finis qui necessitent soit une echelle LC passive "
            "doublement terminee, soit des sections biquad actives avec notch "
            "(Bainter/Boctor) -- ni l'une ni l'autre n'a ete implementee et validee "
            "de facon fiable dans le temps imparti. Utilise filter_designer pour "
            "obtenir les coefficients numeriques d'un filtre elliptique."
        )

    if order < 1 or order > 8:
        return "ERREUR DE FORMAT : order doit etre entre 1 et 8 pour la synthese de composants."

    if cutoff_freq <= 0:
        return "ERREUR DE FORMAT : cutoff_freq doit etre strictement positive."

    if filter_type in ("bandpass", "bandstop"):
        if cutoff_freq2 <= cutoff_freq:
            return (
                "ERREUR DE FORMAT : pour bandpass/bandstop, cutoff_freq2 doit etre "
                "strictement superieure a cutoff_freq (bornes basse/haute de la bande)."
            )
        return _filter_component_values_bp_bs(
            filter_type, design_method, order, cutoff_freq, cutoff_freq2
        )

    try:
        is_highpass = filter_type == "highpass"
        wo = 2 * math.pi * cutoff_freq

        z_proto, p_proto, k_proto = _analog_prototype(design_method, order)

        # Gain cible (DC pour LP, HF pour HP) -- independant de la denormalisation
        # (demontre : lp2lp_zpk/lp2hp_zpk preservent ce gain par construction).
        if len(z_proto):
            gain_cible = (k_proto * np.prod(-z_proto) / np.prod(-p_proto)).real
        else:
            gain_cible = (k_proto / np.prod(-p_proto)).real

        if is_highpass:
            z_denorm, p_denorm, k_denorm = signal.lp2hp_zpk(z_proto, p_proto, k_proto, wo=wo)
        else:
            z_denorm, p_denorm, k_denorm = signal.lp2lp_zpk(z_proto, p_proto, k_proto, wo=wo)

        groupes = _group_poles(list(p_denorm))

        sections = []
        for groupe in groupes:
            if len(groupe) == 1:
                p = groupe[0]
                omega0 = float(abs(p.real))
                sections.append(_synthesize_1st_order(omega0, is_highpass))
            else:
                p = groupe[0]
                omega0 = float(abs(p))
                q = float(abs(p) / (2 * abs(p.real)))
                if is_highpass:
                    sections.append(_synthesize_2nd_order_hp(omega0, q))
                else:
                    sections.append(_synthesize_2nd_order_lp(omega0, q))

        # Gain global requis si le prototype n'a pas un gain unitaire a la
        # reference (ex: Chebyshev I d'ordre pair, ripple en debut de bande).
        gain_correction = gain_cible  # produit des sections = 1 (gain unitaire chacune)
        besoin_correction = abs(gain_correction - 1.0) > 0.01

        # --- Validation numerique : cascade (valeurs arrondies) vs cible theorique ---
        w_valid = np.logspace(
            math.log10(wo / 10), math.log10(wo * 10), 500
        )
        h_target = signal.freqs_zpk(z_denorm, p_denorm, k_denorm, worN=w_valid)[1]

        h_realized = np.ones_like(w_valid, dtype=complex) * gain_correction
        for sec in sections:
            h_realized *= _section_response(sec, w_valid, is_highpass, use_real=True)

        target_db = 20 * np.log10(np.abs(h_target) + 1e-15)
        realized_db = 20 * np.log10(np.abs(h_realized) + 1e-15)
        ecart_db = np.abs(target_db - realized_db)
        ecart_max = float(np.max(ecart_db))
        idx_max = int(np.argmax(ecart_db))
        freq_ecart_max = float(w_valid[idx_max] / (2 * math.pi))

        validation_ok = ecart_max < 0.5

        # --- Texte de sortie ---
        lines = [
            f"SYNTHESE DE COMPOSANTS REELS — {design_method} {filter_type} ordre {order}\n",
            f"Frequence de coupure : {cutoff_freq} Hz\n",
        ]

        for i, sec in enumerate(sections, 1):
            lines.append(f"Section {i} : {sec['topologie']}")
            if "R2" in sec:
                lines.append(f"  R1 = {sec['R1']:.0f} ohms, R2 = {sec['R2']:.0f} ohms")
                lines.append(f"  C1 = {sec['C1']*1e9:.3f} nF, C2 = {sec['C2']*1e9:.3f} nF")
                q_reel = sec['q_reel']
                q_theo = sec['q_theo']
                ecart_q = abs(q_reel - q_theo) / q_theo * 100
                lines.append(
                    f"  omega0 theorique = {sec['omega0_theo']:.2f} rad/s "
                    f"(f0={sec['omega0_theo']/(2*math.pi):.2f} Hz), "
                    f"reel = {sec['omega0_reel']:.2f} rad/s "
                    f"(f0={sec['omega0_reel']/(2*math.pi):.2f} Hz)"
                )
                lines.append(f"  Q theorique = {q_theo:.4f}, Q reel = {q_reel:.4f} (ecart {ecart_q:.2f}%)")
            else:
                lines.append(f"  R1 = {sec['R1']:.0f} ohms, C1 = {sec['C1']*1e9:.3f} nF")
                lines.append(
                    f"  omega0 theorique = {sec['omega0_theo']:.2f} rad/s, "
                    f"reel = {sec['omega0_reel']:.2f} rad/s"
                )
            lines.append("")

        if besoin_correction:
            lines.append(
                f"GAIN GLOBAL REQUIS : {gain_correction:.4f} ({20*math.log10(gain_correction):.2f} dB) -- "
                f"le prototype {design_method} n'a pas un gain unitaire a la reference "
                f"(ripple de bande passante). A implementer en convertissant UNE des "
                f"sections Sallen-Key de gain unitaire en amplificateur non-inverseur "
                f"de gain G (Rf, Rg avec G=1+Rf/Rg) plutot qu'un simple suiveur.\n"
            )

        lines.append(
            f"VALIDATION NUMERIQUE : ecart maximal = {ecart_max:.3f} dB "
            f"(a {freq_ecart_max:.2f} Hz), tolerance = 0.5 dB -> "
            f"{'OK, dans la tolerance' if validation_ok else 'DEPASSEMENT — resultat a considerer comme non fiable'}"
        )

        if not validation_ok:
            lines.append(
                f"\nATTENTION : la combinaison {design_method}/{filter_type}/ordre {order} "
                f"depasse la tolerance de validation. Ne pas considerer ces valeurs de "
                f"composants comme fiables sans verification supplementaire."
            )

        return "\n".join(lines)

    except Exception as e:
        return f"ERREUR synthese composants : {e}."
