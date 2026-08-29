import io
import base64
import numpy as np
import scipy.signal as signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field
from langchain_core.tools import tool
import app.tools.core.python_tool as pt
from app.tools.electronics.filter.filter_components import filter_component_values

VALID_FILTER_TYPES = ["lowpass", "highpass", "bandpass", "bandstop"]
VALID_METHODS = ["butter", "cheby1", "ellip", "bessel"]


def _style_dark_axes(ax):
    ax.set_facecolor('#141414')
    ax.tick_params(colors='#a3a3a3')
    ax.xaxis.label.set_color('#a3a3a3')
    ax.yaxis.label.set_color('#a3a3a3')
    ax.title.set_color('#e5e5e5')
    for spine in ax.spines.values():
        spine.set_color('#2a2a2a')
    ax.grid(True, color='#2a2a2a', linestyle='--', alpha=0.7)


def _design_filter(
    filter_type: str,
    design_method: str,
    order: int,
    cutoff_freq: float,
    sampling_freq: float,
    cutoff_freq2: float = 0.0,
    max_order: int = 10,
):
    """Valide les parametres et concoit un filtre numerique (b, a) via scipy.

    Fonction interne partagee par filter_designer, filter_time_response,
    filter_auto_design et filter_compare -- centralise la validation et
    l'appel scipy pour eviter toute divergence entre les outils. Leve
    ValueError avec un message clair en cas de parametre invalide (les
    appelants convertissent ce message en "ERREUR DE FORMAT : ...").

    Retourne (b, a, method_name, nyq, Wn).
    """
    if filter_type not in VALID_FILTER_TYPES:
        raise ValueError(
            f"filter_type doit etre parmi {VALID_FILTER_TYPES}. "
            f"Valeur recue : '{filter_type}'"
        )

    if design_method not in VALID_METHODS:
        raise ValueError(
            f"design_method doit etre parmi {VALID_METHODS}. "
            f"Valeur recue : '{design_method}'"
        )

    if order < 1 or order > max_order:
        raise ValueError(f"order doit etre entre 1 et {max_order}.")

    if cutoff_freq <= 0 or cutoff_freq >= sampling_freq / 2:
        raise ValueError(
            f"cutoff_freq ({cutoff_freq}Hz) doit etre "
            f"inferieure a sampling_freq/2 ({sampling_freq/2}Hz) — critere de Nyquist."
        )

    nyq = sampling_freq / 2

    if filter_type in ["bandpass", "bandstop"]:
        if cutoff_freq2 <= 0 or cutoff_freq2 >= nyq:
            raise ValueError("cutoff_freq2 requis et valide pour bandpass/bandstop.")
        Wn = [cutoff_freq / nyq, cutoff_freq2 / nyq]
    else:
        Wn = cutoff_freq / nyq

    if design_method == "butter":
        b, a = signal.butter(order, Wn, btype=filter_type)
        method_name = "Butterworth"
    elif design_method == "cheby1":
        b, a = signal.cheby1(order, 1, Wn, btype=filter_type)
        method_name = "Chebyshev I (rp=1dB)"
    elif design_method == "ellip":
        b, a = signal.ellip(order, 1, 40, Wn, btype=filter_type)
        method_name = "Elliptique (rp=1dB, rs=40dB)"
    elif design_method == "bessel":
        b, a = signal.bessel(order, Wn, btype=filter_type)
        method_name = "Bessel"

    return b, a, method_name, nyq, Wn


# NOTE DE CONCEPTION (ecart deliberement assume par rapport a la demande
# initiale, verifie numeriquement avant d'etre tranche) : la demande d'origine
# prevoyait de PRE-DEFORMER cutoff_reel via f_analog = (fs/pi)*tan(pi*f/fs)
# avant de synthetiser les composants, par analogie avec le prewarping utilise
# DANS le pipeline standard bilineaire (analogique -> numerique). Verifie
# numeriquement (comparaison directe : reponse du circuit analogique, s=jw,
# vs reponse REELLE du filtre numerique via freqz, sur toute la bande utile,
# pas seulement au point de coupure) que cette transformation produit le
# CONTRAIRE de l'effet recherche : sans aucune transformation (cutoff_reel
# utilise tel quel comme wo du prototype analogique), le -3dB reel du circuit
# correspond au -3dB reel du filtre numerique a 0.02-0.06 dB pres (teste a
# 62% et 82% de Nyquist) ; avec le prewarp tan() applique, l'ecart explose
# (jusqu'a 10+ dB, le circuit "corrige" n'attenuant presque plus du tout la
# ou le filtre numerique attenue fortement). Raison : le prewarping bilineaire
# compense la deformation introduite PAR la transformee bilineaire elle-meme
# (utilisee en interne par scipy.signal.butter/cheby1/... pour PASSER de
# l'analogique au numerique) -- iCI le sens est inverse : on a DEJA un filtre
# numerique fini (Wn issu de buttord/cheb1ord/ellipord), et on cherche un
# circuit analogique STANDALONE (jamais transforme par bilineaire) dont la
# reponse s=jw directe ressemble le plus possible a celle du filtre numerique
# reel -- cela ne necessite PAS de prewarp, la substitution ne s'applique
# tout simplement pas dans ce sens. Decision : cutoff_reel est utilise
# directement (sans transformation) pour la synthese de composants ;
# reste documente ici et dans le rapport final pour transparence totale sur
# l'ecart avec la demande initiale.


def _stability_text(a) -> str:
    """Analyse la stabilite d'un filtre numerique a partir des poles (racines
    de a). Ne plante jamais -- avertit clairement si instable."""
    poles = np.roots(a)
    moduli = np.abs(poles)
    if poles.size == 0 or np.all(moduli < 1.0):
        return "Stabilite : STABLE (tous les poles sont a l'interieur du cercle unite)"
    instables = sorted(moduli[moduli >= 1.0], reverse=True)
    instables_str = ", ".join(f"{m:.4f}" for m in instables)
    return (
        f"Stabilite : INSTABLE — {len(instables)} pole(s) hors du cercle unite "
        f"(module >= 1) : [{instables_str}]"
    )


def _stability_text_from_poles(poles, domain: str) -> str:
    """Analyse de stabilite generique a partir d'un tableau de poles deja
    calcule (pas de recalcul de racines) -- domain='z' : critere |pole|<1
    (cercle unite) ; domain='s' : critere Re(pole)<0 (demi-plan gauche).
    Utilisee par filter_transfer_function_analysis (l'utilisateur fournit
    numerateur/denominateur directement, les poles sont deja calcules pour le
    trace poles-zeros -- pas de raison de les recalculer une 2e fois)."""
    poles = np.asarray(poles)
    if domain == "z":
        moduli = np.abs(poles)
        if poles.size == 0 or np.all(moduli < 1.0):
            return "Stabilite : STABLE (tous les poles sont a l'interieur du cercle unite)"
        instables = sorted(moduli[moduli >= 1.0], reverse=True)
        instables_str = ", ".join(f"{m:.4f}" for m in instables)
        return (
            f"Stabilite : INSTABLE — {len(instables)} pole(s) hors du cercle unite "
            f"(module >= 1) : [{instables_str}]"
        )
    else:
        if poles.size == 0 or np.all(poles.real < 0):
            return "Stabilite : STABLE (tous les poles ont une partie reelle negative)"
        instables = poles[poles.real >= 0]
        instables_str = ", ".join(f"{p.real:.4f}{'+' if p.imag >= 0 else ''}{p.imag:.4f}j" for p in instables)
        return (
            f"Stabilite : INSTABLE — {instables.size} pole(s) a partie reelle >= 0 "
            f"(demi-plan droit ou axe imaginaire) : [{instables_str}]"
        )


def _plot_analysis_grid(
    freqs_hz, magnitude_db, phase_deg, gd_values, gd_ylabel,
    zeros, poles, domain: str, title_suffix: str,
    cutoff_markers=None, mag_ylim=None,
):
    """Grille 2x2 (magnitude, phase, retard de groupe, poles-zeros) partagee
    entre filter_designer et filter_transfer_function_analysis -- centralise
    le style/mise en page pour eviter toute divergence visuelle entre les 2
    outils. domain='z' : reference cercle unite dans le plan poles-zeros ;
    domain='s' : reference axe imaginaire (Re=0), representation differente
    (pas de notion de cercle unite en continu). Retourne la figure matplotlib
    (dark theme deja applique), non sauvegardee -- l'appelant gere savefig."""
    plt.close("all")
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13, 9))
    fig.patch.set_facecolor('#1a1a1a')
    for ax in [ax1, ax2, ax3, ax4]:
        _style_dark_axes(ax)

    def _mark_cutoffs(ax):
        for f in (cutoff_markers or []):
            ax.axvline(x=f, color='#22c55e', linestyle='--', linewidth=1)

    # Magnitude
    ax1.plot(freqs_hz, magnitude_db, color='#6366f1', linewidth=2)
    ax1.axhline(y=-3, color='#f97316', linestyle='--', linewidth=1, label='-3 dB')
    _mark_cutoffs(ax1)
    ax1.set_title(f'Magnitude — {title_suffix}', color='#e5e5e5', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Frequence (Hz)')
    ax1.set_ylabel('Magnitude (dB)')
    if mag_ylim is not None:
        ax1.set_ylim(mag_ylim)
    ax1.legend(facecolor='#1a1a1a', edgecolor='#2a2a2a', labelcolor='#a3a3a3', fontsize=9)

    # Phase
    ax2.plot(freqs_hz, phase_deg, color='#f97316', linewidth=2)
    _mark_cutoffs(ax2)
    ax2.set_title('Phase', color='#e5e5e5', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Frequence (Hz)')
    ax2.set_ylabel('Phase (degres)')

    # Retard de groupe
    ax3.plot(freqs_hz, gd_values, color='#eab308', linewidth=2)
    _mark_cutoffs(ax3)
    ax3.set_title('Retard de groupe', color='#e5e5e5', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Frequence (Hz)')
    ax3.set_ylabel(gd_ylabel)

    # Poles-zeros
    if domain == "z":
        theta = np.linspace(0, 2 * np.pi, 200)
        ax4.plot(np.cos(theta), np.sin(theta), color='#404040', linestyle=':', linewidth=1)
        ax4.set_aspect('equal', adjustable='box')
        pz_title = 'Poles-zeros (plan Z)'
    else:
        ax4.axvline(x=0, color='#404040', linestyle=':', linewidth=1.5)
        pz_title = 'Poles-zeros (plan S)'
    ax4.axhline(0, color='#404040', linewidth=0.5)
    ax4.axvline(0, color='#404040', linewidth=0.5)
    if zeros.size:
        ax4.scatter(zeros.real, zeros.imag, marker='o', s=80,
                    facecolors='none', edgecolors='#22c55e', label='Zeros', zorder=5)
    if poles.size:
        ax4.scatter(poles.real, poles.imag, marker='x', s=80,
                    color='#ef4444', label='Poles', zorder=5)
    ax4.set_title(pz_title, color='#e5e5e5', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Re')
    ax4.set_ylabel('Im')
    ax4.legend(facecolor='#1a1a1a', edgecolor='#2a2a2a', labelcolor='#a3a3a3', fontsize=9)

    plt.tight_layout(pad=2.0)
    return fig


class FilterDesignInput(BaseModel):
    filter_type: str = Field(
        description="Type de filtre : 'lowpass', 'highpass', 'bandpass', 'bandstop'"
    )
    design_method: str = Field(
        description="Methode de conception : 'butter' (Butterworth), 'cheby1' (Chebyshev I), 'ellip' (Elliptique), 'bessel'"
    )
    order: int = Field(
        description="Ordre du filtre, entre 1 et 10"
    )
    cutoff_freq: float = Field(
        description="Frequence de coupure en Hz (pour bandpass/bandstop : frequence basse)"
    )
    sampling_freq: float = Field(
        description="Frequence d'echantillonnage en Hz (doit etre superieure a 2x la frequence de coupure)"
    )
    cutoff_freq2: float = Field(
        default=0.0,
        description="Deuxieme frequence de coupure en Hz pour bandpass/bandstop uniquement"
    )


@tool(args_schema=FilterDesignInput)
def filter_designer(
    filter_type: str,
    design_method: str,
    order: int,
    cutoff_freq: float,
    sampling_freq: float,
    cutoff_freq2: float = 0.0,
) -> str:
    """
    Conçoit un filtre numerique (Butterworth, Chebyshev, Elliptique, Bessel)
    et trace sa reponse complete : magnitude, phase, retard de groupe, et
    poles-zeros dans le plan Z. Retourne les coefficients du filtre, un
    diagnostic de stabilite, et affiche le graphique (grille 2x2).
    Utilise cet outil pour toute demande de conception de filtre numerique.
    """
    try:
        b, a, method_name, nyq, Wn = _design_filter(
            filter_type, design_method, order, cutoff_freq, sampling_freq, cutoff_freq2
        )
    except ValueError as e:
        return f"ERREUR DE FORMAT : {e}"

    try:
        # Reponse en frequence
        w, h = signal.freqz(b, a, worN=2000)
        freqs = w * sampling_freq / (2 * np.pi)
        magnitude_db = 20 * np.log10(np.abs(h) + 1e-12)
        phase_deg = np.angle(h, deg=True)

        # Retard de groupe (meme vecteur w que freqz, converti en ms)
        _, gd_samples = signal.group_delay((b, a), w=w)
        gd_ms = gd_samples / sampling_freq * 1000

        # Poles-zeros
        zeros = np.roots(b)
        poles = np.roots(a)

        cutoff_markers = [cutoff_freq, cutoff_freq2] if filter_type in ["bandpass", "bandstop"] else [cutoff_freq]
        _plot_analysis_grid(
            freqs, magnitude_db, phase_deg, gd_ms, 'Retard (ms)',
            zeros, poles, domain="z",
            title_suffix=f'{method_name} {filter_type} ordre {order}',
            cutoff_markers=cutoff_markers, mag_ylim=[-80, 5],
        )

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
        plt.close("all")
        pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

        b_str = ", ".join([f"{v:.6f}" for v in b])
        a_str = ", ".join([f"{v:.6f}" for v in a])
        stability_line = _stability_text(a)

        return (
            f"Filtre {method_name} {filter_type} ordre {order} concu avec succes.\n\n"
            f"Parametres :\n"
            f"- Frequence de coupure : {cutoff_freq} Hz\n"
            f"- Frequence d'echantillonnage : {sampling_freq} Hz\n"
            f"- Frequence de Nyquist : {nyq} Hz\n\n"
            f"Coefficients du numerateur b : [{b_str}]\n"
            f"Coefficients du denominateur a : [{a_str}]\n\n"
            f"{stability_line}\n\n"
            f"GRAPH_GENERATED — Magnitude, phase, retard de groupe et poles-zeros affiches."
        )

    except Exception as e:
        return f"ERREUR conception filtre : {e}."


@tool(args_schema=FilterDesignInput)
def filter_time_response(
    filter_type: str,
    design_method: str,
    order: int,
    cutoff_freq: float,
    sampling_freq: float,
    cutoff_freq2: float = 0.0,
) -> str:
    """
    Calcule et trace la reponse temporelle d'un filtre numerique (Butterworth,
    Chebyshev, Elliptique, Bessel) a une impulsion et a un echelon unitaires.
    Retourne le temps de stabilisation approximatif (±2% de la valeur finale)
    et le depassement en % si present. Utiliser pour toute question sur la
    reponse a un echelon/impulsion, le temps de reponse ou le depassement
    (overshoot) d'un filtre -- jamais filter_designer pour ce cas (qui ne
    trace que le domaine frequentiel).
    """
    try:
        b, a, method_name, nyq, Wn = _design_filter(
            filter_type, design_method, order, cutoff_freq, sampling_freq, cutoff_freq2
        )
    except ValueError as e:
        return f"ERREUR DE FORMAT : {e}"

    try:
        dt = 1.0 / sampling_freq
        # N proportionnel au nombre d'echantillons par cycle a la frequence de
        # coupure, pour couvrir plusieurs constantes de temps de stabilisation ;
        # borne entre 100 et 2000 echantillons pour rester raisonnable.
        n_samples = int(np.clip((sampling_freq / cutoff_freq) * 10, 100, 2000))

        t_imp, y_imp_list = signal.dimpulse((b, a, dt), n=n_samples)
        t_step, y_step_list = signal.dstep((b, a, dt), n=n_samples)
        y_imp = y_imp_list[0].flatten()
        y_step = y_step_list[0].flatten()
        t_imp = np.asarray(t_imp).flatten()
        t_step = np.asarray(t_step).flatten()

        # Valeur finale (gain continu, z=1) et temps de stabilisation a ±2%
        valeur_finale = float(np.sum(b) / np.sum(a))
        tol = 0.02 * abs(valeur_finale) if abs(valeur_finale) > 1e-9 else 0.02
        ecarts = np.abs(y_step - valeur_finale)
        hors_tolerance = np.where(ecarts > tol)[0]
        if hors_tolerance.size == 0:
            temps_stabilisation = float(t_step[0])
        elif hors_tolerance[-1] >= len(t_step) - 1:
            temps_stabilisation = None  # ne s'est jamais stabilise dans la fenetre
        else:
            temps_stabilisation = float(t_step[hors_tolerance[-1] + 1])

        if abs(valeur_finale) > 1e-9:
            depassement_pct = max(0.0, (np.max(y_step) - valeur_finale) / abs(valeur_finale) * 100)
        else:
            depassement_pct = None

        plt.close("all")
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
        fig.patch.set_facecolor('#1a1a1a')
        for ax in [ax1, ax2]:
            _style_dark_axes(ax)

        ax1.stem(t_imp, y_imp, linefmt='#6366f1', markerfmt=' ', basefmt='#404040')
        ax1.set_title(
            f'Reponse impulsionnelle — {method_name} {filter_type} ordre {order}',
            color='#e5e5e5', fontsize=12, fontweight='bold'
        )
        ax1.set_xlabel('Temps (s)')
        ax1.set_ylabel('Amplitude')

        ax2.step(t_step, y_step, color='#f97316', linewidth=1.5, where='post')
        ax2.axhline(valeur_finale, color='#22c55e', linestyle='--', linewidth=1,
                    label=f'Valeur finale = {valeur_finale:.4f}')
        if temps_stabilisation is not None:
            ax2.axvline(temps_stabilisation, color='#eab308', linestyle=':', linewidth=1.5,
                        label=f'Stabilisation ±2% = {temps_stabilisation:.4f}s')
        ax2.set_title('Reponse a l\'echelon', color='#e5e5e5', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Temps (s)')
        ax2.set_ylabel('Amplitude')
        ax2.legend(facecolor='#1a1a1a', edgecolor='#2a2a2a', labelcolor='#a3a3a3', fontsize=9)

        plt.tight_layout(pad=2.0)

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
        plt.close("all")
        pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

        stab_str = (
            f"{temps_stabilisation:.4f} s" if temps_stabilisation is not None
            else f"non atteinte dans la fenetre de {n_samples} echantillons"
        )
        overshoot_str = (
            f"{depassement_pct:.2f} %" if depassement_pct is not None
            else "non calculable (valeur finale proche de zero)"
        )

        return (
            f"REPONSE TEMPORELLE — {method_name} {filter_type} ordre {order}\n\n"
            f"Valeur finale (gain continu) : {valeur_finale:.4f}\n"
            f"Temps de stabilisation (±2%) : {stab_str}\n"
            f"Depassement (overshoot) : {overshoot_str}\n\n"
            f"GRAPH_GENERATED — Reponse impulsionnelle et reponse a l'echelon affichees."
        )

    except Exception as e:
        return f"ERREUR reponse temporelle : {e}."


class FilterAutoDesignInput(BaseModel):
    filter_type: str = Field(
        description="Type de filtre : 'lowpass' ou 'highpass' uniquement (cet outil "
        "calcule un ordre minimal a partir de 2 frequences de bande, ce qui ne se "
        "generalise pas simplement a bandpass/bandstop avec seulement wp/ws -- "
        "utiliser filter_designer avec un ordre choisi manuellement pour ces cas)"
    )
    design_method: str = Field(
        description="Methode : 'butter', 'cheby1' ou 'ellip' uniquement -- Bessel "
        "n'a pas de fonction de calcul d'ordre minimal standard dans scipy (pas "
        "d'approximation silencieuse, erreur claire si demande)"
    )
    wp: float = Field(description="Frequence de bande passante (edge) en Hz")
    ws: float = Field(description="Frequence de bande coupee (edge) en Hz")
    gpass: float = Field(description="Attenuation maximale toleree en bande passante, en dB (ex: 1)")
    gstop: float = Field(description="Attenuation minimale requise en bande coupee, en dB (ex: 40)")
    sampling_freq: float = Field(description="Frequence d'echantillonnage en Hz")


@tool(args_schema=FilterAutoDesignInput)
def filter_auto_design(
    filter_type: str,
    design_method: str,
    wp: float,
    ws: float,
    gpass: float,
    gstop: float,
    sampling_freq: float,
) -> str:
    """
    Calcule l'ordre minimal necessaire pour respecter un gabarit de filtre
    (frequences de bande passante/coupee wp/ws, attenuations gpass/gstop) via
    buttord/cheb1ord/ellipord, puis concoit le filtre avec cet ordre minimal.
    Donne aussi les valeurs de composants reels (R, C) du circuit analogique
    equivalent (via filter_component_values, avec la frequence de coupure
    numerique reelle utilisee directement -- une pre-deformation bilineaire a
    ete testee et rejetee car elle degradait la correspondance avec le filtre
    numerique reel au lieu de l'ameliorer, voir commentaire dans le code).
    Utiliser pour toute question du type "quel est l'ordre minimal pour...",
    "conçois un filtre qui respecte ce gabarit" -- jamais filter_designer qui
    demande un ordre deja choisi manuellement.
    """
    if filter_type not in ["lowpass", "highpass"]:
        return (
            "ERREUR DE FORMAT : filter_type doit etre 'lowpass' ou 'highpass' pour "
            "cet outil (le calcul d'ordre minimal a partir de wp/ws seuls ne se "
            "generalise pas a bandpass/bandstop). Utilise filter_designer avec un "
            "ordre choisi manuellement pour ces cas."
        )

    if design_method not in ["butter", "cheby1", "ellip"]:
        return (
            "ERREUR DE FORMAT : design_method doit etre 'butter', 'cheby1' ou "
            "'ellip' pour cet outil. Bessel n'a pas de fonction de calcul d'ordre "
            "minimal standard dans scipy -- utilise filter_designer avec un ordre "
            "choisi manuellement pour un filtre Bessel."
        )

    if wp <= 0 or ws <= 0:
        return "ERREUR DE FORMAT : wp et ws doivent etre strictement positives."

    nyq = sampling_freq / 2
    if wp >= nyq or ws >= nyq:
        return (
            f"ERREUR DE FORMAT : wp et ws doivent etre inferieures a "
            f"sampling_freq/2 ({nyq} Hz) — critere de Nyquist."
        )

    if gpass <= 0 or gstop <= 0:
        return "ERREUR DE FORMAT : gpass et gstop doivent etre strictement positifs."

    try:
        wp_norm = wp / nyq
        ws_norm = ws / nyq

        if design_method == "butter":
            n_min, wn_min = signal.buttord(wp_norm, ws_norm, gpass, gstop)
        elif design_method == "cheby1":
            n_min, wn_min = signal.cheb1ord(wp_norm, ws_norm, gpass, gstop)
        else:
            n_min, wn_min = signal.ellipord(wp_norm, ws_norm, gpass, gstop)

        n_min = int(n_min)
        cutoff_reel = float(wn_min) * nyq

        max_order_warning = ""
        max_order_effectif = 10
        if n_min > 10:
            max_order_effectif = n_min
            max_order_warning = (
                f"\nATTENTION : l'ordre minimal calcule ({n_min}) depasse la limite "
                f"de 10 habituellement appliquee par les autres outils de filtrage de "
                f"ce projet. Le filtre est tout de meme concu avec cet ordre reel -- "
                f"sois attentif a la sensibilite numerique des coefficients pour un "
                f"ordre aussi eleve.\n"
            )

        b, a, method_name, _, Wn = _design_filter(
            filter_type, design_method, n_min, cutoff_reel, sampling_freq,
            max_order=max_order_effectif,
        )

        w, h = signal.freqz(b, a, worN=2000)
        freqs = w * sampling_freq / (2 * np.pi)
        magnitude_db = 20 * np.log10(np.abs(h) + 1e-12)
        phase_deg = np.angle(h, deg=True)

        plt.close("all")
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
        fig.patch.set_facecolor('#1a1a1a')
        for ax in [ax1, ax2]:
            _style_dark_axes(ax)

        ax1.plot(freqs, magnitude_db, color='#6366f1', linewidth=2)
        ax1.axhline(y=-gpass, color='#f97316', linestyle='--', linewidth=1, label=f'-{gpass} dB (gpass)')
        ax1.axhline(y=-gstop, color='#ef4444', linestyle='--', linewidth=1, label=f'-{gstop} dB (gstop)')
        ax1.axvline(x=wp, color='#22c55e', linestyle=':', linewidth=1, label=f'wp={wp}Hz')
        ax1.axvline(x=ws, color='#a855f7', linestyle=':', linewidth=1, label=f'ws={ws}Hz')
        ax1.set_title(
            f'Ordre minimal N={n_min} — {method_name} {filter_type}',
            color='#e5e5e5', fontsize=12, fontweight='bold'
        )
        ax1.set_xlabel('Frequence (Hz)')
        ax1.set_ylabel('Magnitude (dB)')
        ax1.set_ylim([-max(gstop + 10, 80), 5])
        ax1.legend(facecolor='#1a1a1a', edgecolor='#2a2a2a', labelcolor='#a3a3a3', fontsize=8)

        ax2.plot(freqs, phase_deg, color='#f97316', linewidth=2)
        ax2.set_title('Phase', color='#e5e5e5', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Frequence (Hz)')
        ax2.set_ylabel('Phase (degres)')

        plt.tight_layout(pad=2.0)

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
        plt.close("all")
        pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

        b_str = ", ".join([f"{v:.6f}" for v in b])
        a_str = ", ".join([f"{v:.6f}" for v in a])
        stability_line = _stability_text(a)

        # Composants reels : voir la note de conception plus haut dans ce
        # fichier (avant _stability_text) -- verifie numeriquement qu'AUCUNE
        # pre-deformation ne doit etre appliquee ici (un circuit analogique
        # standalone, jamais repasse par une transformee bilineaire, doit
        # utiliser cutoff_reel directement pour que son -3dB reel corresponde
        # a celui du filtre numerique concu plus haut -- le prewarp tan()
        # initialement envisage produit l'effet inverse, verifie et documente).
        composants_txt = filter_component_values.invoke({
            "filter_type": filter_type,
            "design_method": design_method,
            "order": n_min,
            "cutoff_freq": cutoff_reel,
        })
        composants_section = (
            f"\nCOMPOSANTS REELS (circuit analogique equivalent) :\n"
            f"Coupure utilisee pour la synthese : {cutoff_reel:.3f} Hz (identique a la "
            f"coupure numerique -- voir note de conception dans le code : une "
            f"pre-deformation bilineaire a ete testee et rejetee, elle degradait "
            f"fortement la correspondance avec le filtre numerique reel plutot que "
            f"de l'ameliorer)\n\n"
            f"{composants_txt}\n"
        )

        return (
            f"Ordre minimal calcule automatiquement : N = {n_min}\n"
            f"{max_order_warning}\n"
            f"Filtre {method_name} {filter_type} concu avec cet ordre.\n\n"
            f"Parametres :\n"
            f"- Frequence de coupure reelle utilisee : {cutoff_reel:.3f} Hz\n"
            f"- wp = {wp} Hz, ws = {ws} Hz, gpass = {gpass} dB, gstop = {gstop} dB\n"
            f"- Frequence d'echantillonnage : {sampling_freq} Hz\n\n"
            f"Coefficients du numerateur b : [{b_str}]\n"
            f"Coefficients du denominateur a : [{a_str}]\n\n"
            f"{stability_line}\n"
            f"{composants_section}\n"
            f"GRAPH_GENERATED — Magnitude (avec gabarit) et phase affichees."
        )

    except Exception as e:
        return f"ERREUR conception automatique : {e}."


class FilterCompareInput(BaseModel):
    filter_type: str = Field(
        description="Type de filtre : 'lowpass', 'highpass', 'bandpass', 'bandstop'"
    )
    order: int = Field(description="Ordre du filtre, entre 1 et 10 (applique aux 4 methodes)")
    cutoff_freq: float = Field(description="Frequence de coupure en Hz (pour bandpass/bandstop : frequence basse)")
    sampling_freq: float = Field(description="Frequence d'echantillonnage en Hz")
    cutoff_freq2: float = Field(default=0.0, description="Deuxieme frequence de coupure en Hz pour bandpass/bandstop uniquement")


@tool(args_schema=FilterCompareInput)
def filter_compare(
    filter_type: str,
    order: int,
    cutoff_freq: float,
    sampling_freq: float,
    cutoff_freq2: float = 0.0,
) -> str:
    """
    Compare les 4 familles de filtres (Butterworth, Chebyshev I, Elliptique,
    Bessel) pour les memes parametres (type, ordre, frequences), superpose
    leurs courbes de magnitude sur un meme graphique, et indique la stabilite
    de chaque methode. Utiliser pour toute demande de comparaison entre
    familles de filtres -- jamais filter_designer qui ne traite qu'une seule
    methode a la fois.
    """
    methods = ["butter", "cheby1", "ellip", "bessel"]
    colors = {"butter": "#6366f1", "cheby1": "#f97316", "ellip": "#22c55e", "bessel": "#ec4899"}
    results = {}
    lines_txt = []

    for method in methods:
        try:
            b, a, method_name, nyq, Wn = _design_filter(
                filter_type, method, order, cutoff_freq, sampling_freq, cutoff_freq2
            )
            results[method] = (b, a, method_name)
        except ValueError as e:
            return f"ERREUR DE FORMAT : {e}"

    try:
        plt.close("all")
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.5))
        fig.patch.set_facecolor('#1a1a1a')
        for ax in [ax1, ax2]:
            _style_dark_axes(ax)

        lines_txt.append(f"COMPARAISON DES 4 FAMILLES — {filter_type} ordre {order}\n")
        lines_txt.append(f"{'Methode':<25}{'Stable'}")

        for method in methods:
            b, a, method_name = results[method]
            w, h = signal.freqz(b, a, worN=2000)
            freqs = w * sampling_freq / (2 * np.pi)
            magnitude_db = 20 * np.log10(np.abs(h) + 1e-12)
            phase_deg = np.angle(h, deg=True)

            ax1.plot(freqs, magnitude_db, color=colors[method], linewidth=1.8, label=method_name)
            ax2.plot(freqs, phase_deg, color=colors[method], linewidth=1.8, label=method_name)

            poles = np.roots(a)
            stable = "Oui" if poles.size == 0 or np.all(np.abs(poles) < 1.0) else "Non"
            lines_txt.append(f"{method_name:<25}{stable}")

        ax1.axhline(y=-3, color='#a3a3a3', linestyle=':', linewidth=1, label='-3 dB')
        if filter_type in ["bandpass", "bandstop"]:
            ax1.axvline(x=cutoff_freq, color='#404040', linestyle='--', linewidth=1)
            ax1.axvline(x=cutoff_freq2, color='#404040', linestyle='--', linewidth=1)
        else:
            ax1.axvline(x=cutoff_freq, color='#404040', linestyle='--', linewidth=1)
        ax1.set_title(f'Magnitude — comparaison {filter_type} ordre {order}',
                      color='#e5e5e5', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Frequence (Hz)')
        ax1.set_ylabel('Magnitude (dB)')
        ax1.set_ylim([-80, 5])
        ax1.legend(facecolor='#1a1a1a', edgecolor='#2a2a2a', labelcolor='#a3a3a3', fontsize=9)

        ax2.set_title('Phase — comparaison', color='#e5e5e5', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Frequence (Hz)')
        ax2.set_ylabel('Phase (degres)')
        ax2.legend(facecolor='#1a1a1a', edgecolor='#2a2a2a', labelcolor='#a3a3a3', fontsize=9)

        plt.tight_layout(pad=2.0)

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor='#1a1a1a')
        plt.close("all")
        pt.last_graph_b64 = base64.b64encode(buf.getvalue()).decode()

        lines_txt.append("\nGRAPH_GENERATED — Magnitude et phase des 4 familles superposees.")
        return "\n".join(lines_txt)

    except Exception as e:
        return f"ERREUR comparaison filtres : {e}."
