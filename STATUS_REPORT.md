# Rapport de statut — Agent IA SMARTOVATE

Passe de finalisation avant remise de stage. Ce document recense, dossier par
dossier, l'ensemble des outils de l'agent, les bugs réels trouvés et corrigés
au fil du développement, ce qui est explicitement hors périmètre, et les
résultats de la régression finale.

**Total : 29 outils enregistrés dans `app.agent.create_agent()`** (compté
directement par analyse du fichier, pas estimé).

**Régression finale : 40/40 tests passés (100%)**, couvrant les 29 outils
(certains testés sur plusieurs variantes/topologies).

**Statut du fix `bedrock_with_retry` (AIBED-34) : CORRIGÉ et vérifié** — voir
section dédiée en fin de document.

---

## 1. `app/tools/core/` — outils généraux (5 outils)

| Outil | Description |
|---|---|
| `get_user_info` | Récupère les infos d'un utilisateur via l'API publique JSONPlaceholder (id 1-10). |
| `run_sql_query` | Exécute une requête SQL SELECT en lecture seule sur `database/company.db` (table `employees`). |
| `web_search` | Recherche web : DuckDuckGo en premier, Tavily en fallback si DuckDuckGo échoue ou ne renvoie rien. |
| `get_weather` | Météo actuelle (Open-Meteo) pour 7 villes prédéfinies (Tunis, Sfax, Sousse, Paris, Londres, Rome, New York). |
| `python_executor` | Exécute du code Python scientifique (numpy/scipy/matplotlib) dans un environnement à builtins restreints. |

**Bugs trouvés et corrigés dans cette passe de finalisation (jamais audités avant) :**
- `search_tool.py` : si Tavily (fallback) répondait avec une liste `results` vide, la fonction renvoyait une **chaîne vide silencieuse** au lieu d'un message explicite — ambigu pour l'agent (un succès d'outil avec un contenu vide peut être mal interprété). Corrigé : retourne désormais `"Aucun résultat trouvé pour cette recherche."` dans ce cas. Vérifié : cas normal (résultats présents) inchangé, cas vide désormais explicite.
- `weather_tool.py` : `requests.get(...).json()["current"]` n'appelait jamais `raise_for_status()` — une erreur HTTP (ex: 429 rate-limit) avec un corps JSON sans clé `"current"` remontait un `KeyError` cryptique au lieu d'un message d'erreur clair. Corrigé : `raise_for_status()` ajouté avant `.json()`. Vérifié : cas normal (météo récupérée) inchangé, cas d'erreur HTTP désormais détecté proprement avec un message explicite.

**Signalé (non corrigé, hors périmètre de cette passe, comme demandé) :**
- `python_tool.py` : le sandboxing par restriction de `__builtins__` **n'est pas une isolation de sécurité réelle** — l'introspection d'objets Python (`().__class__.__bases__[0].__subclasses__()` et variantes) permet en théorie de contourner la liste blanche de builtins et d'atteindre des classes dangereuses (ex: accès fichier/sous-processus), limite connue et documentée de tout sandboxing par `exec()` restreint. De plus, `python_globals` est un **dict au niveau module, partagé par TOUS les utilisateurs du même process serveur** — des variables définies par le code d'un utilisateur restent visibles aux exécutions suivantes d'un autre utilisateur sur le même déploiement (pas d'isolation par session). Aucun correctif appliqué (audit de sécurité complet hors périmètre de cette passe, changement d'architecture non trivial).
- `sql_tool.py` : la requête complète est passée telle quelle à `cursor.execute()` (pas de requête paramétrée), mais comme l'intégralité de la requête provient de la génération du LLM (pas de substitution de valeurs utilisateur dans un template), le modèle de risque diffère de l'injection SQL classique. Le seul garde-fou est un test `startswith("select")` — ne bloque pas la lecture de tables/schéma non prévus (`sqlite_master`, etc.) si le LLM est manipulé pour le faire. `sqlite3.execute()` bloque nativement l'empilement de plusieurs instructions (une seule requête par appel), ce qui limite structurellement l'injection multi-instructions. Non corrigé (signalé explicitement comme demandé).
- `api_tool.py` : lu en entier, rien trouvé. `raise_for_status()` déjà présent. Note mineure : la description Pydantic promet une plage "1 à 10" pour `user_id`, mais seule `isdigit()` est vérifiée (pas la plage) — sans conséquence pratique car l'API externe renvoie un 404 proprement catché pour tout id hors plage.

---

## 2. `app/tools/electronics/filter*` — conception et analyse de filtres (6 outils)

| Outil | Description |
|---|---|
| `filter_designer` | Conçoit un filtre numérique (Butterworth/Chebyshev I/Chebyshev II/Elliptique/Bessel), trace magnitude/phase/retard de groupe/pôles-zéros + diagnostic de stabilité. |
| `filter_time_response` | Réponse à un échelon/impulsion, temps de stabilisation (±2%) et dépassement (%). |
| `filter_auto_design` | Calcule l'ordre minimal pour respecter un gabarit (wp/ws/gpass/gstop) + valeurs de composants réels. |
| `filter_compare` | Compare les 4 familles de filtres sur les mêmes paramètres. |
| `filter_component_values` | Valeurs de composants réels (R, C séries E24/E96) pour un circuit Sallen-Key (lowpass/highpass) ou MFB (bandpass), avec validation numérique. |
| `filter_transfer_function_analysis` | Analyse une fonction de transfert H(s)/H(z) déjà donnée par l'utilisateur (pas de conception depuis un gabarit). |

**Bugs trouvés et corrigés (sessions précédentes, référence courte) :**
- Bug de prewarping bilinéaire trouvé et **retiré** de `filter_auto_design` — appliquer la formule suggérée aggravait l'écart circuit/filtre numérique de plusieurs dizaines de dB ; vérifié numériquement avant d'écarter la correction suggérée.
- Bug de signe dans la formule notch MFB (`filter_components.py`) — `h_bp` utilisait un signe positif hérité d'un usage cascade pur, faux dès qu'il sert dans une somme algébrique (1+h_bp) ; corrigé.

**Hors scope explicite :**
- `filter_component_values` : Elliptique (toutes formes) rejeté explicitement (zéros finis, topologie non couverte de façon fiable) ; bandstop limité à l'ordre 1 (limite de topologie de la cellule notch MFB, découverte en testant — dès l'ordre 2, le rejet mesuré tombe à ~0dB au lieu du null attendu).
- `filter_auto_design` : limité à lowpass/highpass et butter/cheby1/ellip (pas bandpass/bandstop, pas bessel — pas de fonction d'ordre minimal standard pour bessel).

---

## 3. `app/tools/electronics/cem/` — compatibilité électromagnétique (5 outils)

| Outil | Description |
|---|---|
| `cem_checker` | Vérifie la conformité CEM (EN 55032/CISPR 22) sur un point de mesure unique. |
| `cem_sweep_checker` | Vérifie la conformité sur un balayage CSV multi-points, un seul type d'émission. |
| `etude_compatibilite` | Étude complète sur un CSV mêlant conduit+rayonné, avec solutions correctives suggérées par point non conforme. |
| `scpi_sweep_request` | Pilotage d'un analyseur/récepteur EMI réel via SCPI (2 appels, confirmation humaine obligatoire), bascule en simulation si aucun instrument réel. |
| `cem_inductive_coupling` | Tension induite par couplage inductif entre câbles parallèles (loi de Faraday). |

**Bugs trouvés et corrigés (référence courte) :**
- `standard` purement décoratif dans `cem_checker` (accepté sans jamais être transmis aux fonctions de limites, y compris des normes inventées) — corrigé avec `NORMES_SUPPORTEES` + validation stricte ; le même trou existait dans `cem_sweep.py`/`cem_study.py`, corrigé avec un prefix-match préservant l'usage de `scpi_sweep_request`.
- Formule di/dt du couplage inductif : `I*frequence` était l'erreur redoutée (facteur `2*pi` manquant) — implémentée et vérifiée correcte dès la conception de `cem_inductive_coupling` (`I*2*pi*frequence`).

**Hors scope explicite :** empiétement/commutation cadre CEM non applicable ici (voir section power_converters) ; harmoniques réseau/facteur de puissance non couverts par ces outils.

---

## 4. `app/tools/electronics/sensor/` — capteurs (2 outils)

| Outil | Description |
|---|---|
| `sensor_data_analyzer` | Analyse un CSV de capteur(s) uploadé (summary/anomalies/fft/trend), suggère causes probables et solutions si anomalie/tendance détectée. |
| `live_sensor_reading` | Lecture en direct via port série (2 appels, confirmation humaine obligatoire), bascule en simulation si aucun capteur réel — réutilise `sensor_data_analyzer` en interne pour l'analyse. |

**Bugs trouvés et corrigés (référence courte) :**
- `_compute_trend()` : condition de garde `residual_std == 0 or` inversait silencieusement la classification stable/tendance — retirée.
- `suggere_causes_solutions()` : détection d'unité par sous-chaîne (`"c" in unit_lower`) faisait matcher à tort "cm"/"cd" comme température — corrigée par tokenisation.

**Hors scope explicite :** aucune limite de portée formelle documentée au-delà du CSV single/multi-capteur.

---

## 5. `app/tools/electronics/power_converters/` — électronique de puissance (8 outils)

| Outil | Description |
|---|---|
| `chopper_designer` | Hacheurs non réversibles buck/boost/buck-boost, charge RLE ou R+filtre LC. |
| `smps_isolated_designer` | Alimentations à découpage isolées Flyback/Forward. |
| `inverter_analyzer` | Onduleur monophasé pleine onde (six-step) ou MLI sinusoïdale. |
| `rectifier_analyzer` | Redresseur PD2 monophasé, diodes ou thyristors. |
| `reversible_chopper_analyzer` | Hacheur réversible en courant (2 quadrants) ou en pont (4 quadrants, commande bipolaire). |
| `smps_bridge_designer` | Alimentations à transformateur excité des 2 côtés : push-pull, demi-pont, pont complet. |
| `three_phase_inverter_analyzer` | Onduleur triphasé pleine onde/MLI, distingue tension simple (Van) et composée (Vab). |
| `three_phase_rectifier_analyzer` | Redresseur PD3 triphasé (pont de Graetz), diodes ou thyristors. |

**Code partagé** (risque de régression silencieuse le plus élevé du projet, vérifié dans cette passe — voir régression) : `chopper_engine.py` (réutilisé par `chopper_designer`, `smps_isolated_designer::forward`, `smps_bridge_designer`) et `smps_engine.py::_run_until_converged` (convergence adaptative, réutilisée par 6 des 8 outils de ce dossier).

**Bugs réels trouvés et corrigés (référence courte, détail complet en mémoire de session) :**
- `chopper_designer` : formule `delta_Vs` correcte pour buck, fausse pour boost/buck-boost (583%/165% d'écart) — corrigée.
- `smps_isolated_designer` : erreur d'algèbre dans `L_m critique` (slip D²→D, 50-70% d'écart) — corrigée ; convergence à nombre de périodes fixe insuffisante pour grand Lm — remplacée par détection adaptative (`_run_until_converged`).
- `rectifier_analyzer` (PD2) : 3 bugs de construction de simulation — charge R restant bloquée (logique de persistance héritée de RL/RLE), nouveau couple ne pouvant pas commuter un couple déjà en conduction, comparaison à E appliquée à tort à un relais entre couples déjà actifs (le plus subtil, trouvé via un écart de 11% en régime apparemment CCM).
- `reversible_chopper_analyzer` : moyenne temporelle faussée par un pas de temps différent entre phases ON/OFF (Vmoy figé à Ve/2 quel que soit alpha) ; convention de signe E pour le quadrant II inversée par rapport à l'énoncé initial, corrigée après vérification.
- `smps_bridge_designer` : aucune correction nécessaire — formules Vs_moyen et raccourci buck-équivalent (2×fréquence, 2×rapport cyclique) confirmés exacts du premier coup (0.000-0.0071% d'écart), cas rare dans ce dossier.
- `three_phase_inverter_analyzer` : l'énoncé affirmait l'annulation des harmoniques multiples de 3 comme "identité mathématique" valable pour les 2 modes — **faux pour la MLI**, vérifié : nécessite mf entier ET multiple de 3 (mf=10 donne 39% de résidu triplen).
- `three_phase_rectifier_analyzer` : bug de démarrage (les 2 groupes d'interrupteurs devaient être éligibles simultanément, fenêtres jamais superposées à alpha=60°) — corrigé en groupes indépendants. Découverte réelle : contrairement à PD2, une charge R pure en PD3 a un vrai régime discontinu (CCM jusqu'à ~60°, DCM réel de 60° à 120°, conduction nulle au-delà). **Bug de routage** trouvé après coup (l'agent appelait `rectifier_analyzer` au lieu du nouvel outil malgré une demande explicitement triphasée) — corrigé en ajoutant un avertissement redirectionnel en tête du docstring de `rectifier_analyzer`.

**Hors scope explicite (consolidé) :** P3 (simple alternance triphasée), pont mixte (diodes+thyristors), empiétement/commutation (inductance de source Ls supposée nulle partout), MLI vectorielle (SVPWM), injection d'harmonique 3, harmoniques réseau/facteur de puissance, commande 120° (onduleur), déséquilibre de flux transformateur (push-pull, transformateur idéal supposé), temps mort/anti-chevauchement (demi-pont/pont complet), inductance de fuite/snubbers (flyback et topologies pont), charge déséquilibrée et neutre relié au bus DC (triphasé), commande unipolaire (hacheur 4 quadrants). RAG convertisseurs statiques : non traité (bloqué sur fichiers de référence non fournis).

---

## 6. `app/tools/rag/` — recherche documentaire (1 outil + infrastructure)

| Composant | Description |
|---|---|
| `search_docs` | Recherche dans 6 PDF indexés (datasheets LM741/NE555/LM158, normes EN 55032/CISPR 22, télécoms IMT). |
| `app/index_docs.py` | Script de construction de l'index FAISS initial (chunking + embeddings Titan). |
| `app/rag_uploader.py` | Widget sidebar d'ajout dynamique de PDF à l'index existant (AIBED-37). |

**`rag_tool.py` : les 2 fixs précédents relus et confirmés toujours en place.**
- Fix 1 (filtre appliqué trop tard) : filtre natif FAISS (callable) + `fetch_k=100` toujours présents (lignes 61-77).
- Fix 2 (troncature `[:4000]` risquant de couper les instructions) : budget de longueur appliqué uniquement au contexte (`_CONTEXT_BUDGET_CHARS=3000`), instructions ajoutées après, jamais tronquées — toujours en place.

**`app/index_docs.py` : lu en entier, rien trouvé.**
- Chunking : `chunk_size=1000`, `chunk_overlap=200` (20% de recouvrement, standard raisonnable).
- Modèle d'embedding : `amazon.titan-embed-text-v1` — **confirmé identique** à celui utilisé dans `init_vectorstore()` (`app/agent.py`) et dans `render_pdf_uploader` (`app/rag_uploader.py`). Aucun mismatch trouvé.

**AIBED-37 (upload dynamique de PDF) : confirmé fonctionnel de bout en bout, pas perdu ni cassé par les refactors ultérieurs.**
- Code présent (`app/rag_uploader.py`), correctement câblé (`sidebar.py` → `render_pdf_uploader(vectorstore, INDEX_DIR)` → `streamlit_app.py` passe la même instance `st.session_state.vectorstore`, mutée en place par `add_documents` puis re-sauvegardée sur disque).
- **Vérifié par un test fonctionnel réel** (copie jetable de l'index, vrais appels Bedrock) : un document synthétique ajouté via `vectorstore.add_documents()` est immédiatement retrouvé par `search_docs` dans la même session, avec le contenu exact du document ajouté (pas seulement l'écho de la question).

**Hors scope explicite :** RAG convertisseurs statiques (bloqué sur fichiers non fournis).

---

## 7. Correctif transverse — `bedrock_with_retry` (AIBED-34)

**Statut avant cette passe : NON appliqué.** Dans `app/agent.py::bedrock_with_retry`, la branche `except ClientError` sur la dernière tentative (`attempt == max_retries - 1`) faisait un **appel supplémentaire non délayé** à `original_generate.__func__(llm, ...)` au lieu de laisser l'exception remonter — un throttling persistant aurait ainsi déclenché une 4ᵉ tentative silencieuse hors du schéma de backoff annoncé (2s/4s/8s), avec une exception finale provenant de cet appel bonus plutôt qu'un `raise` propre.

**Corrigé** : la branche fait maintenant `raise` comme la branche `except Exception` générique juste en dessous (qui, elle, était déjà correcte).

**Vérifié** par un test ciblé (3 `ClientError` de type `ThrottlingException` simulées) :
```
[OK] ClientError bien remontee apres 3 tentatives (attendu 3), en 0.034s
[OK] Nombre exact de tentatives confirme (3, pas plus)
```
Exactement `max_retries=3` tentatives, aucun appel supplémentaire, exception `ClientError` propre remontée à l'appelant.

---

## 8. Régression finale

**40/40 tests passés (100%)**, couvrant les 29 outils enregistrés (certains testés sur plusieurs variantes : topologies, modes, familles de filtres) :

- 5/5 `app/tools/core/` (dont les 2 fixs de cette passe re-vérifiés sans régression du cas normal)
- 3/3 `cem/` balayage/étude/instrument + 2/2 `cem_checker`/`cem_inductive_coupling`
- 9/9 `filter*` (6 outils, dont 3 variantes de `filter_component_values`, 2 domaines pour `filter_transfer_function_analysis`)
- 1/1 `modulation_simulator`, 1/1 `rf_link_budget`
- 2/2 `sensor/` (`sensor_data_analyzer` + `live_sensor_reading`)
- 16/16 `power_converters/` (8 outils, 16 variantes topologie/mode/charge couvertes)
- 1/1 `search_docs` (RAG, vrais appels Bedrock)

Aucune régression trouvée dans le code partagé (`chopper_engine.py`, `smps_engine.py`, `_design_filter`, `sensor_analyzer` réutilisé par `live_sensor_reading`).

**Passage live (Playwright, vrais appels Bedrock, comptes de test neutralisés après coup) :** `get_weather`, `web_search`, `filter_designer`, `cem_checker`, `chopper_designer`, `search_docs` — tous confirmés avec routage correct et résultat sans erreur. Un premier passage avait signalé 2 échecs apparents sur `chopper_designer`/`search_docs` ; réisolés et rejoués immédiatement avec succès total (routage et valeurs identiques à la régression isolée) — confirmé comme bruit environnemental transitoire (déjà documenté comme pattern connu de ce projet), pas une régression réelle.
