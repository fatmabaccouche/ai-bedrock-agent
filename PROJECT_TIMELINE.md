# Chronologie du projet — Agent IA SMARTOVATE

Reconstruction complète de l'historique du projet suite à la perte du sprint
planning (compte Google piraté). **Sourcé exclusivement depuis `git log`
(historique complet, horodaté) et l'état actuel du code** — aucune
reconstruction approximative depuis la mémoire. Accès Jira : voir section 3
(non disponible dans cet environnement, signalé explicitement plutôt que
supposé).

**Période couverte par les commits au moment de la reconstruction (2026-08-29) :
2026-06-16 → 2026-07-25 (25 commits).**
**Constat majeur (voir section 1.8) : une quantité substantielle de travail
postérieur à 2026-07-25 existait dans l'arborescence actuelle mais n'avait
JAMAIS été commitée** — ce document la documentait séparément, sourcée depuis
`STATUS_REPORT.md` (produit lors d'une passe de vérification antérieure) et
l'état réel du code, pas depuis git.

## 0. Mise à jour (2026-08-29, après la reconstruction ci-dessous)

Le travail décrit en section 1.8 comme "non commité" a depuis été commité
et poussé vers `origin/main`, en 7 commits logiques (`48e09e1` →
`a201ba1`) : réorganisation `app/tools/`, suite `filter*`, module
`power_converters/`, fixs `core/`+`rag_tool.py`+`modulation_tool.py`, fixs
`sensor/`, enregistrement centralisé + fix AIBED-34, documentation. Le
reste de ce document est laissé tel quel (photographie fidèle de l'état
constaté au moment de la reconstruction) — seule cette note et les
corrections de comptage (8 outils `power_converters/`, pas 9) ont été
ajoutées après coup.

---

## 1. Chronologie par phase (git log, groupé par fonctionnalité)

### 1.1 — Amorçage du projet (2026-06-16)
| Commit | Date | Message |
|---|---|---|
| `02cdb5a` | 2026-06-16 19:49 | Initial AWS Bedrock agent setup |
| `d3f5a52` | 2026-06-16 20:08 | Project organization |
| `469f15a` | 2026-06-16 20:38 | Fix gitignore and clean project |

Premiers scripts prototypes à la racine (`agent_orchestration_memory.py`,
`agent_rest_tool.py`, `agent_sql_tool.py`, `create_database.py`) + base
SQLite `company.db`/`database/create_database.py`. Le commit "Project
organization" a accidentellement committé l'intégralité de `venv/`
(des milliers de fichiers de dépendances) — nettoyé au commit suivant. Ces
scripts prototypes de la racine (`agents/` aujourd'hui) ne sont plus
importés nulle part dans le code actuel — code mort documenté, jamais
supprimé (signalé, pas d'action prise).

### 1.2 — Interface Streamlit + outils de base + déploiement initial (2026-06-21 → 2026-06-26)
| Commit | Date | Message | Fichiers principaux |
|---|---|---|---|
| `72adf75` | 2026-06-21 18:09 | Add Streamlit interface, web search, weather API and DynamoDB memory | `app/streamlit_app.py` |
| `8e61794` | 2026-06-23 12:25 | DynamoDB memory | `app/streamlit_app.py`, `Dockerfile` |
| `f4f520e` | 2026-06-24 12:49 | Deploy Streamlit AI agent with Docker, ECR and ECS | `Dockerfile`, `requirements.txt`, `task-definition.json` |
| `f1a93c1` | 2026-06-26 13:23 | **AIBED-17** : implement agent streaming for Streamlit UI | `app/streamlit_app.py` |

Première interface Streamlit fonctionnelle, premiers outils (`web_search`,
`get_weather`), mémoire DynamoDB, premier déploiement ECS/ECR/Docker.

### 1.3 — "ticket 15/29/30/31/32" : itération déploiement + API FastAPI éphémère (2026-07-02)
| Commit | Date | Message | Fichiers |
|---|---|---|---|
| `f18ac2c` | 2026-07-02 00:41 | " ticket 15 /29/30/31/32" | `Dockerfile`, `app/api.py` (créé), `app/streamlit_app.py`, `requirements.txt`, `task-definition.json` |

**Divergence trouvée en croisant avec le code actuel** (résout une question
ouverte depuis 2026-07-13, voir mémoire projet) : `app/api.py` (une API
FastAPI, mentionnée dans ce commit comme nouvellement créée) a été
**supprimé dès le commit suivant** (`f71b3b3`, "PDF upload", 2026-07-04) —
confirmé par inspection directe de l'arbre git de chaque commit
(`git ls-tree`). La suppression n'est mentionnée nulle part dans le message
de commit "PDF upload", qui ne parle que d'upload PDF. `app/api.py` n'existe
donc plus depuis le 2026-07-04 et n'apparaît dans aucun commit ultérieur —
confirmé absent du code actuel.

### 1.4 — Pipeline RAG + upload PDF dynamique (2026-07-04)
| Commit | Date | Message | Fichiers |
|---|---|---|---|
| `c19b300` | 2026-07-04 14:08 | Add RAG pipeline with FAISS + Amazon Titan Embeddings + search_docs tool | `app/index_docs.py` (créé) |
| `f71b3b3` | 2026-07-04 20:10 | PDF upload | `app/agent.py`, `app/rag_uploader.py` (créé), `app/tools/{api,python,rag,search,sql,weather}_tool.py` (créés) |

Ce commit établit la structure `app/tools/` (plate, avant réorganisation en
sous-dossiers) et le mécanisme d'upload dynamique de PDF — correspond à ce
qui est référencé ailleurs sous le nom **AIBED-37**, bien que ce numéro
n'apparaisse dans aucun message de commit (déduit du contenu, pas du
message — signalé comme déduction, pas une confirmation Jira).
**Confirmé fonctionnel dans le code actuel** (vérifié par test end-to-end
lors de la passe de vérification précédente, voir `STATUS_REPORT.md` § RAG).

### 1.5 — Retry Bedrock, UI multilingue/streaming, CI/CD (2026-07-05)
| Commit | Date | Message |
|---|---|---|
| `5a9edc1` | 13:00 | **AIBED 34** |
| `1b16c6a` | 13:09 | Multilingue FR/EN/AR |
| `2f13b79` | 13:12 | Token streaming |
| `a58985b` | 13:20 | CI/CD GitHub Actions Pipeline + RAG Citations |
| `70db814` | 13:22 | AIBED-41: fix CI/CD trigger branch master |
| `8448d43` | 13:24 | AIBED-41: trigger CI/CD pipeline |
| `cb43ddb` | 13:25 | AIBED-41: add CI/CD GitHub Actions workflow |
| `e02168b` | 19:41 | AIBED-41: CI/CD pipeline validated |

**Divergence majeure trouvée en croisant avec le code actuel** : le commit
`5a9edc1` ("AIBED 34") ajoutait `bedrock_with_retry` dans `app/agent.py`
(retry automatique sur throttling Bedrock). **Ce code contenait un bug
resté non détecté du 2026-07-05 jusqu'à la passe de vérification finale de
ce projet (2026-07-31)** : la branche `except ClientError` sur la dernière
tentative faisait un appel supplémentaire non délayé au lieu de laisser
l'exception remonter proprement — AIBED-34 a donc été commité comme
"terminé" en apparence, mais le comportement réellement livré différait de
l'intention du ticket jusqu'à sa correction (documentée dans
`STATUS_REPORT.md` § 7). **Statut réel aujourd'hui : corrigé et vérifié**
(non committé — voir section 1.8).

CI/CD : `.github/workflows/deploy.yml` existe et est configuré aujourd'hui
pour se déclencher sur push vers `main` (vérifié en lisant le fichier
actuel) — cohérent avec le nom du commit `70db814` ("fix ... branch
master") qui a vraisemblablement corrigé le déclencheur DEPUIS `master`
VERS `main`.

**Note d'hygiène de dépôt trouvée en vérifiant** (sans rapport avec le
fonctionnement du pipeline) : la branche `origin/master` sur le remote est
figée au 2ᵉ commit du projet (`d3f5a52`, "Project organization") et n'a
jamais reçu aucun des 23 commits suivants — tout le développement réel a eu
lieu sur `main`/`origin/main` (à jour, identique au commit `653aa54`
localement). `origin/HEAD` pointe encore vers `master`. Sans conséquence
pour le déploiement (le workflow surveille bien `main`), mais un
contributeur ou un correcteur clonant le dépôt sans préciser de branche
atterrirait par défaut sur une version vieille de 23 commits.

### 1.6 — Suite filter* + CEM checker + RAG avancé (2026-07-12)
| Commit | Date | Message |
|---|---|---|
| `6619a79` | 11:50 | **AIBED-44** : filter_designer tool - Butterworth, Chebyshev, Elliptic, Bessel + Bode diagram |
| `ab3c9d2` | 12:02 | **AIBED-44** : filter_designer + CEM checker EN55032/CISPR22 + Bode diagram |
| `f5d1631` | 17:15 | **AIBED-46** : RAG prompt engineering + document_filter + precise citations |

Premier `filter_tool.py` et premier `cem_tool.py` (fichiers plats, avant
réorganisation en sous-dossiers `filter/`/`cem/`).

### 1.7 — Élargissement électronique/CEM/capteurs (2026-07-23 → 2026-07-25)
| Commit | Date | Message | Fichiers principaux |
|---|---|---|---|
| `6ef4cfa` | 2026-07-23 16:26 | CEM: sweep checker + connaissances approfondies + correction diagnostic mode couplage | 35 fichiers — `cem_tool.py`, `modulation_tool.py`, `rf_link_tool.py`, `sensor_tool.py` (tous créés ici malgré le message centré sur CEM), icônes UI, `auth.py`, `conversations.py` |
| `5108970` | 2026-07-25 15:40 | CEM: etude_compatibilite + connecteur SCPI + fix bug langue (a/trace) + clarification choix outil sweep | `cem_instrument_tool.py` (créé) |
| `653aa54` | 2026-07-25 17:15 | Sensor: solutions automatiques + connexion capteur reel + fiabilite 10/10 | `sensor_instrument_tool.py` (créé) |

Commit le plus volumineux du projet (`6ef4cfa`, 2602 insertions/35
fichiers) — regroupe en réalité plusieurs fonctionnalités indépendantes
(modulation numérique, bilan de liaison RF, analyse capteurs CSV) sous un
message de commit centré uniquement sur CEM ; à noter pour la lisibilité de
l'historique, sans impact sur le fonctionnement. **`653aa54` est le DERNIER
commit du dépôt** — tout ce qui suit dans ce document n'est pas commité.

### 1.8 — Travail NON COMMITÉ (2026-07-25 soir → 2026-08-29, présent dans l'arbre de travail actuel)

**Constat central de cette reconstruction : `git log` s'arrête au
2026-07-25 17:15, mais l'arborescence actuelle du dépôt contient une
quantité de travail largement supérieure à ce que les commits montrent.**
`git status` confirme des dizaines de fichiers modifiés/ajoutés/renommés/
supprimés jamais commités. Sourcé depuis `STATUS_REPORT.md` (produit lors
d'une passe de vérification dédiée) et l'inspection directe du code actuel
— PAS depuis la mémoire approximative :

- **Réorganisation complète de `app/tools/`** en sous-dossiers `core/`,
  `electronics/{cem,filter,sensor,power_converters}/`, `rag/` (`git status`
  montre les renommages `R`/`RM` correspondants).
- **Suite `filter*` complétée** : `filter_time_response`, `filter_auto_design`,
  `filter_compare`, `filter_component_values`, `filter_transfer_function_analysis`
  (6 outils au total aujourd'hui, contre 1 au dernier commit).
- **Module `power_converters/` créé intégralement** (8 outils : `chopper_designer`,
  `smps_isolated_designer`, `inverter_analyzer`, `rectifier_analyzer`,
  `reversible_chopper_analyzer`, `smps_bridge_designer`,
  `three_phase_inverter_analyzer`, `three_phase_rectifier_analyzer`, plus les
  moteurs de simulation partagés) — **inexistant dans le dernier commit**,
  0% de ce module n'est sauvegardé dans git.
- **2 fixs `rag_tool.py`** (filtre appliqué trop tard, troncature risquant de
  couper les instructions de citation).
- **2 bugs `sensor_tool.py`/`sensor_solutions.py`** corrigés (condition de
  garde trend, détection d'unité par sous-chaîne).
- **Audit + 2 fixs `app/tools/core/`** (`search_tool.py`, `weather_tool.py`).
- **AIBED-34 réellement corrigé** (voir divergence section 1.5).
- **`STATUS_REPORT.md`** produit (présent seulement comme fichier non suivi `??`).

**Total actuel : 29 outils enregistrés dans `app.agent.create_agent()`**
(vérifié par comptage direct sur le fichier actuel) **contre exactement 15
au dernier commit** (`653aa54`, compté directement via `git show
653aa54:app/agent.py` + analyse AST, pas une estimation) : `get_user_info`,
`run_sql_query`, `web_search`, `get_weather`, `python_executor`,
`search_docs`, `filter_designer`, `cem_checker`, `cem_sweep_checker`,
`etude_compatibilite`, `scpi_sweep_request`, `modulation_simulator`,
`rf_link_budget`, `sensor_data_analyzer`, `live_sensor_reading`. **14
outils supplémentaires (48% du total actuel) existent uniquement dans
l'arbre de travail non commité.**

**Recommandation directe et urgente, compte tenu du contexte de perte de
données ayant motivé cette reconstruction** : committer ce travail dès que
possible. Une perte de la machine locale ferait perdre l'intégralité du
module `power_converters/` (8 outils, la majorité du volume de travail du
projet) et tous les fixs listés ci-dessus, sans aucune sauvegarde côté git.

**MIS À JOUR** : cette recommandation a été suivie — voir note en tête de
document. Le texte ci-dessus est laissé tel quel car il reflète fidèlement
l'état constaté au moment de la reconstruction (2026-08-29), avant le
commit/push du 2026-08-29 (voir section 0).

---

## 2. Résumé quantitatif par commit (hors `venv/`, insertions/suppressions)

| Commit | Date | Fichiers | +/− |
|---|---|---|---|
| `d3f5a52` | 2026-06-16 | 7 | +161 |
| `72adf75` | 2026-06-21 | 4 | +402 / −12 |
| `8e61794` | 2026-06-23 | 2 | +37 / −8 |
| `f4f520e` | 2026-06-24 | 3 | +50 / −3 |
| `f1a93c1` | 2026-06-26 | 1 | +169 / −102 |
| `f18ac2c` | 2026-07-02 | 5 | +810 / −248 |
| `c19b300` | 2026-07-04 | 3 | +168 / −14 |
| `f71b3b3` | 2026-07-04 | 12 | +730 / −970 |
| `5a9edc1` | 2026-07-05 | 5 | +404 / −2 |
| `1b16c6a` | 2026-07-05 | 2 | +46 / −1 |
| `2f13b79` | 2026-07-05 | 1 | +39 / −35 |
| `a58985b` | 2026-07-05 | 3 | +103 / −13 |
| `70db814` | 2026-07-05 | 1 | +1 / −1 |
| `cb43ddb` | 2026-07-05 | 1 | +73 |
| `e02168b` | 2026-07-05 | 1 | −75 |
| `6619a79` | 2026-07-12 | 8 | +636 / −213 |
| `ab3c9d2` | 2026-07-12 | 5 | +266 / −6 |
| `f5d1631` | 2026-07-12 | 2 | +67 / −30 |
| `6ef4cfa` | 2026-07-23 | 35 | +2602 / −394 |
| `5108970` | 2026-07-25 | 7 | +503 / −3 |
| `653aa54` | 2026-07-25 | 6 | +717 / −91 |

**25 commits au total** (dont les 2 premiers, `02cdb5a` et `469f15a`, non
inclus dans ce tableau car dominés par du bruit `venv/`).

---

## 3. Accès Jira

**Aucun accès Jira disponible dans cet environnement** — vérifié : aucun
outil MCP Jira/Atlassian connecté, aucune variable d'environnement Jira
dans `.env`, aucun CLI Jira installé. Impossible de lister les tickets
AIBED-* avec leur statut officiel ou de confirmer l'état réel côté Jira.

**Tickets AIBED-* identifiés uniquement par référence dans les messages de
commit** (pas une liste Jira officielle) :

| Ticket | Commit(s) référençant | Fonctionnalité correspondante | Statut dans le code actuel |
|---|---|---|---|
| AIBED-17 | `f1a93c1` | Streaming de l'agent (Streamlit) | Présent (non ré-audité dans cette passe) |
| AIBED-34 | `5a9edc1` | Retry automatique Bedrock (throttling) | **Corrigé réellement le 2026-07-31** (le commit de 2026-07-05 contenait un bug résiduel, voir 1.5) — non commité |
| AIBED-41 | `70db814`, `8448d43`, `cb43ddb`, `e02168b` | Pipeline CI/CD GitHub Actions → ECS | Présent et cohérent (`deploy.yml` déclenché sur `main`) |
| AIBED-44 | `6619a79`, `ab3c9d2` | `filter_designer` + `cem_checker` | Présent, largement étendu depuis (6 outils filter*, 5 outils cem/) |
| AIBED-46 | `f5d1631` | RAG prompt engineering, citations | Présent, ré-corrigé 2 fois depuis (non commité) |

**Tickets mentionnés dans les échanges antérieurs du projet mais SANS commit
identifiable les référençant explicitement** (ne pas supposer qu'ils
correspondent à un ticket Jira précis sans confirmation) :
- "AIBED-37" (upload PDF dynamique) — déduit du contenu du commit `f71b3b3`
  ("PDF upload"), le numéro de ticket n'apparaît nulle part dans le message.
- "AIBED-45" (analyse CSV capteurs) — correspond vraisemblablement à
  `sensor_tool.py`, créé dans `6ef4cfa` sans mention explicite du numéro.
- "AIBED-43" (bilan de liaison télécoms) — correspond vraisemblablement à
  `rf_link_tool.py`, créé dans `6ef4cfa` sans mention explicite du numéro.
- "ticket 15/29/30/31/32" (`f18ac2c`) — 5 numéros cités en vrac dans un seul
  message de commit, sans détail permettant de savoir lequel correspond à
  quelle partie du changement (Dockerfile ? app.py ? streamlit_app.py ?).

**Si un accès Jira est rétabli**, ces déductions devront être confirmées
ou corrigées directement contre les tickets réels plutôt que d'être prises
pour acquises depuis ce document.

---

## 4. Ce qu'il reste à faire (consolidé)

### 4.1 — Hors périmètre fonctionnel, documenté explicitement dans le code

**Redresseurs (`rectifier_analyzer`, `three_phase_rectifier_analyzer`) :**
- P3 (montage simple alternance triphasée)
- Pont mixte (diodes + thyristors)
- Empiétement/commutation (inductance de source Ls supposée nulle partout)
- Harmoniques réseau / facteur de puissance

**Onduleurs (`inverter_analyzer`, `three_phase_inverter_analyzer`) :**
- MLI vectorielle (SVPWM)
- Surmodulation en pleine onde
- Commande décalée (quasi-carré) / commande 120°
- Injection d'harmonique 3
- Charge déséquilibrée, neutre relié au bus DC (triphasé)

**Alimentations à découpage (`smps_isolated_designer`, `smps_bridge_designer`) :**
- Déséquilibre de flux transformateur (push-pull) — transformateur idéal supposé
- Temps mort / anti-chevauchement (demi-pont, pont complet)
- Inductance de fuite, snubbers (flyback et topologies pont)

**Hacheurs réversibles (`reversible_chopper_analyzer`) :**
- Commande unipolaire (4 quadrants)

**Filtres (`filter_component_values`, `filter_auto_design`) :**
- Elliptique : composants réels / câblage physique non couvert (zéros
  finis, topologie non fiable identifiée)
- Bandstop : limité à l'ordre 1 (limite de topologie de la cellule notch MFB)
- `filter_auto_design` : pas de bandpass/bandstop, pas de bessel

**RAG :**
- Convertisseurs statiques : **bloqué sur des fichiers de cours non
  fournis** — pas un choix de conception, une dépendance externe manquante.

### 4.2 — Signalé mais non corrigé (dette technique connue, décision explicite de ne pas y toucher dans le périmètre des passes précédentes)

- **`python_tool.py`** : le sandboxing par restriction de `__builtins__`
  n'empêche pas l'introspection d'objets Python (contournement classique du
  sandboxing par `exec()`) ; `python_globals` est un état partagé entre
  TOUS les utilisateurs du même process serveur (pas d'isolation par
  session — risque réel en déploiement multi-utilisateur ECS Fargate).
- **`sql_tool.py`** : la requête complète est exécutée telle quelle (pas de
  requête paramétrée) ; seul garde-fou = préfixe `SELECT`, pas de liste
  blanche de tables/colonnes.

### 4.3 — Déliverables de stage non produits (identifiés dès 2026-07-13, toujours absents à ce jour)

Vérifié directement sur le dépôt actuel :
- **`README.md`** : absent.
- **Schéma d'architecture** (Mermaid/draw.io ou autre) : aucun fichier
  trouvé.
- **Rapport de stage final** : non rédigé (ce document et
  `STATUS_REPORT.md` peuvent en constituer la base factuelle, mais aucune
  synthèse narrative de stage n'existe).

### 4.4 — Housekeeping dépôt (mineur, sans impact fonctionnel)

- Committer l'intégralité du travail listé en section 1.8 (recommandation
  prioritaire, voir justification).
- `origin/master` obsolète (22 commits de retard sur `origin/main`) — sans
  risque pour le déploiement (le pipeline surveille `main`), mais source de
  confusion potentielle pour quiconque clone le dépôt sans préciser de
  branche.
- Dossier `agents/` à la racine (scripts prototypes du tout premier commit) :
  non importés nulle part dans le code actuel, jamais supprimés.

---

## 5. Sources de ce document

- `git log` complet (25 commits, 2026-06-16 → 2026-07-25), avec et sans
  filtrage de `venv/`, avec `--stat`/`--shortstat` pour les statistiques.
- `git ls-tree` sur chaque commit pertinent pour trancher les questions de
  présence/absence de fichiers dans le temps (ex: `app/api.py`).
- `git status --porcelain -uall` pour l'état actuel non commité.
- Inspection directe du code actuel (`app/agent.py`, `.github/workflows/deploy.yml`,
  présence/absence de `README.md`, contenu de `docs/`).
- `STATUS_REPORT.md` (produit lors d'une passe de vérification antérieure
  de ce projet) pour le détail des bugs/fixs et du périmètre hors-scope.
- Aucune information de ce document ne provient d'une reconstruction de
  mémoire non vérifiée contre l'un de ces artefacts.
