# Agent IA SMARTOVATE

Agent IA autonome pour l'électronique, les télécoms et la CEM, construit
avec **LangGraph** et **AWS Bedrock**, exposé via une interface **Streamlit**.
Développé dans le cadre d'un stage 2ème année Électronique et Communication
(GEC) à ENET'Com, chez SMARTOVATE LTD.

**29 outils** enregistrés, couvrant filtrage numérique/analogique, compatibilité
électromagnétique (CEM), analyse de capteurs, électronique de puissance
(hacheurs, redresseurs, onduleurs, alimentations à découpage), recherche
documentaire (RAG) et utilitaires généraux. Voir [STATUS_REPORT.md](STATUS_REPORT.md)
pour le détail complet outil par outil, et [PROJECT_TIMELINE.md](PROJECT_TIMELINE.md)
pour l'historique du projet.

## Architecture

```mermaid
flowchart TB
    User["Utilisateur<br/>(navigateur)"]

    subgraph UI["Interface (app/streamlit_app.py)"]
        Chat["Chat + streaming"]
        Sidebar["Sidebar : outils,<br/>upload PDF/CSV, mémoire"]
    end

    subgraph Agent["Agent LangGraph (app/agent.py)"]
        Graph["create_react_agent"]
    end

    Bedrock["AWS Bedrock<br/>(Nova Lite)"]

    subgraph Tools["29 outils (app/tools/)"]
        Core["core/<br/>5 outils generaux"]
        CEM["electronics/cem/<br/>5 outils CEM"]
        Filter["electronics/filter/<br/>6 outils filtres"]
        Sensor["electronics/sensor/<br/>2 outils capteurs"]
        Power["electronics/power_converters/<br/>8 outils electronique de puissance"]
        RAG["rag/<br/>1 outil recherche documentaire"]
    end

    FAISS["Index FAISS<br/>+ Titan Embeddings"]
    DynamoDB["DynamoDB<br/>(memoire, comptes, historique)"]

    User --> Chat
    Chat --> Graph
    Sidebar --> Graph
    Graph <--> Bedrock
    Graph --> Core
    Graph --> CEM
    Graph --> Filter
    Graph --> Sensor
    Graph --> Power
    Graph --> RAG
    RAG <--> FAISS
    Graph <--> DynamoDB
    Sidebar -.->|upload PDF| FAISS
```

Vue simplifiée au niveau composants — le détail des sous-modules partagés
(`chopper_engine.py`, `smps_engine.py`, `_design_filter`, etc.) est documenté
dans [STATUS_REPORT.md](STATUS_REPORT.md).

## Installation

Prérequis : Python 3.11.

```bash
python -m venv venv
source venv/bin/activate        # ou venv\Scripts\activate sous Windows
pip install -r requirements.txt
```

### Variables d'environnement

Créer un fichier `.env` à la racine avec les variables suivantes (noms
uniquement — ne jamais committer les valeurs réelles, `.env` est dans
`.gitignore`) :

| Variable | Rôle |
|---|---|
| `AWS_PROFILE` | Profil AWS local utilisé pour les appels Bedrock/DynamoDB |
| `AWS_BEDROCK_REGION` | Région AWS pour Bedrock (LLM + embeddings) |
| `AWS_DYNAMODB_REGION` | Région AWS pour la table de mémoire/comptes utilisateurs |
| `AWS_CONVERSATIONS_REGION` | Région AWS pour la table d'historique des conversations |
| `BEDROCK_MODEL_ID` | ID du modèle Bedrock (ex: `amazon.nova-lite-v1:0`) |
| `TAVILY_API_KEY` | Clé API Tavily (fallback de `web_search` si DuckDuckGo échoue) |
| `DYNAMODB_TABLE` | Nom de la table DynamoDB `AgentUserMemory` (comptes + préférences) |
| `USER_ID` | Identifiant par défaut (fallback hors session authentifiée) |
| `APP_BASE_URL` | URL de base de l'application (liens partagés de conversation) |

## Lancer en local

```bash
streamlit run app/streamlit_app.py
```

L'index FAISS (`faiss_index/`) doit exister au préalable — le construire avec :

```bash
python app/index_docs.py
```

## Outils par catégorie

Voir [STATUS_REPORT.md](STATUS_REPORT.md) pour la description complète,
les bugs corrigés et le hors-scope détaillé de chaque outil. Résumé :

| Dossier | Outils | Exemples |
|---|---|---|
| `app/tools/core/` | 5 | `web_search`, `get_weather`, `python_executor`, `run_sql_query`, `get_user_info` |
| `app/tools/electronics/cem/` | 5 | `cem_checker`, `cem_sweep_checker`, `etude_compatibilite`, `scpi_sweep_request`, `cem_inductive_coupling` |
| `app/tools/electronics/filter/` | 6 | `filter_designer`, `filter_time_response`, `filter_auto_design`, `filter_compare`, `filter_component_values`, `filter_transfer_function_analysis` |
| `app/tools/electronics/sensor/` | 2 | `sensor_data_analyzer`, `live_sensor_reading` |
| `app/tools/electronics/power_converters/` | 8 | `chopper_designer`, `smps_isolated_designer`, `inverter_analyzer`, `rectifier_analyzer`, `reversible_chopper_analyzer`, `smps_bridge_designer`, `three_phase_inverter_analyzer`, `three_phase_rectifier_analyzer` |
| `app/tools/rag/` | 1 | `search_docs` (datasheets, normes CEM, télécoms IMT) |
| `app/tools/electronics/` (racine) | 2 | `modulation_simulator`, `rf_link_budget` |

**Total : 29 outils** (vérifié par comptage direct dans `app/agent.py`).

## Déploiement

Docker → Amazon ECR → Amazon ECS Fargate, via GitHub Actions
(`.github/workflows/deploy.yml`, déclenché sur push vers `main`).

**Point connu à corriger** (trouvé en préparant cette documentation, non
corrigé ici) : le `Dockerfile` lance encore `uvicorn app.api:app` en plus
de Streamlit, mais `app/api.py` a été supprimé du dépôt depuis le
2026-07-04 (voir [PROJECT_TIMELINE.md](PROJECT_TIMELINE.md) § 1.3) —
cette moitié de la commande de démarrage du conteneur échoue silencieusement
(processus backgrounded avec `&`), sans affecter l'interface Streamlit
elle-même.

## Hors scope

Chaque famille d'outils documente explicitement ses limites (P3/pont mixte
pour les redresseurs, MLI vectorielle pour les onduleurs, Elliptique
composants réels pour les filtres, etc.). Liste complète et consolidée
dans [STATUS_REPORT.md](STATUS_REPORT.md) § "Ce qui est explicitement hors
périmètre". Deux points de dette technique signalés mais non corrigés :
sandboxing de `python_executor` (contournable par introspection Python) et
paramétrage de requête dans `run_sql_query`.
