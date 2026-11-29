# 🚑 Projet RO — Où placer les ambulances ? (Alger & Hong Kong)

Application web (Streamlit) de localisation optimale d'ambulances.

- **Modèle linéaire (MCLP)** : CPLEX, Branch & Bound, Glouton, EHO
- **Modèle non linéaire (file d'attente)** : énumération exhaustive, Glouton, EHO

## Prérequis

- Python 3.10 ou plus récent
- Connexion internet au premier lancement (téléchargement des données OpenStreetMap)

## Installation

```bash
git clone https://github.com/semohamed0808-creator/Projet-RO.git
cd Projet-RO

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

pip install streamlit folium numpy pandas scipy networkx matplotlib geopandas shapely osmnx requests
pip install docplex            # optionnel : solveur CPLEX
```

## Exécution

```bash
streamlit run app.py
```

L'application s'ouvre sur http://localhost:8501.

## Remarques

- Les fichiers `app.py`, `donnees.py` et `hk_ambulances.py` doivent rester dans le même dossier.
- Le **premier lancement est lent** : les données sont téléchargées puis mises en cache dans `cache/` et `hk_cache/` (dossiers non versionnés, recréés automatiquement).
- Si `docplex` n'est pas installé ou si la limite de la version gratuite de CPLEX est dépassée, utiliser Branch & Bound, Glouton ou EHO.

## Structure

| Fichier | Rôle |
|---|---|
| `app.py` | Interface Streamlit |
| `hk_ambulances.py` | Modèles et algorithmes (MCLP, file d'attente, EHO…) |
| `donnees.py` | Chargement des données d'Alger |
