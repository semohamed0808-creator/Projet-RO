#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Où placer les ambulances ?  —  programme du benchmark (Alger / Hong Kong)
=========================================================================
Il suit l'exposé « Où placer les ambulances ? » (USTHB, Recherche opérationnelle).

  MODÈLE 1 · LINÉAIRE : le MCLP (diapo 6)
      max  sum_i d_i z_i      s.c.  z_i <= sum_{j in N_i} y_j ,  sum_j y_j <= p ,  y_j, z_i dans {0,1}
      d_i = population de la zone i, N_i = sites à <= R minutes de i, p = nombre de stations.
      Trois méthodes (diapos 12 à 21) :
        - CPLEX / Branch & Bound : méthode EXACTE (diapo 13)
        - Glouton                : heuristique, garantie >= 63 % de l'optimum (diapo 14)
        - EHO                    : métaheuristique, Elephant Herding Optimization (diapo 17)

  MODÈLE 2 · NON LINÉAIRE : la file d'attente (diapo 25)
      Coût(S) = sum_i d_i * t_(i,s(i))  +  sum_s L_s * tau * rho_s / (1 - rho_s)
        t_(i,s(i))  temps de trajet jusqu'à la station la plus proche s(i)
        L_s         population desservie par la station s
        tau         durée de service d'une ambulance (minutes)
        rho_s       taux d'occupation de la station s (file M/M/1) : rho_s = rho_moyen * p * L_s / population totale
      Un optimum linéaire (MCLP ou p-médian) n'est plus bon ici : on le montre (diapo 25).
      Méthodes : énumération exhaustive (exacte, si peu de combinaisons), glouton, EHO.

Données :  OpenStreetMap (osmnx) pour Alger et Hong Kong, ou CSV des communes d'Alger.
Temps de trajet : réseau routier réel OSM (--road, comme OSRM dans l'exposé) ou approximation rapide
(distance à vol d'oiseau x 1,35 à 40 km/h).

Installation :
    pip install numpy scipy matplotlib osmnx geopandas scikit-learn docplex cplex folium
Exemples :
    python hk_ambulances.py --offline                               # test sans internet (Hong Kong synthétique)
    python hk_ambulances.py --ville alger --p 5 --R 10 --road       # Alger, OSM, temps routiers
    python hk_ambulances.py --ville alger --modele file_attente     # cas non linéaire (diapo 25)
"""
import argparse
import hashlib
import heapq
import itertools
import json
import math
import os
import pickle
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, identity, vstack

# ----------------------------------------------------------------------------- constantes
HK_POP_2021 = 7_413_070          # recensement 2021 (Hong Kong)
ALGER_POP_2008 = 2_988_144       # RGPH 2008 (ONS), total de la wilaya (diapo 7)
HK_BOUNDS = [[22.15, 113.83], [22.57, 114.45]]
HK_CENTER = [22.35, 114.15]
ALGER_BOUNDS = [[36.50, 2.65], [36.92, 3.55]]
ALGER_CENTER = [36.74, 3.05]
DETOUR = 1.35                    # distance route ~ 1,35 x vol d'oiseau
SPEED_APPROX = 40.0              # km/h, UNIQUEMENT pour l'approximation rapide des temps de trajet
T_MAX = 60.0                     # minutes : plafond des temps de trajet (zone non atteignable)
RHO_MAX = 0.99                   # occupation plafonnée : une station "saturée" coûte très cher (diapo 25)

REGIONS = {
    "Hong Kong": dict(place="Hong Kong", epsg=32650, pop=HK_POP_2021, bounds=HK_BOUNDS, center=HK_CENTER,
                      tag="hk", prefix="", min_area=0.02),
    "Alger": dict(place="Alger, Algérie", epsg=32631, pop=ALGER_POP_2008, bounds=ALGER_BOUNDS,
                  center=ALGER_CENTER, tag="alger", prefix="alger_", min_area=0.02),
}
METHODES_MCLP = ["CPLEX", "Branch & Bound", "Glouton", "EHO"]
METHODES_FILE = ["Énumération exhaustive", "Glouton", "EHO"]


# ============================================================================= 1. DONNÉES
@dataclass
class Instance:
    sites: np.ndarray                 # (m,2) lat, lon des sites candidats
    site_names: list
    demand: np.ndarray                # (n,2) lat, lon des zones de demande
    w: np.ndarray                     # (n,)  population d_i de chaque zone
    A: np.ndarray                     # (n,m) bool : zone i couverte par le site j  (t_ij <= R)
    source: str = ""
    meta: dict = field(default_factory=dict)
    T: np.ndarray = None              # (n,m) temps de trajet en minutes (None après prétraitement)

    @property
    def n(self): return self.A.shape[0]
    @property
    def m(self): return self.A.shape[1]


def make_instance(sites, names, demand, w, T, R, source, meta):
    meta = dict(meta); meta["R"] = R
    return Instance(sites, names, demand, w, T <= R, source, meta, T)


def with_R(inst, R):
    """Même données, autre seuil R : on recalcule seulement la matrice de couverture."""
    meta = dict(inst.meta); meta["R"] = R
    return Instance(inst.sites, inst.site_names, inst.demand, inst.w, inst.T <= R, inst.source, meta, inst.T)


def haversine_km(a, b):
    """Distances (km) entre deux listes de points (lat, lon) -> matrice (len(a), len(b))."""
    la1, lo1 = np.radians(a[:, 0])[:, None], np.radians(a[:, 1])[:, None]
    la2, lo2 = np.radians(b[:, 0])[None, :], np.radians(b[:, 1])[None, :]
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def time_matrix_approx(demand, sites):
    """Approximation rapide : distance à vol d'oiseau x détour / vitesse (minutes)."""
    return np.minimum(haversine_km(demand, sites) * DETOUR / SPEED_APPROX * 60.0, T_MAX)


def rayon_km(R, speed_kmh=SPEED_APPROX, detour=DETOUR):
    """Rayon (km) indicatif équivalent à R minutes : sert à dessiner les cercles de couverture."""
    return R / 60.0 * speed_kmh / detour


def presolve(inst):
    """Prétraitement (comme le 'presolve' de CPLEX), sans changer l'optimum du MCLP :
       retire les zones qu'aucun site ne couvre, fusionne les zones de même voisinage, retire les sites inutiles."""
    A, w = inst.A, inst.w
    keep = A.any(axis=1)
    A, w, dem = A[keep], w[keep], inst.demand[keep]
    groups = {}
    for i in range(A.shape[0]):
        groups.setdefault(A[i].tobytes(), []).append(i)
    idx = [g[0] for g in groups.values()]
    A2 = A[idx]
    w2 = np.array([w[g].sum() for g in groups.values()])
    d2 = np.array([np.average(dem[g], axis=0, weights=w[g]) for g in groups.values()])
    cols = A2.any(axis=0)
    out = Instance(inst.sites[cols], [n for n, c in zip(inst.site_names, cols) if c],
                   d2, w2, A2[:, cols], inst.source, dict(inst.meta))
    out.meta["presolve"] = f"{inst.n}x{inst.m} -> {out.n}x{out.m}"
    out.meta["pop_totale"] = float(inst.meta.get("pop_totale", inst.w.sum()))   # % rapportés à TOUTE la population
    out.meta["cols"] = np.flatnonzero(cols)                                      # numéros d'origine des sites gardés
    return out


def synthetic_hk(R=10.0, n_cells=420, n_sites=110, seed=7):
    """Jeu de TEST (hors ligne) ressemblant à Hong Kong : pôles denses connus, aucune donnée réelle."""
    rng = np.random.default_rng(seed)
    poles = [  # nom, lat, lon, écart-type (km), poids relatif
        ("Central / Wan Chai", 22.28, 114.17, 2.5, 1.2), ("Mong Kok / Yau Ma Tei", 22.32, 114.17, 2.2, 2.0),
        ("Kwun Tong", 22.33, 114.21, 2.0, 1.8), ("Sha Tin", 22.38, 114.19, 2.5, 1.5),
        ("Tsuen Wan / Kwai Chung", 22.37, 114.12, 2.0, 1.0), ("Tuen Mun", 22.39, 114.00, 2.5, 0.9),
        ("Tai Po", 22.45, 114.17, 2.0, 0.8), ("Tung Chung", 22.30, 113.95, 2.0, 0.3),
        ("Yuen Long / Fanling", 22.50, 114.13, 3.0, 0.5),
    ]
    pw = np.array([p[4] for p in poles]); pw /= pw.sum()
    k = rng.choice(len(poles), n_cells, p=pw)
    sd = np.array([poles[i][3] for i in k])
    lat = np.array([poles[i][1] for i in k]) + rng.normal(0, 1, n_cells) * sd / 111
    lon = np.array([poles[i][2] for i in k]) + rng.normal(0, 1, n_cells) * sd / 103
    demand = np.c_[lat, lon]
    w = rng.lognormal(0, 0.8, n_cells); w *= HK_POP_2021 / w.sum()
    j = rng.choice(n_cells, n_sites, replace=False)
    sites = demand[j] + rng.normal(0, 0.003, (n_sites, 2))
    names = [f"Site de test · {poles[k[jj]][0]} ({q+1})" for q, jj in enumerate(j)]
    T = time_matrix_approx(demand, sites)
    return make_instance(sites, names, demand, w, T, R, "synthétique (test hors ligne)",
                         dict(ville="Hong Kong", bounds=HK_BOUNDS, center=HK_CENTER, temps="approximation (vol d'oiseau × 1,35 à 40 km/h)"))


def get_boundary(ox, reg):
    """Contour OSM de la ville ; repli sur le cadre rectangulaire si Nominatim ne renvoie pas un vrai polygone."""
    from shapely.geometry import box
    try:
        g = ox.geocode_to_gdf(reg["place"]).geometry.iloc[0]
        if g.geom_type in ("Polygon", "MultiPolygon") and g.area > reg["min_area"]:
            return g
        print("  [OSM] contour introuvable ou trop petit : utilisation du cadre rectangulaire.")
    except Exception as e:
        print(f"  [OSM] contour impossible à géocoder ({e.__class__.__name__}) : cadre rectangulaire.")
    (la0, lo0), (la1, lo1) = reg["bounds"]
    return box(lo0, la0, lo1, la1)


def fetch_features(ox, tags, label, cache, reg=None, tiles=3, retries=3):
    """Télécharge des objets OSM par TUILES (3x3) avec relances, puis met en cache.
       Évite la requête géante 'tout Hong Kong' qui fait expirer le serveur Overpass."""
    import time as _t
    import pandas as pd
    from shapely.geometry import box
    from shapely.ops import unary_union
    reg = reg or REGIONS["Hong Kong"]
    path = os.path.join(cache, f"osm_{reg['prefix']}{label}.pkl")
    if os.path.exists(path):
        print(f"  [OSM] {label} : lu depuis le cache ({path})")
        return pickle.load(open(path, "rb"))
    boundary = get_boundary(ox, reg)
    x0, y0, x1, y1 = boundary.bounds
    xs, ys = np.linspace(x0, x1, tiles + 1), np.linspace(y0, y1, tiles + 1)
    parts, k, total = [], 0, tiles * tiles
    for a in range(tiles):
        for b in range(tiles):
            k += 1
            poly = boundary.intersection(box(xs[a], ys[b], xs[a + 1], ys[b + 1]))
            poly = unary_union([g for g in getattr(poly, "geoms", [poly])
                                if g.geom_type in ("Polygon", "MultiPolygon")])
            if poly.is_empty:
                continue
            for attempt in range(retries):
                try:
                    gdf = ox.features_from_polygon(poly, tags)
                    parts.append(gdf)
                    print(f"  [OSM] {label} : tuile {k}/{total} ok ({len(gdf)} objets)", flush=True)
                    break
                except Exception as e:
                    if e.__class__.__name__ == "InsufficientResponseError":
                        print(f"  [OSM] {label} : tuile {k}/{total} vide", flush=True)
                        break
                    wait = 10 * (attempt + 1)
                    print(f"  [OSM] {label} : tuile {k}/{total} échec ({e.__class__.__name__}), "
                          f"nouvel essai dans {wait}s ({attempt+1}/{retries})", flush=True)
                    _t.sleep(wait)
            else:
                raise SystemExit("Le serveur Overpass ne répond pas. Réessaie plus tard, ou utilise "
                                 "--overpass https://overpass.kumi.systems/api  (ou --offline).")
    if not parts:
        raise SystemExit(f"Aucune donnée OSM pour '{label}'.")
    gdf = pd.concat(parts)
    gdf = gdf[~gdf.index.duplicated()]
    gdf = gdf[[c for c in ("geometry", "name", "name:en", "amenity", "emergency") if c in gdf.columns]]
    pickle.dump(gdf, open(path, "wb"))
    return gdf


def nom_site(row, i):
    """Nom lisible d'un site OSM : type + nom (anglais de préférence)."""
    am = row.get("amenity")
    kind = "Hôpital" if am == "hospital" else "Caserne" if am == "fire_station" else "Station d'ambulance"
    for k in ("name:en", "name"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return f"{kind} · {v.strip()}"
    return f"{kind} · sans nom (OSM {i+1})"


def load_osm(R=10.0, cell_km=1.5, road=False, cache="hk_cache", overpass=None, region="Hong Kong"):
    """Charge une ville depuis OpenStreetMap (osmnx) et construit l'instance.
       Demande : zones résidentielles (surface ~ population, mise à l'échelle sur le recensement).
       Sites   : casernes de pompiers, hôpitaux, stations d'ambulance."""
    import osmnx as ox
    import geopandas as gpd
    import pandas as pd
    reg = REGIONS[region]
    os.makedirs(cache, exist_ok=True)
    ox.settings.use_cache = True
    ox.settings.requests_timeout = 300
    if overpass:
        ox.settings.overpass_url = overpass

    print("  [OSM] zones résidentielles ...")
    res = fetch_features(ox, {"landuse": "residential"}, "residentiel", cache, reg)
    res = res[res.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].to_crs(reg["epsg"])
    cen = res.geometry.centroid
    df = pd.DataFrame({"x": cen.x.values, "y": cen.y.values, "a": res.area.values})
    cs = cell_km * 1000
    df["gx"], df["gy"] = (df.x // cs).astype(int), (df.y // cs).astype(int)
    df["ax"], df["ay"] = df.a * df.x, df.a * df.y
    g = df.groupby(["gx", "gy"]).agg(a=("a", "sum"), ax=("ax", "sum"), ay=("ay", "sum")).reset_index()
    pts = gpd.GeoSeries(gpd.points_from_xy(g.ax / g.a, g.ay / g.a), crs=reg["epsg"]).to_crs(4326)
    demand = np.c_[pts.y.values, pts.x.values]
    w = g.a.values / g.a.sum() * reg["pop"]

    print("  [OSM] casernes / hôpitaux / stations d'ambulance ...")
    tags = {"amenity": ["fire_station", "hospital"], "emergency": "ambulance_station"}
    f = fetch_features(ox, tags, "sites_v2", cache, reg).to_crs(reg["epsg"])
    c = f.geometry.centroid
    f = f.assign(x=c.x.values, y=c.y.values)
    f["key"] = list(zip((f.x // 200).astype(int), (f.y // 200).astype(int)))   # dédoublonnage à 200 m
    f = f.drop_duplicates("key")
    sp = gpd.GeoSeries(gpd.points_from_xy(f.x, f.y), crs=reg["epsg"]).to_crs(4326)
    sites = np.c_[sp.y.values, sp.x.values]
    names = [nom_site(r, i) for i, (_, r) in enumerate(f.iterrows())]
    if len(sites) < 20:   # OSM peu fourni : on ajoute les zones les plus peuplées comme sites candidats
        top = np.argsort(w)[::-1][:30]
        n_osm = len(sites)
        sites = np.vstack([sites, demand[top]])
        names += [f"Zone dense {k+1}" for k in range(len(top))]
        print(f"  [OSM] seulement {n_osm} sites OSM : {len(top)} zones denses ajoutées comme candidats.")

    T = time_matrix_road(demand, sites, cache, reg) if road else time_matrix_approx(demand, sites)
    return make_instance(sites, names, demand, w, T, R, "OpenStreetMap" + (" + routes" if road else ""),
                         dict(ville=region, bounds=reg["bounds"], center=reg["center"],
                              temps="réseau routier réel (OSM)" if road else "approximation (vol d'oiseau × 1,35 à 40 km/h)"))


def load_alger(csv_path, R=10.0, road=False, cache="hk_cache"):
    """Alger version benchmark (diapo 7) : une zone par commune (population du recensement, CSV),
       sites candidats = centres des communes.  CSV : colonnes nom ; population ; lat ; lon."""
    import pandas as pd
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}. Crée-le avec :  python extraire_communes.py t.py")
    df = pd.read_csv(csv_path, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]
    for c in ("nom", "population"):
        if c not in df.columns:
            raise ValueError(f"Colonne '{c}' manquante dans {csv_path} (colonnes lues : {list(df.columns)}).")
    df["nom"] = df["nom"].astype(str).str.strip()
    df["population"] = pd.to_numeric(df["population"].astype(str).str.replace(r"\D", "", regex=True), errors="coerce")
    df = df.dropna(subset=["population"]).drop_duplicates("nom").reset_index(drop=True)
    for c in ("lat", "lon"):
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ".", regex=False), errors="coerce") \
            if c in df.columns else np.nan
    manque = df[df.lat.isna() | df.lon.isna()].index
    if len(manque):
        import json as _json
        import osmnx as ox
        os.makedirs(cache, exist_ok=True)
        gp = os.path.join(cache, "alger_geocode.json")
        mem = _json.load(open(gp, encoding="utf-8")) if os.path.exists(gp) else {}
        for i in manque:
            nom = df.at[i, "nom"]
            if nom not in mem:
                print(f"  [OSM] géocodage de {nom} ...", flush=True)
                try:
                    mem[nom] = list(ox.geocode(f"{nom}, Alger, Algérie"))
                except Exception:
                    mem[nom] = None
                time.sleep(1.1)                                      # politesse envers Nominatim
                _json.dump(mem, open(gp, "w", encoding="utf-8"), ensure_ascii=False)
            if mem[nom]:
                df.at[i, "lat"], df.at[i, "lon"] = mem[nom]
        df = df.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    pts = np.c_[df.lat.values, df.lon.values]
    reg = REGIONS["Alger"]
    T = time_matrix_road(pts, pts, cache, reg) if road else time_matrix_approx(pts, pts)
    return make_instance(pts.copy(), df.nom.tolist(), pts, df.population.values.astype(float), T, R,
                         "Alger : communes (recensement)" + (" + routes" if road else ""),
                         dict(ville="Alger", bounds=ALGER_BOUNDS, center=ALGER_CENTER,
                              temps="réseau routier réel (OSM)" if road else "approximation (vol d'oiseau × 1,35 à 40 km/h)"))


def _road_graph(ox, cache, reg):
    path = os.path.join(cache, f"{reg['tag']}_drive.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    print(f"  [OSM] réseau routier ({reg['place']}) (peut prendre quelques minutes) ...", flush=True)
    G = ox.graph_from_polygon(get_boundary(ox, reg), network_type="drive")
    rt = getattr(ox, "routing", ox)
    G = rt.add_edge_speeds(G)
    G = rt.add_edge_travel_times(G)
    pickle.dump(G, open(path, "wb"))
    return G


def time_matrix_road(demand, sites, cache, reg):
    """Temps de trajet (minutes) sur le VRAI réseau routier OSM : un Dijkstra par site (comme OSRM dans l'exposé)."""
    import osmnx as ox
    import networkx as nx
    key = hashlib.md5(np.round(np.r_[demand.ravel(), sites.ravel()], 5).tobytes()).hexdigest()[:10]
    path = os.path.join(cache, f"T_{reg['tag']}_{key}.npy")
    if os.path.exists(path):
        print(f"  [OSM] temps de trajet lus depuis le cache ({path})")
        return np.load(path)
    G = _road_graph(ox, cache, reg)
    nd = ox.distance.nearest_nodes(G, X=demand[:, 1], Y=demand[:, 0])
    ns = ox.distance.nearest_nodes(G, X=sites[:, 1], Y=sites[:, 0])
    pos = {}
    for i, v in enumerate(nd):
        pos.setdefault(v, []).append(i)
    T = np.full((len(demand), len(sites)), T_MAX)
    for j, s in enumerate(ns):
        reach = nx.single_source_dijkstra_path_length(G, s, cutoff=T_MAX * 60, weight="travel_time")
        for v, idxs in pos.items():
            t = reach.get(v)
            if t is not None:
                T[idxs, j] = min(T_MAX, t / 60.0)
        if (j + 1) % 10 == 0 or j + 1 == len(ns):
            print(f"  [OSM] temps de trajet : site {j+1}/{len(ns)}", flush=True)
    np.save(path, T)
    return T


# ============================================================================= 2. MODÈLE LINÉAIRE (MCLP)
def f_cov(inst, S):
    """f(S) = population couverte par l'ensemble de stations S."""
    return float(inst.w[inst.A[:, list(S)].any(axis=1)].sum())


def greedy(inst, p):
    """À chaque étape : ouvrir le site qui couvre le plus de NOUVEAUX habitants."""
    t0 = time.time()
    Af = inst.A.astype(float)
    cov = np.zeros(inst.n, bool)
    S = []
    for _ in range(p):
        gain = (inst.w * ~cov) @ Af
        gain[S] = -1
        j = int(np.argmax(gain))
        S.append(j); cov |= inst.A[:, j]
    return dict(S=sorted(S), f=f_cov(inst, S), time=time.time() - t0)


def branch_and_bound(inst, p, time_limit=60.0):
    """Branch & Bound 'maison' : relaxation linéaire à chaque nœud (borne haute),
       branchement sur la variable y_j la plus fractionnaire, parcours 'meilleure borne d'abord'.
       Un nœud est élagué si sa borne <= meilleure solution entière connue."""
    t0 = time.time()
    n, m = inst.A.shape
    # variables : [y (m) | z (n)]  ;  minimiser -w.z
    c = np.r_[np.zeros(m), -inst.w]
    top = hstack([csr_matrix(-inst.A.astype(float)), identity(n, format="csr")])      # z_i - sum y_j <= 0
    row = csr_matrix(np.r_[np.ones(m), np.zeros(n)][None, :])                         # sum y_j <= p
    from scipy.sparse import vstack
    A_ub = vstack([top, row]).tocsr()
    b_ub = np.r_[np.zeros(n), p]

    def lp(lb, ub):
        bounds = list(zip(np.r_[lb, np.zeros(n)], np.r_[ub, np.ones(n)]))
        r = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        return (None, None) if r.status != 0 else (-r.fun, r.x[:m])

    g = greedy(inst, p)                                    # solution initiale (borne basse)
    best, bestS = g["f"], g["S"]
    heap, cnt, nodes = [], 0, 0
    heapq.heappush(heap, (-inst.w.sum(), cnt, np.zeros(m), np.ones(m)))
    global_ub = inst.w.sum()
    status = "optimal"
    while heap:
        if time.time() - t0 > time_limit:
            status = "limite de temps"; break
        negub, _, lb, ub = heapq.heappop(heap)
        global_ub = -negub
        if -negub <= best + 1e-9:
            heap.clear(); global_ub = best; break          # tout le reste est élagué
        val, y = lp(lb, ub); nodes += 1
        if val is None or val <= best + 1e-9:
            continue                                       # infaisable ou élagué par la borne
        # heuristique d'arrondi : les p plus grands y
        S = np.argsort(y)[::-1][:p].tolist()
        fv = f_cov(inst, S)
        if fv > best + 1e-9:
            best, bestS = fv, sorted(S)
        frac = np.abs(y - np.round(y))
        if frac.max() < 1e-6:                              # solution entière
            S = np.flatnonzero(y > 0.5).tolist()
            fv = f_cov(inst, S)
            if fv > best + 1e-9:
                best, bestS = fv, sorted(S)
            continue
        j = int(np.argmax(np.minimum(y, 1 - y)))           # variable la plus fractionnaire
        for val_j in (1.0, 0.0):                           # on explore d'abord y_j = 1
            lb2, ub2 = lb.copy(), ub.copy()
            lb2[j] = ub2[j] = val_j
            cnt += 1
            heapq.heappush(heap, (-val, cnt, lb2, ub2))
    if heap:
        global_ub = max(global_ub, -heap[0][0])
    elif status == "optimal":
        global_ub = best                                   # arbre entièrement exploré/élagué : optimum prouvé
    return dict(S=bestS, f=best, time=time.time() - t0, nodes=nodes,
                gap=max(0.0, (global_ub - best) / best), status=status)


def solve_cplex(inst, p, time_limit=60.0):
    """CPLEX via docplex (Branch & Cut : presolve + plans coupants + heuristiques)."""
    try:
        from docplex.mp.model import Model
    except ImportError:
        return dict(error="docplex/cplex non installé  ->  pip install docplex cplex")
    t0 = time.time()
    try:
        mdl = Model("MCLP")
        mdl.context.cplex_parameters.timelimit = time_limit
        y = mdl.binary_var_list(inst.m, name="y")
        z = mdl.continuous_var_list(inst.n, lb=0, ub=1, name="z")   # z peut rester continu : y binaire => z entier
        for i in range(inst.n):
            mdl.add_constraint(z[i] <= mdl.sum(y[j] for j in np.flatnonzero(inst.A[i])))
        mdl.add_constraint(mdl.sum(y) <= p)
        mdl.maximize(mdl.sum(float(inst.w[i]) * z[i] for i in range(inst.n)))
        sol = mdl.solve(log_output=False)
        if sol is None:
            return dict(error="CPLEX n'a pas trouvé de solution")
        S = [j for j in range(inst.m) if y[j].solution_value > 0.5]
        return dict(S=sorted(S), f=f_cov(inst, S), time=time.time() - t0,
                    gap=mdl.solve_details.mip_relative_gap, status=str(mdl.solve_details.status))
    except Exception as e:                                     # ex. limite de l'édition Community
        return dict(error=f"CPLEX : {str(e).splitlines()[0][:160]}")


# ============================================================================= 3. EHO (diapo 17)
def eho(inst, p, rng, fit=None, n_clans=10, clan_size=8, iters=100, alpha=0.6, beta=0.8):
    """Elephant Herding Optimization, codage 'ensemble de p sites' (diapo 17 : 10 clans x 8 = 80 éléphants,
       100 itérations, alpha = 0,6, beta = 0,8, environ 8 080 évaluations).
       - la matriarche est le meilleur éléphant du clan
       - un éléphant 'se rapproche' de la matriarche : il reprend ~ alpha*r*p de ses sites
       - la matriarche est tirée vers le centre du clan (sites les plus fréquents), part beta
       - le pire éléphant du clan est remplacé par une solution aléatoire (diversité)
       fit(S) = valeur À MAXIMISER (par défaut : population couverte du MCLP)."""
    t0 = time.time()
    m = inst.m
    fit = fit or (lambda x: f_cov(inst, x))
    rand_sol = lambda: rng.choice(m, p, replace=False).tolist()
    clans = [[rand_sol() for _ in range(clan_size)] for _ in range(n_clans)]
    evals = 0
    gbest, gS = -np.inf, None
    hist = []
    for _ in range(iters):
        for c in range(n_clans):
            cl = clans[c]
            fits = [fit(x) for x in cl]; evals += len(cl)
            order = np.argsort(fits)[::-1]
            mat_i, worst_i = int(order[0]), int(order[-1])
            matri = cl[mat_i]
            freq = np.zeros(m)
            for x in cl:
                freq[x] += 1
            freq += rng.random(m) * 1e-3                       # départage les égalités
            center = np.argsort(freq)[::-1][:p].tolist()
            for e, x in enumerate(cl):
                if e == mat_i:                                 # matriarche -> centre du clan (si pas pire)
                    k = int(round(beta * p))
                    new = center[:k] + [s for s in x if s not in center[:k]][:p - k]
                    new = list(dict.fromkeys(new))
                    while len(new) < p:
                        s = int(rng.integers(m))
                        if s not in new: new.append(s)
                    evals += 1
                    if fit(new) >= fits[mat_i]:
                        cl[e] = new
                elif e == worst_i:                             # le pire est remplacé par une solution aléatoire
                    cl[e] = rand_sol()
                else:                                          # se rapproche de la matriarche
                    k = int(round(alpha * rng.random() * p))
                    take = [s for s in matri if s not in x]
                    rng.shuffle(take)
                    take = take[:k]
                    out = [s for s in x if s not in matri]
                    rng.shuffle(out)
                    new = x.copy()
                    for s_in, s_out in zip(take, out):
                        new[new.index(s_out)] = s_in
                    cl[e] = new
        for cl in clans:                                       # meilleur éléphant du troupeau
            for x in cl:
                v = fit(x); evals += 1
                if v > gbest:
                    gbest, gS = v, sorted(x)
        hist.append(gbest)
    return dict(S=gS, f=gbest, time=time.time() - t0, evals=evals, hist=hist)


# ============================================================================= 4. MODÈLE NON LINÉAIRE : FILE D'ATTENTE (diapo 25)
def cost_queue(inst, S, rho_bar, tau, p_ref=None):
    """Coût(S) / population totale  (minutes par habitant) = trajet moyen + attente moyenne.
         Coût(S) = sum_i d_i t_(i,s(i))  +  sum_s L_s * tau * rho_s / (1 - rho_s)
       rho_s = rho_bar * p * L_s / D : occupation de la station s (rho_bar = occupation moyenne si charge équilibrée)."""
    S = list(S)
    p = p_ref or len(S)
    sub = inst.T[:, S]
    a = sub.argmin(axis=1)                                   # station la plus proche de chaque zone
    t = sub[np.arange(inst.n), a]
    L = np.bincount(a, weights=inst.w, minlength=len(S))     # population desservie par chaque station
    D = float(inst.w.sum())
    rho = np.minimum(rho_bar * p * L / D, RHO_MAX)
    attente = tau * rho / (1.0 - rho)                        # attente moyenne d'un appel (M/M/1)
    trajet_tot, att_tot = float(inst.w @ t), float((L * attente).sum())
    return dict(cout=(trajet_tot + att_tot) / D, trajet=trajet_tot / D, attente=att_tot / D,
                L=L, rho=rho, wait=attente, affect=a)


def greedy_cost(inst, p, rho_bar, tau):
    """Glouton pour le coût : à chaque étape, on ouvre le site qui donne le coût le plus bas."""
    t0 = time.time()
    S = []
    for _ in range(p):
        best, bj = np.inf, None
        for j in range(inst.m):
            if j in S:
                continue
            c = cost_queue(inst, S + [j], rho_bar, tau, p_ref=p)["cout"]
            if c < best:
                best, bj = c, j
        S.append(bj)
    return dict(S=sorted(S), time=time.time() - t0)


def enumerate_exact(inst, p, rho_bar, tau, time_limit=120.0, max_combos=8_000_000):
    """Optimum EXACT par énumération de toutes les combinaisons (diapo 25 : 4 187 106 combinaisons pour C(57,5)).
       Retourne aussi l'optimum du p-médian (coût de trajet seul), évalué ensuite avec le coût complet."""
    total = math.comb(inst.m, p)
    if total > max_combos:
        return dict(error=f"{total:,} combinaisons : trop pour l'énumération (limite {max_combos:,}). "
                          "Utilise le glouton ou l'EHO.".replace(",", " "))
    t0 = time.time()
    n, D = inst.n, float(inst.w.sum())
    chunk = max(500, int(4e6 // (n * p)))
    best_q, best_p = (np.inf, None), (np.inf, None)
    it = itertools.combinations(range(inst.m), p)
    done, status = 0, "optimal"
    while True:
        block = list(itertools.islice(it, chunk))
        if not block:
            break
        C = np.array(block, dtype=np.int32)                           # (b, p)
        sub = inst.T[:, C]                                            # (n, b, p)
        a = sub.argmin(axis=2)
        t = np.take_along_axis(sub, a[:, :, None], axis=2)[:, :, 0]   # (n, b)
        trajet = inst.w @ t
        att = np.zeros(len(C))
        for k in range(p):
            L = ((a == k) * inst.w[:, None]).sum(axis=0)
            rho = np.minimum(rho_bar * p * L / D, RHO_MAX)
            att += L * tau * rho / (1.0 - rho)
        cq, ct = (trajet + att) / D, trajet / D
        i = int(cq.argmin())
        if cq[i] < best_q[0]:
            best_q = (float(cq[i]), C[i].tolist())
        i = int(ct.argmin())
        if ct[i] < best_p[0]:
            best_p = (float(ct[i]), C[i].tolist())
        done += len(C)
        if time.time() - t0 > time_limit:
            status = "limite de temps"
            break
    return dict(S=sorted(best_q[1]), S_pmed=sorted(best_p[1]), combos=done, total=total,
                status=status, time=time.time() - t0)


def _pack_queue(inst, S, rho_bar, tau, t0, **extra):
    c = cost_queue(inst, S, rho_bar, tau)
    return dict(S=sorted(int(s) for s in S), f=c["cout"], trajet=c["trajet"], attente=c["attente"],
                time=time.time() - t0, **extra)


# ============================================================================= 5. ORCHESTRATION (utilisée par la ligne de commande ET l'interface)
def run_mclp(inst, p, runs=30, seed=0, tl=60.0, methods=METHODES_MCLP, progress=None):
    """Modèle linéaire : compare les méthodes choisies sur la même instance (instance prétraitée)."""
    res = {}
    for k, mth in enumerate(methods):
        if progress: progress(k / len(methods), mth)
        if mth == "CPLEX":
            res[mth] = solve_cplex(inst, p, tl)
        elif mth == "Branch & Bound":
            res[mth] = branch_and_bound(inst, p, tl)
        elif mth == "Glouton":
            res[mth] = greedy(inst, p)
        elif mth == "EHO":
            ehos = [eho(inst, p, np.random.default_rng(seed + r)) for r in range(runs)]
            best = dict(max(ehos, key=lambda e: e["f"]))
            fs = np.array([e["f"] for e in ehos])
            best.update(moyenne=float(fs.mean()), ecart_type=float(fs.std()), runs=runs)
            res[mth] = best
            res["_eho_all"] = ehos
    if progress: progress(1.0, "Terminé")
    return res


def run_queue(inst, p, rho_bar, tau, runs=30, seed=0, tl=60.0, methods=METHODES_FILE, lineaire=True, progress=None):
    """Modèle non linéaire (file d'attente) : inst = instance COMPLÈTE (avec la matrice des temps T).
       Retourne, pour chaque méthode, le coût moyen par habitant (minutes) : trajet + attente."""
    res, enum = {}, None
    steps = len(methods) + (1 if lineaire else 0)
    for k, mth in enumerate(methods):
        if progress: progress(k / steps, mth)
        t0 = time.time()
        if mth == "Énumération exhaustive":
            enum = enumerate_exact(inst, p, rho_bar, tau, tl)
            res[mth] = enum if "error" in enum else _pack_queue(
                inst, enum["S"], rho_bar, tau, t0, combos=enum["combos"], status=enum["status"])
            if "error" not in enum:
                res[mth]["time"] = enum["time"]
        elif mth == "Glouton":
            g = greedy_cost(inst, p, rho_bar, tau)
            res[mth] = _pack_queue(inst, g["S"], rho_bar, tau, t0)
        elif mth == "EHO":
            fit = lambda S: -cost_queue(inst, S, rho_bar, tau, p_ref=p)["cout"]
            ehos = [eho(inst, p, np.random.default_rng(seed + r), fit=fit) for r in range(runs)]
            for e in ehos:                                       # fit = -coût : on repasse en coût (minutes)
                e["f"] = -e["f"]; e["hist"] = [-h for h in e["hist"]]
            best = dict(min(ehos, key=lambda e: e["f"]))
            fs = np.array([e["f"] for e in ehos])
            best.update(moyenne=float(fs.mean()), ecart_type=float(fs.std()), runs=runs)
            res[mth] = _pack_queue(inst, best["S"], rho_bar, tau, t0, moyenne=best["moyenne"],
                                   ecart_type=best["ecart_type"], runs=runs)
            res[mth]["time"] = best["time"]
            res["_eho_all"] = ehos
    if lineaire:                                                 # les optimums LINÉAIRES, jugés avec le coût complet
        if progress: progress(len(methods) / steps, "Optimums linéaires")
        t0 = time.time()
        pre = presolve(inst)
        bb = branch_and_bound(pre, p, tl)
        S_mclp = [int(pre.meta["cols"][j]) for j in bb["S"]]
        res["Optimum du MCLP (jugé avec le coût complet)"] = _pack_queue(inst, S_mclp, rho_bar, tau, t0)
        if enum is not None and "S_pmed" in enum:
            res["Optimum du p-médian (jugé avec le coût complet)"] = _pack_queue(
                inst, enum["S_pmed"], rho_bar, tau, t0)
    if progress: progress(1.0, "Terminé")
    return res


# ============================================================================= 6. AFFICHAGE (tableaux, cartes)
def report(inst, res, p, R):
    total = inst.meta.get("pop_totale", inst.w.sum())
    ref = max((r["f"] for k, r in res.items() if not k.startswith("_") and "f" in r), default=0.0) or 1.0
    print("\n" + "=" * 90)
    print(f" MCLP {inst.meta.get('ville', '')} | source : {inst.source} | p = {p} stations | R = {R} min")
    print(f" Instance : {inst.meta.get('presolve', '')}   population totale : {total/1e6:.2f} M "
          f"(dont {inst.w.sum()/total*100:.1f} % couvrable à R)")
    print("=" * 90)
    print(f" {'Méthode':<20}{'Pop. couverte':>14}{'% pop.':>9}{'Écart opt.':>12}{'Temps':>10}   Remarques")
    print("-" * 90)
    for k, r in res.items():
        if k.startswith("_"):
            continue
        if "error" in r:
            print(f" {k:<20}{'—':>14}{'':>9}{'':>12}{'':>10}   {r['error']}")
            continue
        extra = ""
        if "nodes" in r: extra = f"{r['nodes']} nœuds, écart prouvé {r['gap']*100:.2f} % ({r['status']})"
        elif "gap" in r: extra = f"écart MIP {r['gap']*100:.3f} %"
        elif k == "EHO": extra = f"moyenne {r['moyenne']/total*100:.2f} % ± {r['ecart_type']/total*100:.2f} % sur {r['runs']} exéc."
        print(f" {k:<20}{r['f']/1e6:>12.3f} M{r['f']/total*100:>8.2f}%{(ref-r['f'])/ref*100:>11.2f}%"
              f"{r['time']:>9.2f}s   {extra}")
    print("=" * 90)


def report_queue(inst, res, p, rho_bar, tau):
    ok = {k: r for k, r in res.items() if not k.startswith("_") and "f" in r}
    ref = min((r["f"] for k, r in ok.items() if not k.startswith("Optimum du")), default=1.0)
    print("\n" + "=" * 96)
    print(f" FILE D'ATTENTE {inst.meta.get('ville', '')} | p = {p} | occupation moyenne = {rho_bar} | tau = {tau} min | "
          f"{inst.n} zones x {inst.m} sites")
    print("=" * 96)
    print(f" {'Méthode':<46}{'Coût (min)':>11}{'trajet':>8}{'attente':>9}{'Écart':>8}{'Temps':>9}")
    print("-" * 96)
    for k, r in res.items():
        if k.startswith("_"):
            continue
        if "error" in r:
            print(f" {k:<46}   {r['error']}")
            continue
        print(f" {k:<46}{r['f']:>11.1f}{r['trajet']:>8.1f}{r['attente']:>9.1f}"
              f"{(r['f']-ref)/ref*100:>7.1f}%{r['time']:>8.2f}s")
    print("=" * 96)


def save_map(inst, S, R, path, zones=True, cercles=True):
    """Carte interactive (HTML) : cercles de couverture + zones vertes/rouges + stations. Cadrée sur la ville."""
    import folium
    B = inst.meta.get("bounds", HK_BOUNDS)
    m = folium.Map(location=inst.meta.get("center", HK_CENTER), zoom_start=11, tiles="OpenStreetMap",
                   min_zoom=10, max_bounds=True, min_lat=B[0][0], max_lat=B[1][0], min_lon=B[0][1], max_lon=B[1][1])
    m.fit_bounds(B)
    cov = inst.A[:, S].any(axis=1)
    if zones:
        wmax = float(inst.w.max())
        for i in range(inst.n):
            folium.CircleMarker(inst.demand[i].tolist(), radius=3 + 12 * math.sqrt(inst.w[i] / wmax),
                                color="#2e7d32" if cov[i] else "#d32f2f", fill=True, fill_opacity=0.7, weight=1,
                                tooltip=f"{inst.w[i]:,.0f} hab.").add_to(m)
    for j in S:
        if cercles:
            folium.Circle(inst.sites[j].tolist(), radius=rayon_km(R) * 1000, color="#1f4fd8", weight=3,
                          fill=True, fill_opacity=0.07).add_to(m)
        folium.Marker(inst.sites[j].tolist(), tooltip=inst.site_names[j],
                      icon=folium.Icon(color="blue", icon="plus-sign")).add_to(m)
    m.save(path)


def plots(inst, res, p, R, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    exact = next((res[k] for k in ("CPLEX", "Branch & Bound") if "S" in res.get(k, {})), None)
    S = exact["S"]
    T = inst.meta.get("pop_totale", inst.w.sum())
    cov = inst.A[:, S].any(axis=1)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.scatter(inst.demand[~cov, 1], inst.demand[~cov, 0], s=9, c="#d94f4f", label="Zone non couverte", zorder=2)
    ax.scatter(inst.demand[cov, 1], inst.demand[cov, 0], s=9, c="#3b8ed0", label="Zone couverte", zorder=2)
    ax.scatter(inst.sites[S, 1], inst.sites[S, 0], marker="*", s=420, c="gold", edgecolor="k", zorder=4,
               label="Stations choisies")
    B = inst.meta.get("bounds", HK_BOUNDS)
    ax.set_xlim(B[0][1], B[1][1]); ax.set_ylim(B[0][0], B[1][0])
    ax.set_title(f"{inst.meta.get('ville', '')} : {p} ambulances, {inst.w[cov].sum()/T*100:.1f} % de la population à ≤ {R} min")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_aspect(1 / math.cos(math.radians(inst.meta.get("center", HK_CENTER)[0])))
    ax.legend(loc="lower right"); fig.tight_layout()
    fig.savefig(os.path.join(outdir, "carte_solution.png"), dpi=160); plt.close(fig)

    H = np.array([e["hist"] for e in res["_eho_all"]]) / T * 100
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(H.mean(0), label="EHO (moyenne)", lw=2)
    ax.fill_between(range(H.shape[1]), H.mean(0) - H.std(0), H.mean(0) + H.std(0), alpha=.2)
    ax.axhline(res["Glouton"]["f"] / T * 100, ls="--", c="gray", label="Glouton")
    ax.axhline(exact["f"] / T * 100, c="green", label="Optimum (exact)")
    ax.set_xlabel("itération"); ax.set_ylabel("population couverte (%)"); ax.set_title("Convergence de l'EHO")
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(outdir, "convergence_eho.png"), dpi=160)
    plt.close(fig)
    try:
        save_map(inst, S, R, os.path.join(outdir, "carte_interactive.html"))
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser(description="Ambulances : MCLP (CPLEX, B&B, glouton, EHO) et cas non linéaire (file d'attente)")
    ap.add_argument("--ville", choices=["hongkong", "alger"], default="hongkong")
    ap.add_argument("--csv", default=None, help="(Alger, facultatif) CSV des communes nom;population;lat;lon")
    ap.add_argument("--modele", choices=["mclp", "file_attente"], default="mclp",
                    help="mclp = linéaire (diapo 6) ; file_attente = non linéaire (diapo 25)")
    ap.add_argument("--p", type=int, default=None, help="nombre de stations (10 à Hong Kong, 5 à Alger)")
    ap.add_argument("--R", type=float, default=10, help="seuil de couverture (minutes)")
    ap.add_argument("--rho", type=float, default=0.6, help="file d'attente : occupation moyenne des stations")
    ap.add_argument("--tau", type=float, default=10, help="file d'attente : durée de service (minutes)")
    ap.add_argument("--cell", type=float, default=1.5, help="taille des cellules de demande OSM (km)")
    ap.add_argument("--road", action="store_true", help="temps de trajet sur le réseau routier réel OSM")
    ap.add_argument("--offline", action="store_true", help="Hong Kong synthétique (test, sans internet)")
    ap.add_argument("--runs", type=int, default=30, help="exécutions de l'EHO")
    ap.add_argument("--timelimit", type=float, default=60, help="limite de temps des méthodes exactes (s)")
    ap.add_argument("--overpass", default=None, help="URL d'un serveur Overpass alternatif")
    ap.add_argument("--seed", type=int, default=0, help="graine aléatoire (même graine = mêmes résultats)")
    ap.add_argument("--out", default="resultats")
    a = ap.parse_args()
    p = a.p or (5 if a.ville == "alger" else 10)

    print("Chargement des données ...")
    if a.ville == "alger" and a.csv:
        base = load_alger(a.csv, a.R, a.road)
    elif a.ville == "alger":
        base = load_osm(a.R, a.cell, a.road, overpass=a.overpass, region="Alger")
    else:
        base = synthetic_hk(a.R) if a.offline else load_osm(a.R, a.cell, a.road, overpass=a.overpass)
    full = with_R(base, a.R)
    print(f"  {full.source} | {full.n} zones x {full.m} sites")
    if full.m < p:
        raise SystemExit("Moins de sites candidats que de stations demandées.")
    os.makedirs(a.out, exist_ok=True)

    if a.modele == "mclp":
        inst = presolve(full)
        print(f"  prétraitement : {inst.meta['presolve']}")
        res = run_mclp(inst, p, a.runs, a.seed, a.timelimit, progress=lambda f, t: print(f">> {t} ..."))
        report(inst, res, p, a.R)
        best = next(res[k] for k in ("CPLEX", "Branch & Bound") if "S" in res.get(k, {}))
        print("\nStations recommandées :")
        for j in best["S"]:
            print(f"  * {inst.site_names[j]:<48} ({inst.sites[j,0]:.4f}, {inst.sites[j,1]:.4f})")
        names_inst = inst
        try:
            plots(inst, res, p, a.R, a.out)
        except ImportError:
            print("matplotlib absent : pas de graphiques.")
    else:
        res = run_queue(full, p, a.rho, a.tau, a.runs, a.seed, a.timelimit,
                        progress=lambda f, t: print(f">> {t} ..."))
        report_queue(full, res, p, a.rho, a.tau)
        best = min((r for k, r in res.items() if not k.startswith(("_", "Optimum du")) and "f" in r),
                   key=lambda r: r["f"])
        print("\nStations recommandées :")
        for j in best["S"]:
            print(f"  * {full.site_names[j]:<48} ({full.sites[j,0]:.4f}, {full.sites[j,1]:.4f})")
        names_inst = full
        try:
            save_map(full, best["S"], a.R, os.path.join(a.out, "carte_interactive.html"))
        except ImportError:
            pass

    out = {k: {kk: vv for kk, vv in v.items() if kk != "hist"} for k, v in res.items() if not k.startswith("_")}
    for k in out:
        if "S" in out[k]:
            out[k]["noms"] = [names_inst.site_names[j] for j in out[k]["S"]]
    json.dump(out, open(os.path.join(a.out, "resultats.json"), "w"), ensure_ascii=False, indent=2, default=float)
    print(f"\nFichiers écrits dans ./{a.out}/")


if __name__ == "__main__":
    main()
