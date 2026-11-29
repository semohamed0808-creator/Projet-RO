# -*- coding: utf-8 -*-
"""
Interface web du projet « Où placer les ambulances ? » (Alger / Hong Kong).
    pip install streamlit
    streamlit run app.py
Doit être dans le même dossier que hk_ambulances.py. L'interface suit l'exposé :
  - modèle LINÉAIRE  : MCLP (diapo 6)  ->  CPLEX, Branch & Bound, Glouton, EHO
  - modèle NON LINÉAIRE : file d'attente (diapo 25)  ->  énumération exhaustive, Glouton, EHO
"""
import contextlib
import html
import inspect
import json
import math
import os

import folium
import numpy as np
import pandas as pd
import streamlit as st

import hk_ambulances as hk

st.set_page_config(page_title="Ambulances · Alger & Hong Kong", page_icon="🚑", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem;}
      [data-testid="stMetricValue"] {font-size: 1.7rem;}
      .hero {padding: 1.1rem 1.4rem; border-radius: 14px; margin-bottom: 1rem;
             background: linear-gradient(120deg, #7a1f2b 0%, #c0392b 55%, #e67e22 100%); color: white;}
      .hero h1 {margin: 0; font-size: 1.9rem; color: white;}
      .hero p {margin: .25rem 0 0 0; opacity: .92;}
    </style>
    """,
    unsafe_allow_html=True,
)
hero = st.empty()

if not all(hasattr(hk, a) for a in ("run_queue", "run_mclp", "with_R")) or \
        "overpass" not in inspect.signature(hk.load_osm).parameters:
    st.error("Ton fichier **hk_ambulances.py** est une ancienne version. Remplace-le par la dernière version, "
             "puis relance l'application.")
    st.stop()

SERVEURS = {"Serveur officiel (overpass-api.de)": "https://overpass-api.de/api",
            "Serveur kumi.systems": "https://overpass.kumi.systems/api"}
LIN = "Linéaire : couverture maximale (MCLP)"
FILE = "Non linéaire : file d'attente"
EXACTES = ("CPLEX", "Branch & Bound", "Énumération exhaustive")

# ============================================================================ barre latérale
with st.sidebar:
    st.header("⚙️ Paramètres")
    ville = st.radio("Ville", ["Alger", "Hong Kong"], horizontal=True)

    csv_path = ""
    if ville == "Hong Kong":
        source = st.radio("Données", ["OpenStreetMap", "Données de test (hors ligne)"], index=0,
                          help="OpenStreetMap : vrais sites (casernes, hôpitaux) et vrais noms. "
                               "Le premier chargement dure quelques minutes, puis tout est mis en cache.")
    else:
        source = st.radio("Données", ["OpenStreetMap", "Communes (CSV)"], index=0,
                          help="OpenStreetMap : zones résidentielles + casernes/hôpitaux réels, population estimée. "
                               "CSV : les 57 communes avec leur population de recensement (comme l'exposé).")
        if source.startswith("Communes"):
            csv_path = st.text_input("Fichier des communes (CSV)", "data/communes_alger.csv",
                                     help="Colonnes : nom ; population ; lat ; lon. Créé par extraire_communes.py.")
    offline = source.startswith("Données de test")
    osm = source == "OpenStreetMap"

    st.markdown("**Le problème**")
    p = st.slider("Nombre de stations p", 1, 30, 5 if ville == "Alger" else 10,
                  help="Budget : on ouvre au plus p stations d'ambulances.")
    R = st.select_slider("Seuil de couverture R (minutes)", options=[3, 4, 5, 6, 8, 10, 12, 15], value=10,
                         help="Une zone est « couverte » si une station est à R minutes ou moins. "
                              "L'exposé étudie 5, 8 et 10 minutes.")
    modele = st.radio("Modèle", [LIN, FILE],
                      help="Linéaire : on maximise la population couverte. "
                           "Non linéaire : on minimise le temps de trajet + l'attente dans la file de chaque station.")
    rho_bar, tau = 0.6, 10.0
    if modele == FILE:
        rho_bar = st.slider("Occupation moyenne ρ des stations", 0.1, 0.9, 0.6, 0.05,
                            help="Part du temps où une ambulance est occupée (0,6 dans l'exposé).")
        tau = float(st.slider("Durée de service τ (minutes)", 2, 30, 10,
                              help="Durée moyenne d'une intervention (10 min dans l'exposé)."))

    st.markdown("**Temps de trajet**")
    mode_temps = st.radio("Calcul des temps", ["Réseau routier réel (OSM)", "Approximation rapide"],
                          index=0, disabled=offline,
                          help="Réseau routier réel : plus court chemin sur le graphe OSM (comme OSRM dans l'exposé), "
                               "plus long la première fois. Approximation : distance à vol d'oiseau × 1,35 à 40 km/h.")
    road = (mode_temps.startswith("Réseau")) and not offline

    with st.expander("Données OpenStreetMap"):
        cell = st.slider("Taille des cellules de demande (km)", 0.5, 4.0, 1.5 if ville == "Hong Kong" else 1.0, 0.5,
                         disabled=not osm, help="Plus petit = plus de zones = calcul plus long.")
        serveur = st.selectbox("Serveur OpenStreetMap (Overpass)", list(SERVEURS), disabled=not osm,
                               help="Si l'un est lent ou en panne, essaie l'autre.")
        autre = st.text_input("Autre serveur (facultatif)", "", disabled=not osm, placeholder="https://…/api")
        overpass = autre.strip() or SERVEURS[serveur]
        if st.button("Tester le serveur", disabled=not osm):
            try:
                import requests
                r = requests.get(overpass.rstrip("/") + "/status", timeout=15)
                st.success("✅ Le serveur répond.") if r.ok else st.error(f"Le serveur répond avec l'erreur {r.status_code}.")
            except Exception as e:
                st.error(f"❌ Pas de réponse : {e.__class__.__name__}. Vérifie ta connexion ou change de serveur.")

    liste = hk.METHODES_MCLP if modele == LIN else hk.METHODES_FILE
    methodes = st.multiselect("Méthodes à comparer", liste, default=liste, key=f"meth_{modele}")
    lineaire = True
    if modele == FILE:
        lineaire = st.checkbox("Comparer avec les optimums linéaires (MCLP, p-médian)", True,
                               help="Montre que l'optimum du MCLP ou du p-médian n'est plus bon quand il y a une file d'attente.")

    with st.expander("Réglages des algorithmes"):
        runs = st.slider("Exécutions de l'EHO", 1, 50, 30,
                         help="L'EHO utilise du hasard : on le lance plusieurs fois (30 dans l'exposé) et on garde "
                              "la meilleure, la moyenne et l'écart-type.")
        tl = st.slider("Limite de temps des méthodes exactes (s)", 5, 600, 60)
        seed = st.number_input("Graine aléatoire", 0, 10_000, 0,
                               help="Fixe le tirage au sort de l'EHO : avec la même graine, on retrouve exactement les "
                                    "mêmes résultats (reproductibilité). Les exécutions successives utilisent les graines "
                                    "g, g+1, g+2, … Change la graine pour un autre tirage.")
    lancer = st.button("▶️ Lancer la comparaison", type="primary", width="stretch")

hero.markdown(
    f"""<div class="hero"><h1>🚑 Où placer les ambulances à {ville} ?</h1>
    <p>{'Couverture maximale (MCLP) · CPLEX · Branch &amp; Bound · Glouton · Éléphants (EHO)' if modele == LIN else
        'File d’attente (non linéaire) · Énumération · Glouton · Éléphants (EHO)'}</p></div>""",
    unsafe_allow_html=True)

with st.expander("ℹ️ Mode d'emploi : comment lire ce programme"):
    st.markdown(
        "1. **Choisis la ville et les données** (OpenStreetMap = vrais sites et vrais noms).\n"
        "2. **Règle le problème** : *p* stations, seuil *R* minutes.\n"
        "3. **Choisis le modèle** :\n"
        "   - *Linéaire (MCLP)* : on veut couvrir un maximum d'habitants à moins de *R* minutes.\n"
        "   - *Non linéaire (file d'attente)* : on minimise le temps moyen = trajet + attente, car une station "
        "trop chargée fait attendre les appels. Les optimums du modèle linéaire deviennent alors mauvais.\n"
        "4. **Clique sur « Lancer la comparaison »**, puis regarde les onglets Carte, Comparaison, EHO, Données & modèle.\n\n"
        "*Méthodes* : **CPLEX / Branch & Bound** = exactes (optimum prouvé) · **Glouton** = rapide mais peut se piéger · "
        "**EHO** = troupeau d'éléphants, avec du hasard (d'où la graine aléatoire et les 30 exécutions)."
    )

# ============================================================================ données
def charger(ville, source, cell, road, overpass, csv_path):
    if ville == "Alger" and csv_path:
        return hk.load_alger(csv_path, 10.0, road)
    if source.startswith("Données de test"):
        return hk.synthetic_hk(10.0)
    return hk.load_osm(10.0, cell, road, overpass=overpass or None, region=ville)


if ville == "Alger" and csv_path and not os.path.exists(csv_path):
    st.error(f"Le fichier **{csv_path}** n'existe pas encore.")
    st.markdown("Crée-le avec :\n```\npython extraire_communes.py t.py\n```\npuis recharge la page (F5).")
    st.stop()

class Journal:
    """Affiche en direct les messages [OSM] du chargement (au lieu de les cacher dans le terminal)."""
    def __init__(self, zone):
        self.zone, self.lignes, self.buf = zone, [], ""

    def write(self, txt):
        self.buf += txt
        while "\n" in self.buf:
            ligne, self.buf = self.buf.split("\n", 1)
            if ligne.strip():
                self.lignes.append(ligne.strip())
                self.zone.code("\n".join(self.lignes[-12:]), language=None)
        return len(txt)

    def flush(self):
        pass


cle_donnees = (ville, source, float(cell), road, overpass, csv_path)
try:
    if st.session_state.get("cle_donnees") != cle_donnees:      # cache de session : on ne recharge que si ça change
        with st.status("Chargement des données…", expanded=True) as statut:
            zone = st.empty()
            with contextlib.redirect_stdout(Journal(zone)):
                st.session_state["base"] = charger(*cle_donnees)
            statut.update(label="Données chargées ✅", state="complete", expanded=False)
        st.session_state["cle_donnees"] = cle_donnees
    base = st.session_state["base"]
except (SystemExit, Exception) as e:
    st.error(f"Impossible de charger les données : {e}")
    st.info("Essaie un autre serveur Overpass, ou relance dans quelques minutes.")
    st.stop()

full = hk.with_R(base, float(R))          # toutes les zones et tous les sites (modèle file d'attente)
st.success(f"**Données utilisées : {full.source}** · {full.n} zones · {full.m} sites · "
           f"temps de trajet : **{full.meta.get('temps', '?')}**  \n"
           f"Exemples de sites : {' ; '.join(full.site_names[:3])}")
inst = hk.presolve(full)                  # version simplifiée pour le MCLP
if full.m < p:
    st.error(f"Seulement {full.m} sites candidats pour p = {p}. Diminue p.")
    st.stop()

lin = modele == LIN
I = inst if lin else full                 # instance dont les numéros de sites servent à l'affichage
total = float(inst.meta["pop_totale"]) if lin else float(full.w.sum())
sig = (ville, source, csv_path, road, cell, R, p, modele, rho_bar, tau, tuple(methodes), lineaire, runs, tl, seed)

# ============================================================================ calcul
if lancer:
    if not methodes:
        st.warning("Choisis au moins une méthode dans « Méthodes à comparer » (barre latérale), puis relance.")
    else:
        bar = st.progress(0.0, text="Démarrage…")
        cb = lambda f, t: bar.progress(min(float(f), 1.0), text=f"{t} …")
        if lin:
            st.session_state["res"] = hk.run_mclp(inst, p, runs, int(seed), float(tl), methodes, cb)
        else:
            st.session_state["res"] = hk.run_queue(full, p, rho_bar, tau, runs, int(seed), float(tl),
                                                   methodes, lineaire, cb)
        st.session_state["sig"] = sig
        bar.empty()

res = st.session_state.get("res") or None
if res is not None and st.session_state.get("sig") != sig:
    st.warning("Les paramètres ont changé depuis le dernier calcul : relance la comparaison.")
    res = None


# ============================================================================ outils d'affichage
def afficher_html(code, hauteur):
    if hasattr(st, "iframe"):
        st.iframe(code, height=hauteur)
    else:
        import streamlit.components.v1 as components
        components.html(code, height=hauteur)


def carte(S, zones=True, cercles=True, candidats=False):
    """Carte cadrée sur la ville : cercles de couverture, zones vertes (couvertes) / rouges, stations."""
    B = I.meta.get("bounds", hk.HK_BOUNDS)
    m = folium.Map(location=I.meta.get("center", hk.HK_CENTER), zoom_start=11, tiles="OpenStreetMap",
                   control_scale=True, min_zoom=10, max_bounds=True,
                   min_lat=B[0][0], max_lat=B[1][0], min_lon=B[0][1], max_lon=B[1][1])
    m.fit_bounds(B)
    cov = I.A[:, S].any(axis=1)
    if candidats:
        for j in range(I.m):
            if j not in S:
                folium.CircleMarker(I.sites[j].tolist(), radius=2, color="#555", weight=0, fill=True,
                                    fill_opacity=0.8, tooltip=html.escape(I.site_names[j])).add_to(m)
    if cercles:
        for j in S:
            folium.Circle(I.sites[j].tolist(), radius=hk.rayon_km(float(R)) * 1000, color="#1f4fd8", weight=3,
                          fill=True, fill_opacity=0.07).add_to(m)
    if zones:
        wmax = float(I.w.max())
        for i in range(I.n):
            folium.CircleMarker(I.demand[i].tolist(), radius=3 + 12 * math.sqrt(I.w[i] / wmax),
                                color="#2e7d32" if cov[i] else "#d32f2f", fill=True, fill_opacity=0.7, weight=1,
                                tooltip=f"{I.w[i]:,.0f} hab. · {'couvert' if cov[i] else 'non couvert'}").add_to(m)
    for j in S:
        folium.Marker(I.sites[j].tolist(), tooltip=html.escape(I.site_names[j]),
                      icon=folium.Icon(color="blue", icon="plus-sign")).add_to(m)
    return m


def lignes(res):
    """Les méthodes dans l'ordre d'affichage (sans les clés techniques)."""
    return [(k, r) for k, r in res.items() if not k.startswith("_")]


def tableau_lin(res):
    ref = max((r["f"] for _, r in lignes(res) if "f" in r), default=0.0) or 1.0
    rows = []
    for k, r in lignes(res):
        if "error" in r:
            rows.append({"Méthode": k, "Remarques": r["error"]}); continue
        rem = ""
        if "nodes" in r: rem = f"{r['nodes']} nœuds · écart prouvé {r['gap']*100:.2f} % · {r['status']}"
        elif "gap" in r: rem = f"écart MIP {r['gap']*100:.3f} %"
        elif k == "EHO": rem = f"moyenne {r['moyenne']/total*100:.2f} % ± {r['ecart_type']/total*100:.2f} % ({r['runs']} exéc.)"
        rows.append({"Méthode": k, "Pop. couverte": round(r["f"]), "% population": round(r["f"] / total * 100, 2),
                     "Écart à l'optimum (%)": round((ref - r["f"]) / ref * 100, 2),
                     "Temps (s)": round(r["time"], 3), "Remarques": rem})
    return pd.DataFrame(rows)


def tableau_file(res):
    base_rows = [r["f"] for k, r in lignes(res) if "f" in r and not k.startswith("Optimum du")]
    ref = min(base_rows) if base_rows else 1.0
    rows = []
    for k, r in lignes(res):
        if "error" in r:
            rows.append({"Méthode": k, "Remarques": r["error"]}); continue
        rem = ""
        if "combos" in r: rem = f"{r['combos']:,} combinaisons testées · {r['status']}".replace(",", " ")
        elif k == "EHO": rem = f"moyenne {r['moyenne']:.1f} ± {r['ecart_type']:.1f} min ({r['runs']} exéc.)"
        elif k.startswith("Optimum du"): rem = "optimum du modèle linéaire, jugé avec le coût complet"
        rows.append({"Méthode": k, "Coût moyen (min)": round(r["f"], 2), "dont trajet": round(r["trajet"], 2),
                     "dont attente": round(r["attente"], 2),
                     "Écart au meilleur (%)": round((r["f"] - ref) / ref * 100, 1),
                     "Temps (s)": round(r["time"], 3), "Remarques": rem})
    return pd.DataFrame(rows)


# ============================================================================ onglets
t_map, t_cmp, t_eho, t_data = st.tabs(["🗺️ Carte", "📊 Comparaison", "🐘 EHO", "📁 Données & modèle"])

with t_map:
    if res is None:
        st.info("Choisis tes paramètres à gauche, puis clique sur **Lancer la comparaison**.")
    else:
        dispo = [k for k, r in lignes(res) if "S" in r]
        if not dispo:
            st.warning("Aucune méthode n'a produit de solution. Regarde l'onglet « Comparaison ».")
            st.stop()
        c0, c1 = st.columns([1, 3])
        with c0:
            choix = st.selectbox("Solution affichée", dispo)
            S = res[choix]["S"]
            if lin:
                cov = I.A[:, S].any(axis=1)
                st.metric("Population couverte", f"{I.w[cov].sum()/total*100:.2f} %",
                          help=f"≈ {I.w[cov].sum():,.0f} habitants à ≤ {R} min".replace(",", " "))
                st.metric("Zones couvertes", f"{int(cov.sum())} / {I.n}")
            else:
                c = hk.cost_queue(full, S, rho_bar, tau)
                st.metric("Coût moyen", f"{c['cout']:.1f} min", help="trajet moyen + attente moyenne par habitant")
                st.metric("dont trajet / attente", f"{c['trajet']:.1f} / {c['attente']:.1f} min")
            cercles = st.checkbox("Cercles de couverture", True,
                                  help="Rayon équivalent à R minutes (vol d'oiseau, 40 km/h, détour 1,35) : indicatif.")
            zones = st.checkbox("Zones 🟢 couvertes / 🔴 non couvertes", True)
            candidats = st.checkbox("Autres sites candidats", False)
        with c1:
            afficher_html(carte(S, zones, cercles, candidats)._repr_html_(), 650)
        if lin:
            st.markdown("**Stations choisies**")
            st.dataframe(pd.DataFrame({"Station": [I.site_names[j] for j in S]}), hide_index=True, width="stretch")
        else:
            st.markdown("**Stations choisies et leur charge** (file M/M/1 : plus ρ est proche de 1, plus l'attente explose)")
            st.dataframe(pd.DataFrame({
                "Station": [I.site_names[j] for j in S],
                "Population desservie": c["L"].round().astype(int),
                "Occupation ρ": c["rho"].round(2),
                "Attente moyenne (min)": c["wait"].round(1),
                "État": ["⚠️ saturée" if r >= hk.RHO_MAX else "ok" for r in c["rho"]]}),
                hide_index=True, width="stretch")

with t_cmp:
    if res is None:
        st.info("Lance d'abord la comparaison.")
    else:
        if lin:
            df = tableau_lin(res)
            ok = df.dropna(subset=["% population"]) if "% population" in df else df.iloc[0:0]
            ref = ok["% population"].max() if len(ok) else 0
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Meilleure couverture", f"{ref:.2f} %")
            k2.metric("Population totale", f"{total/1e6:.2f} M")
            k3.metric("Zones × sites", f"{inst.n} × {inst.m}")
            if "Glouton" in res and "f" in res["Glouton"]:
                best_f = max(r["f"] for _, r in lignes(res) if "f" in r)
                k4.metric("Perte du glouton", f"{(best_f - res['Glouton']['f'])/best_f*100:.2f} %")
            st.dataframe(df, hide_index=True, width="stretch")
            if len(ok):
                a, b = st.columns(2)
                with a:
                    st.markdown("**Population couverte (%)**"); st.bar_chart(ok.set_index("Méthode")["% population"])
                with b:
                    st.markdown("**Temps de calcul (s)**"); st.bar_chart(ok.set_index("Méthode")["Temps (s)"])
            if "_eho_all" in res:
                ex = [r["f"] for k, r in lignes(res) if k in EXACTES and "f" in r]
                if ex:
                    e = np.array([x["f"] for x in res["_eho_all"]])
                    st.caption(f"EHO : optimum atteint dans {int((e >= max(ex) - 1e-6).sum())} exécutions sur {len(e)}.")
        else:
            df = tableau_file(res)
            ok = df.dropna(subset=["Coût moyen (min)"]) if "Coût moyen (min)" in df else df.iloc[0:0]
            if len(ok):
                prop = ok[~ok["Méthode"].str.startswith("Optimum du")]
                k1, k2, k3 = st.columns(3)
                k1.metric("Meilleur coût moyen", f"{prop['Coût moyen (min)'].min():.1f} min")
                k2.metric("Population", f"{total/1e6:.2f} M")
                k3.metric("Zones × sites", f"{full.n} × {full.m}")
            st.dataframe(df, hide_index=True, width="stretch")
            if len(ok):
                st.markdown("**Coût moyen par habitant (min) : plus bas = mieux**")
                st.bar_chart(ok.set_index("Méthode")["Coût moyen (min)"])
                if any(ok["Méthode"].str.startswith("Optimum du")):
                    st.info("Les lignes « Optimum du MCLP » et « Optimum du p-médian » sont les meilleures solutions des "
                            "modèles linéaires, **jugées avec le coût complet** : leur coût est bien plus élevé, car "
                            "elles ignorent l'attente dans la file. C'est la leçon de la diapo 25.")
        out = {k: {kk: vv for kk, vv in v.items() if kk != "hist"} for k, v in lignes(res)}
        for k in out:
            if "S" in out[k]:
                out[k]["noms"] = [I.site_names[j] for j in out[k]["S"]]
        d1, d2 = st.columns(2)
        d1.download_button("📥 Tableau (CSV)", df.to_csv(index=False), "comparaison.csv", "text/csv")
        d2.download_button("📥 Résultats détaillés (JSON)", json.dumps(out, ensure_ascii=False, indent=2, default=float),
                           "resultats.json", "application/json")

with t_eho:
    if res is None or "_eho_all" not in res:
        st.info("Lance la comparaison avec la méthode EHO cochée.")
    else:
        if lin:
            H = np.array([e["hist"] for e in res["_eho_all"]]) / total * 100
            unite, sens = "population couverte (%)", "monte"
            ref_lines = {"Glouton": res.get("Glouton", {}).get("f")}
            ref_lines = {k: v / total * 100 for k, v in ref_lines.items() if v is not None}
            ex = [r["f"] / total * 100 for k, r in lignes(res) if k in EXACTES and "f" in r]
            if ex: ref_lines["Optimum (exact)"] = max(ex)
        else:
            H = np.array([e["hist"] for e in res["_eho_all"]])
            unite, sens = "coût moyen (min)", "descend"
            ref_lines = {k: res[k]["f"] for k in ("Glouton", "Énumération exhaustive") if k in res and "f" in res[k]}
        dfc = pd.DataFrame({"EHO (moyenne)": H.mean(0), "EHO (meilleure exécution)": H.max(0) if lin else H.min(0)})
        for k, v in ref_lines.items():
            dfc[k] = v
        dfc.index.name = "itération"
        st.markdown(f"**Convergence du troupeau** ({unite} : la courbe {sens} au fil des itérations)")
        st.line_chart(dfc)
        m1, m2, m3 = st.columns(3)
        fin = H[:, -1]
        m1.metric("Moyenne", f"{fin.mean():.2f}")
        m2.metric("Écart-type", f"{fin.std():.2f}")
        m3.metric("Meilleure", f"{(fin.max() if lin else fin.min()):.2f}")
        with st.expander("Comment fonctionne l'EHO ici ? (diapo 17)", expanded=True):
            st.markdown(
                "- Une **solution** = un ensemble de p sites. Le troupeau : 10 clans de 8 éléphants, 100 itérations.\n"
                "- La **matriarche** est le meilleur éléphant de son clan.\n"
                "- Chaque éléphant « se rapproche » de la matriarche : il reprend une partie de ses sites (α = 0,6).\n"
                "- La matriarche est tirée vers le **centre du clan**, c'est-à-dire les sites les plus fréquents (β = 0,8).\n"
                "- Le **pire** éléphant est remplacé par une solution aléatoire, pour garder de la diversité.\n"
                "- Il y a du **hasard** : c'est pourquoi on le lance plusieurs fois (graine aléatoire) et on regarde la "
                "moyenne et l'écart-type.")

with t_data:
    st.markdown(f"**Source :** {I.source} · " + (f"**Prétraitement :** {inst.meta.get('presolve', '')}" if lin else
                                                 f"**{full.n} zones × {full.m} sites** (sans prétraitement)"))
    if ville == "Alger" and csv_path:
        st.caption("Population : celle du fichier CSV fourni (recensement). Sites candidats = centres des communes.")
    elif offline:
        st.caption("Données de test : uniquement pour vérifier que le programme fonctionne.")
    elif ville == "Alger":
        st.caption("Population = estimation (surface résidentielle OSM mise à l'échelle sur 2,99 M d'habitants, RGPH 2008). "
                   "Sites = casernes, hôpitaux et stations d'ambulance d'OSM.")
    else:
        st.caption("Population = estimation (surface résidentielle OSM mise à l'échelle sur 7,41 M d'habitants, recensement 2021). "
                   "Sites = casernes, hôpitaux et stations d'ambulance d'OSM.")
    with st.expander("Le modèle", expanded=True):
        if lin:
            st.latex(r"\max \sum_i d_i z_i \quad \text{s.c.}\quad z_i \le \sum_{j\in N_i} y_j \;\forall i,\qquad "
                     r"\sum_j y_j \le p,\qquad y_j, z_i\in\{0,1\}")
            st.markdown("*d_i* = population de la zone i · *y_j* = 1 si on ouvre le site j · *z_i* = 1 si la zone i est couverte · "
                        "*N_i* = sites à moins de R minutes de i.")
        else:
            st.latex(r"\text{Coût}(S)=\sum_i d_i\, t_{i,s(i)} \;+\; \sum_{s\in S} L_s\,\tau\,\frac{\rho_s}{1-\rho_s}"
                     r"\qquad \rho_s=\bar\rho\,\frac{p\,L_s}{\sum_i d_i}")
            st.markdown("*t_{i,s(i)}* = temps de trajet jusqu'à la station la plus proche · *L_s* = population desservie par la "
                        "station s · *τ* = durée de service · *ρ_s* = occupation de la station s (file M/M/1) · "
                        f"occupation plafonnée à {hk.RHO_MAX} (station saturée). Le coût affiché est divisé par la population totale.")
    cs, cd = st.columns(2)
    with cs:
        st.markdown("**Sites candidats**")
        st.dataframe(pd.DataFrame({"Site": I.site_names, "lat": I.sites[:, 0].round(5), "lon": I.sites[:, 1].round(5)}),
                     hide_index=True, width="stretch")
    with cd:
        st.markdown("**Zones de demande**")
        st.dataframe(pd.DataFrame({"lat": I.demand[:, 0].round(5), "lon": I.demand[:, 1].round(5),
                                   "population": I.w.round().astype(int)}), hide_index=True, width="stretch")
