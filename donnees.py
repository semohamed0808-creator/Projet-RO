# -*- coding: utf-8 -*-
"""
Jeux de données RÉELS du projet : zones de demande = les communes d'Alger et les districts de Hong Kong.
Chaque zone : (nom, population, latitude, longitude). La latitude/longitude est le point de demande de la zone
(centre de peuplement approximatif). Les sites candidats (casernes, hôpitaux), les routes et les temps de trajet
viennent, eux, d'OpenStreetMap (voir hk_ambulances.py).
"""

ALGER = dict(
    ville="Alger", type_zone="commune",
    source="ONS, Recensement général de la population et de l'habitat (RGPH) 2008 : population résidente des "
           "57 communes de la wilaya d'Alger (total 2 988 144).",
    # (commune, population RGPH 2008, latitude, longitude)
    zones=[
        ('Bordj El Kiffan', 151950, 36.7455, 3.1914),
        ('Djasr Kasentina', 133247, 36.723, 3.079),
        ('Baraki', 116375, 36.667, 3.096),
        ('Les Eucalyptus', 116107, 36.685, 3.145),
        ('Kouba', 104708, 36.728, 3.08),
        ('Bab Ezzouar', 96597, 36.7228, 3.1833),
        ('Bachdjarah', 93289, 36.73, 3.113),
        ('Reghaïa', 85452, 36.7422, 3.3425),
        ('Bouzaréah', 83797, 36.7869, 3.01),
        ('Chéraga', 80824, 36.7667, 2.95),
        ('Dar El Beïda', 80033, 36.7131, 3.2128),
        ('Birkhadem', 77749, 36.712, 3.05),
        ('Alger-Centre', 75541, 36.7631, 3.0506),
        ('Bourouba', 71661, 36.72, 3.125),
        ('Aïn Bénian', 68354, 36.8, 2.91),
        ("Sidi M'Hamed", 67873, 36.7619, 3.0606),
        ('Bab El Oued', 64732, 36.79, 3.05),
        ('Mohammadia', 62543, 36.73, 3.135),
        ('Rouïba', 61984, 36.735, 3.28),
        ('Douéra', 56998, 36.67, 2.94),
        ('Bordj El Bahri', 52816, 36.7933, 3.2433),
        ('Zéralda', 51552, 36.7114, 2.8433),
        ('El Harrach', 48869, 36.72, 3.14),
        ('Staouéli', 47664, 36.75, 2.8933),
        ('El Biar', 47332, 36.765, 3.03),
        ('Oued Koreiche', 46182, 36.785, 3.04),
        ('Bir Mourad Raïs', 45345, 36.73, 3.05),
        ('Draria', 44141, 36.7167, 2.9967),
        ('Hamma Annassers', 44050, 36.748, 3.073),
        ('Bologhine', 43835, 36.805, 3.045),
        ('Saoula', 41690, 36.705, 3.0),
        ('El Achour', 41070, 36.73, 3.0),
        ('Sidi Moussa', 40750, 36.635, 3.09),
        ('Hussein Dey', 40698, 36.74, 3.095),
        ('El Madania', 40301, 36.739, 3.064),
        ('Casbah', 36762, 36.785, 3.06),
        ('Béni Messous', 36191, 36.787, 2.989),
        ('Dély Ibrahim', 35230, 36.755, 2.99),
        ('Aïn Taya', 34501, 36.7922, 3.2917),
        ('Oued Smar', 32062, 36.705, 3.16),
        ('El Magharia', 31453, 36.725, 3.155),
        ('Hydra', 31133, 36.745, 3.03),
        ('Birtouta', 30575, 36.65, 2.99),
        ('Raïs Hamidou', 28451, 36.8083, 3.015),
        ('Khraïcia', 27910, 36.665, 2.965),
        ('Ouled Fayet', 27593, 36.725, 2.94),
        ('Haraoua', 27565, 36.77, 3.29),
        ('Hammamet', 23990, 36.76, 2.94),
        ('Baba Hassen', 23756, 36.7, 2.98),
        ('El Mouradia', 22813, 36.75, 3.05),
        ('Mahelma', 20758, 36.7, 2.87),
        ('Ouled Chebel', 20006, 36.61, 3.03),
        ('Ben Aknoun', 18838, 36.76, 3.01),
        ('Souidania', 17105, 36.7, 2.89),
        ('Tessala El Merdja', 15847, 36.62, 2.97),
        ('El Marsa', 12100, 36.795, 3.335),
        ('Rahmania', 7396, 36.685, 2.875),
    ],
)

HONG_KONG = dict(
    ville="Hong Kong", type_zone="district",
    source="Census and Statistics Department (C&SD), recensement 2021 : population des 18 districts "
           "(7 411 945 habitants à terre ; 7 413 070 avec la population marine).",
    # (district, nom chinois, population 2021, latitude, longitude)
    zones=[
        ('Central and Western', '中西區', 235953, 22.284, 114.145),
        ('Eastern', '東區', 529603, 22.28, 114.22),
        ('Southern', '南區', 263278, 22.25, 114.165),
        ('Wan Chai', '灣仔區', 166695, 22.275, 114.173),
        ('Kowloon City', '九龍城區', 410634, 22.32, 114.19),
        ('Kwun Tong', '觀塘區', 673166, 22.312, 114.226),
        ('Sham Shui Po', '深水埗區', 431090, 22.33, 114.162),
        ('Wong Tai Sin', '黃大仙區', 406802, 22.342, 114.193),
        ('Yau Tsim Mong', '油尖旺區', 310647, 22.32, 114.169),
        ('Islands', '離島區', 185282, 22.289, 113.943),
        ('Kwai Tsing', '葵青區', 495798, 22.356, 114.129),
        ('North', '北區', 309631, 22.496, 114.133),
        ('Sai Kung', '西貢區', 489037, 22.31, 114.26),
        ('Sha Tin', '沙田區', 692806, 22.383, 114.188),
        ('Tai Po', '大埔區', 316470, 22.451, 114.169),
        ('Tsuen Wan', '荃灣區', 320094, 22.371, 114.114),
        ('Tuen Mun', '屯門區', 506879, 22.391, 113.977),
        ('Yuen Long', '元朗區', 668080, 22.45, 114.015),
    ],
)


def zones(ville):
    """Retourne (noms, population, coordonnées (n,2), source) de la ville demandée."""
    import numpy as np
    d = ALGER if ville == "Alger" else HONG_KONG
    if ville == "Alger":
        noms = [z[0] for z in d["zones"]]
        pop = [z[1] for z in d["zones"]]
        xy = [(z[2], z[3]) for z in d["zones"]]
    else:
        noms = [f"{z[0]} ({z[1]})" for z in d["zones"]]
        pop = [z[2] for z in d["zones"]]
        xy = [(z[3], z[4]) for z in d["zones"]]
    return noms, np.array(pop, float), np.array(xy, float), d["source"]
