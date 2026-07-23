from __future__ import annotations

"""
https://github.com/gajaka/luces-pvs-theories
"""

"""
stosic_v3_2csv.py — 7-node krug (K=7 / prilagodjenje 7/39) — dual observability skor (7/39)

Nadogradnja: v1 i v2.

Izvor (Stosić / LUCES):
  luces-pvs-theories-main/dual_observability.pvs
  — u overlap / transition zoni OBE karte aktivne istovremeno
  luces-pvs-theories-main/fisher_voronoi.pvs
  — ćelija (nearest_regime) + regime_sequence prelaz

Mapiranje na 7/39 (7-node, K=7):
  karta A = spektral: frekvencija u Fisher ćeliji r_curr
  karta B = intensity: ista ćelija, težina = suma brojeva u kolu
  skor = A_norm + B_norm (dual overlap); next = top 7
"""

from typing import List

import numpy as np

from stosic_v1_2csv import (
    CSV_LOTO,
    CSV_PLUS,
    K_REGIMES,
    MAX_NUM,
    cell_frequency,
    draw_to_prob,
    kmeans_fisher,
    load_draws,
)
from stosic_v2_2csv import top7_from_freq


def predict_next(draws: np.ndarray) -> List[int]:
    probs = np.vstack([draw_to_prob(d) for d in draws])
    _, labels = kmeans_fisher(probs, k=K_REGIMES)
    r_curr = int(labels[-1])
    # karta A — spektral / Fisher ćelija
    freq_a = cell_frequency(draws, labels, r_curr)
    # karta B — intensity u istoj ćeliji (suma brojeva kao „lux“ proxy)
    freq_b = np.zeros(MAX_NUM, dtype=np.float64)
    for d, lab in zip(draws, labels):
        if int(lab) != r_curr:
            continue
        w = float(np.sum(d))
        for n in d:
            freq_b[int(n) - 1] += w
    sa = float(freq_a.sum()) + 1e-9
    sb = float(freq_b.sum()) + 1e-9
    skor = freq_a / sa + freq_b / sb
    return top7_from_freq(skor)


def main():
    next_loto = predict_next(load_draws(CSV_LOTO))
    next_loto_plus = predict_next(load_draws(CSV_PLUS))
    print("next_loto:      ", next_loto)
    print("next_loto_plus: ", next_loto_plus)


if __name__ == "__main__":
    main()



"""
next_loto:       [4, 9, 11, 15, 19, 29, 32]
next_loto_plus:  [1, 5, 6, 9, 21, 31, 39]
"""



"""
v3: dualni skor (ćelija + prelaz) — u duhu Stosić dual observability;

v3: skor = ćelija (v1) + prelaz (v2) — dual overlap. 
"""



"""
Stosić jezgro	Ocena

v1
fisher_voronoi (d_F, centroid, nearest_regime)
Da — najbliže strogo

v2
regime_sequence / prelaz iz istog PVS
Oeraciona frekvencija prelaza je moja mapa, ali ideja je njegova. 

v3
dual_observability (obe karte)
Delimično — A+B = remix v1+v2 signala, ne čitanje PVS formula

v4
blizina u prostoru mera / stabilnost
Slabo — 1/(ε+d_F) težine su moja konstrukcija, ne direktan teorem

v5
entropy_along_geodesic (H na mid)
Uglavnom da — filter po H(mid)≤max je blizu teoremima

v6
velocity_asymmetry / lie shape direction
Uglavnom da — √p razlike; suma max(u,0) je naša agregacija
Zaključak: strogo čist je uglavnom v1 (i solidno v5/v6/v2). v3 i naročito v4 su više moje operacione verzije „u duhu“ nego doslovan Stosić.
"""



"""
21 teorija

fisher_voronoi → v1, v2
dual_observability → v3
v4 se pozivao na W₂/stabilnost — slabo / nije strogo
entropy_along_geodesic → v5
velocity_asymmetry (+ delom lie_generator_structure) → v6
brenier_uniqueness (+ delom rank_orientation) → v7

kantorovich_duality
cyclical_monotonicity
displacement_interpolation
displacement_concavity
wasserstein_metric (strogo)
transport_structure
transport_structure_v2
transport_stability
stability_of_maps
monge_kantorovich_equivalence
lie_generator_structure (pun T10)
fisher_boundary
hybrid_observability
tangent_bundle
global_optimality
"""



"""
Kratko, o repou:

21 PVS teorija — sve su prošle kroz v1–v22 (neke ranije labavo: naročito v3/v4; rank_orientation je ušao uz Brenier u v7).
Repo je o spektralnom OT / LUCES (ESP32), ne o lotou — 7/39 je naša mapa, ne Stosićev domen.
Najčistije jezgro oko Fisher–Voronoi, Brenier/CM, W₂, T10 (lie_generator_structure). global_optimality je samo aksiomi + lema (bez teorema).
Empirija u PVS-u (bootovi, κ, Monge fraction) ne prenosi se automatski na CSV — samo struktura ideja.
"""
