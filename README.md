# Optimisation de tournées d'enlèvement réelles (LaDe-P, Jilin) par NRPA et GNRPA

Projet du cours **Monte Carlo Search** — Wissem Bahrouni, Master Artificial Intelligence, Data & Agentics, Université Paris Dauphine.

📄 **Rapport : [rapport/rapport.pdf](rapport/rapport.pdf)** (sources LaTeX dans `rapport/`)

## Résumé

Ordonnancement des enlèvements de colis d'un livreur (TSPTW avec commandes qui arrivent pendant la journée), sur 36 tournées réelles du jeu de données LaDe-P (Cainiao, ville de Jilin).

| Résultat (36 tournées) | |
| --- | --- |
| Information parfaite : GNRPA 10 s + recherche locale vs OR-Tools 10 s | +2,8 % de km, 0 retard |
| Biais GNRPA à trois termes (distance, échéance, attente) | 44 % → 100 % de tournées sans retard |
| Version dynamique : GNRPA avec mémoire vs livreur réel | −21,9 % de km, 0 retard, au niveau d'OR-Tools pour ~5× moins de calcul |

## Contenu

| Fichier | Rôle |
| --- | --- |
| `instances.py` | Chargement et nettoyage de LaDe-P, arrêts, instances (un livreur × un jour), banc d'essai |
| `core.py` | Évaluation, playout, Adapt, NRPA / GNRPA compilés avec numba, redémarrages, recherche locale |
| `baselines.py` | Livreur réel, heuristiques, OR-Tools |
| `dynamic.py` | Version dynamique (commandes découvertes au fil de la journée) |
| `bench.py`, `bench_dyn.py` | Bancs d'essai → `results.csv`, `results_dynamic.csv` |
| `figures.py` | Figures → `figures/` |
| `data/pickup_jl.parquet` | LaDe-P, Jilin — source : https://huggingface.co/datasets/Cainiao-AI/LaDe-P |
| `rapport/` | Rapport PDF et sources LaTeX |

## Reproduire

```bash
pip install pandas pyarrow numba ortools matplotlib
rm results.csv results_dynamic.csv   # les scripts ajoutent des lignes
python bench.py 0 36        # ~25 min sur 2 cœurs
python bench_dyn.py 0 36    # ~15 min
python figures.py
```
