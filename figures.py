import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from instances import *
from core import score, nrpa, improve, seed_numba
import dynamic

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY, LGRAY = "#257de0", "#f47230", "#8c8c8c", "#c8c8c8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
    "axes.axisbelow": True, "figure.dpi": 100})

st = pd.read_csv("results.csv"); dy = pd.read_csv("results_dynamic.csv")
m = st.groupby(["route","classe","methode"]).agg(late=("retards","mean"), km=("km","mean")).reset_index()
cour = m[m.methode=="Livreur réel"].set_index("route").km
m["gain"] = (1-m.km/m.route.map(cour))*100

def hbar(ax, labels, vals, colors, fmt, xlabel):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=colors, height=.62)
    for yi, v in zip(y, vals):
        ax.text(v + max(vals)*.01, yi, fmt(v), va="center", color=INK, fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(labels, color=INK); ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel); ax.tick_params(axis="y", length=0)

# 1. Statique : km moyens (méthodes sans retard seulement + livreur)
order = ["Livreur réel","PPV temporel","GNRPA-2 complet","GNRPA 10 s","GNRPA 10 s + recherche locale","OR-Tools 10 s"]
a = m.groupby("methode").agg(km=("km","mean"), late=("late","mean")).loc[order]
lab = ["Livreur réel","Plus proche voisin temporel","GNRPA niveau 2 (1,4 s)","GNRPA 10 s (redémarrages)","GNRPA 10 s + recherche locale","OR-Tools 10 s"]
col = [GRAY, LGRAY, BLUE, BLUE, BLUE, ORANGE]
fig, ax = plt.subplots(figsize=(8, 3.6))
hbar(ax, lab, a.km.values, col, lambda v: f"{v:.1f} km", "Kilomètres par tournée (moyenne sur 36 tournées réelles)")
fig.suptitle("Information parfaite : GNRPA à 2,8 % d'OR-Tools, 44 % de km en moins que le livreur", x=.01, ha="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig("figures/fig1_statique.png", dpi=200); plt.close(fig)

# 2. Ablation du biais : % tournées sans retard + km
cfg = ["NRPA-2 (sans biais)","GNRPA-2 distance","GNRPA-2 échéance","GNRPA-2 attente","GNRPA-2 complet"]
lab2 = ["Sans biais (NRPA)","Distance seule","Échéance seule","Attente seule","Les trois termes"]
b = m[m.methode.isin(cfg)].groupby("methode").agg(ok=("late", lambda x:(x==0).mean()*100), km=("km","mean")).loc[cfg]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
c2 = [LGRAY]*4 + [BLUE]
hbar(axs[0], lab2, b.ok.values, c2, lambda v: f"{v:.0f} %", "Tournées sans aucun retard")
axs[0].set_xlim(0, 115)
hbar(axs[1], lab2, b.km.values, c2, lambda v: f"{v:.1f} km", "Kilomètres par tournée")
axs[1].tick_params(axis="y", labelleft=False)
fig.suptitle("Ablation du biais GNRPA (niveau 2, 3 graines × 36 tournées)", x=.01, ha="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig("figures/fig2_ablation.png", dpi=200); plt.close(fig)

# 3. Dynamique vs information parfaite : gain vs livreur
dy["m"] = dy.methode + np.where(dy.plan=="réel", "", " ["+dy.plan+"]")
dc = dy[dy.plan=="réel"].set_index("route").km
dy["gain"] = (1-dy.km/dy.route.map(dc))*100
rows = [("PPV en ligne", dy[dy.m=="PPV en ligne [ouvert]"].gain.mean(), LGRAY),
        ("GNRPA dynamique, sans mémoire", dy[dy.m=="GNRPA dynamique (sans mémoire) [ouvert]"].gain.mean(), BLUE),
        ("GNRPA dynamique, avec mémoire", dy[dy.m=="GNRPA dynamique (avec mémoire) [ouvert]"].gain.mean(), BLUE),
        ("OR-Tools dynamique", dy[dy.m=="OR-Tools dynamique (1 s) [ouvert]"].gain.mean(), ORANGE),
        ("Information parfaite (OR-Tools)", m[m.methode=="OR-Tools 10 s"].gain.mean(), GRAY)]
fig, ax = plt.subplots(figsize=(8, 3.2))
hbar(ax, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], lambda v: f"{v:.1f} %", "Kilomètres économisés par rapport au livreur réel (moyenne, %)")
fig.suptitle("Avec la même information que le livreur : environ 22 % de km en moins, sans retard", x=.01, ha="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig("figures/fig3_dynamique.png", dpi=200); plt.close(fig)

# 4. Carte d'une tournée : livreur / GNRPA dynamique / GNRPA information parfaite
df, depot = load(); stops, _ = build_routes(df, depot)
route = "13628_805"
I = make_instance(stops, depot, route)
seed_numba(0); dynamic.OPEN_PATH = True
dtour = dynamic.simulate(I, dynamic.plan_gnrpa_memory)
seed_numba(0)
from core import nrpa_budget
_, stour, _ = nrpa_budget(I, 10); stour = improve(I, stour)[1]
panels = [("Livreur réel", I.courier_tour, GRAY, score(I, I.courier_tour)[2]),
          ("GNRPA dynamique (même information)", np.array(dtour["tour"]), BLUE, dtour["km"]),
          ("GNRPA, information parfaite", stour, ORANGE, score(I, stour)[2])]
x = (I.lng - I.lng[0]) * 111.32 * np.cos(np.radians(I.lat[0])); y = (I.lat - I.lat[0]) * 110.57
fig, axs = plt.subplots(1, 3, figsize=(12, 4.3), sharex=True, sharey=True)
for ax, (t, tour, c, km) in zip(axs, panels):
    path = np.r_[0, tour, 0]
    ax.plot(x[path], y[path], color=c, lw=1.6, zorder=2)
    ax.scatter(x[1:], y[1:], s=22, color="white", edgecolor=INK2, lw=1, zorder=3)
    ax.scatter([x[0]], [y[0]], s=70, marker="s", color=INK, zorder=4)
    ax.set_title(f"{t}\n{km:.1f} km", color=INK, fontsize=10, loc="left")
    ax.set_aspect("equal"); ax.set_xlabel("km (est)")
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
axs[0].set_ylabel("km (nord)")
fig.suptitle(f"Tournée {route} : {I.n-1} arrêts, agence = carré noir", x=.01, ha="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig("figures/fig4_carte.png", dpi=200); plt.close(fig)
print("ok", [p[3] for p in panels])
