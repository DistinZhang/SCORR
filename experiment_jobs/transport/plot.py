"""Redraw transport panels from coordinates, integer costs and retained node sets."""
import json
import math
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import data
from scorr import TRANS, analysis_args, figure_font, new_output, rows, write
from scorr.report import transport

WIDTH = 190 / 25.4 * 72
BOUNDS = {"london": (-.65, .29, 51.38, 51.73), "airport": (-180., 180., -60., 83.)}
LCC, OTHER, REMOVED = "#166A9F", "#A8AFB6", "#BD4B48"
METHODS = ("SCORR", "AT-ILS", "GND", "GNDR", "EGND", "FINDER")


def style():
    family = figure_font()
    plt.rcParams.update({"font.family":family,"font.size":7,"mathtext.fontset":"stix",
                         "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.5,
                         "pdf.fonttype":42,"xtick.major.size":0,"ytick.major.size":2.4,
                         "ytick.major.width":.5})


def comparison(out, stats, control):
    write(out/"multiseed_summary.csv",stats)
    by_case = {(r["network"],r["budget_ratio"]):r for r in stats if r["method"]=="SCORR"}
    blue,gray = "#176899","#DBE2E8"
    fig, axes = plt.subplots(1,2,figsize=(190/25.4,214/72))
    fig.subplots_adjust(left=.075,right=.985,top=.824,bottom=.21,wspace=.175)
    fig.legend([Patch(fc=blue),Patch(fc=gray)],["Largest connected component","Other retained nodes"],
               loc="upper center",ncol=2,frameon=False,fontsize=7.9,handlelength=1.4)
    for j,net in enumerate(("london","airport")):
        ax = axes[j]
        ax.set_title(("(a) London Underground","(b) Aviation network")[j],loc="left",fontsize=7,pad=6)
        ax.set_ylim(0, (285,510)[j])
        ax.set_yticks(range(0, (251,501)[j], (50,100)[j]))
        ax.set_xlim(-.62,3.94)
        if not j:
            ax.set_ylabel("Retained nodes",fontsize=9)
        ticks,labels = [],[]
        for col,b in enumerate(data.RATIOS):
            left = col*2.32
            ax.text(left+.5,-.211,rf"$\rho={float(b)*100:.0f}\%$",ha="center",va="top",
                    transform=ax.get_xaxis_transform(),fontsize=9)
            for idx,r in enumerate((by_case[net,b],control[net,b])):
                x = left+idx
                lcc = float(r["LCC"] if idx else r["LCC_mean"])
                total = float(r["retained"] if idx else r["retained_mean"])
                removed = str(r["removal_count"]) if idx else f'{r["removed_mean"]:.1f}'
                ticks.append(x)
                labels.append(f'{r["method"]}\nRemoved: {removed}')
                ax.bar(x,total,.62,color=gray)
                ax.bar(x,lcc,.62,color=blue)
                # The top whisker describes total retained nodes, not the gray segment.
                for field,level in (("LCC",lcc),("retained",total)):
                    if field=="retained" and total==lcc:
                        continue
                    sd = 0 if idx else float(r[field+"_sd"])
                    if sd>0:
                        ax.errorbar(x,level,yerr=sd,ecolor="#192939",fmt="none",capsize=3.4,
                                    capthick=.7,elinewidth=.75,zorder=4)
                    label = str(int(level)) if idx else f"{level:.1f} ± {sd:.2f}"
                    ax.annotate(label,(x,level+sd),xytext=(0,2.4),textcoords="offset points",
                                ha="center",va="bottom",fontsize=7.55)
        ax.set_xticks(ticks,labels)
    fig.savefig(out/"figure_10.pdf",metadata={"CreationDate":None})
    plt.close(fig)


def distribution(out, control):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH/72, 158/72))
    fig.subplots_adjust(left=.075, right=.984, bottom=31/158, top=141/158, wspace=.172)
    axes[0].set_ylabel("Number of nodes", fontsize=9, labelpad=5)
    for ax, net, title in zip(axes, ("london", "airport"),
                              ("(a) London Underground", "(b) Aviation network"), strict=True):
        airport = net == "airport"
        ax.set_title(title, loc="left", pad=6, fontsize=7)
        ax.spines[["left", "bottom"]].set(color="black", linewidth=.55)
        ax.tick_params(labelsize=7, length=2.6, width=.55)
        ax.set(xlim=(0,100), ylim=(0,1030 if airport else 82), xticks=range(0,101,5),
               yticks=range(0,1001,200) if airport else range(0,81,20))
        ax.set_xlabel("Cost ratio (%)", fontsize=9, labelpad=4)
        # Count newly affordable nodes in each 5% interval, including exact ties.
        costs = np.sort(data.costs(net, "passengers")).astype(np.int64)
        x = np.arange(5, 101, 5)
        counts = np.searchsorted(costs.cumsum(), x*costs.sum()//100, side="right")
        assert list(counts[:2]) == [int(control[net,b]["removal_count"]) for b in data.RATIOS]
        for end, count in zip(x, np.diff(counts, prepend=0), strict=True):
            focus = end <= 10
            ax.bar(end-2.5, count, width=4.6, color="#197D79" if focus else "#89BDB9", zorder=3)
            ax.annotate(str(count), (end-2.5, count), xytext=(1.5 if count >= 100 else 0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7,
                        color="#105D5C" if focus else "#253939",
                        fontweight="bold" if focus else "normal")
    fig.savefig(out/"figure_7.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def segments(a, b):
    """Split chords at the date line to avoid drawing across the entire map."""
    delta = b[0] - a[0]
    if abs(delta) <= 180:
        return [(a, b)]
    boundary = -180 if delta > 180 else 180
    dx = delta + 2*boundary
    if dx == 0:
        return [(a, (a[0], b[1]))]
    lat = a[1] + (boundary-a[0])/dx * (b[1]-a[1])
    return [(a, (boundary, lat)), ((-boundary, lat), b)]


def outlines(net):
    xmin, xmax, ymin, ymax = BOUNDS[net]
    for feature in json.loads(data.basemap(net).read_text())["features"]:
        geom = feature["geometry"]
        coords = geom["coordinates"]
        for polygon in ([coords] if geom["type"] == "Polygon" else coords):
            vertices = np.asarray(polygon[0])
            x, y = vertices.T
            if x.max() < xmin or x.min() > xmax or y.max() < ymin or y.min() > ymax:
                continue
            assert np.max(np.abs(np.diff(x))) <= 180
            yield vertices


def panel(ax, net, xy, edges, land, status):
    london = net == "london"
    for ring in land:
        ax.add_patch(Polygon(ring, facecolor="#F6F7F8", edgecolor="#D6DCDF", linewidth=.23, zorder=0))
    for code, color in ((1, OTHER), (2, LCC)):
        selected = edges[(status[edges] == code).all(axis=1)]
        lines = xy[selected] if london else [s for u,v in selected for s in segments(xy[u], xy[v])]
        ax.add_collection(LineCollection(lines, colors=color, linewidths=.72 if london else .22,
                          alpha=((.64,.80) if london else (.16,.17))[code-1],
                          zorder=1+code, rasterized=not london))
    for layer, (code, color) in enumerate(((1, OTHER), (0, REMOVED), (2, LCC)), 4):
        ax.scatter(*xy[status == code].T, s=10 if london else 5.1, facecolors=color if code else "none",
                   edgecolors="white" if code else color, linewidths=.16 if code else (.64 if london else .44),
                   alpha=1 if london or code == 2 else .78, zorder=layer)
    ax.set(xlim=BOUNDS[net][:2], ylim=BOUNDS[net][2:], xticks=[], yticks=[])
    ax.set_aspect(1/math.cos(math.radians(51.55)) if london else "equal", adjustable="box")
    ax.spines[:].set_visible(False)


def maps(out, net, saved, number):
    n, edges = data.topology(net)
    coords = rows(data.HERE/"transport/coordinates"/f"{net}.csv")
    assert [int(r["node"]) for r in coords] == list(range(n))
    xy = np.array([[float(r["longitude"]), float(r["latitude"])] for r in coords])
    land = list(outlines(net))
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    height, left, gap, h = 257, 6, 13, 89
    w = (WIDTH - 2*left - 2*gap) / 3

    for budget, num in (("0.10", number), ("0.05", number+6)):
        fig = plt.figure(figsize=(WIDTH/72, height/72))

        def text(x, y, label, **style):
            fig.text(x/WIDTH, y/height, label, va="center", fontsize=7, **style)

        for i, method in enumerate(METHODS):
            r = saved[net, budget, method]
            removed = list(map(int, r["removed"].split()))
            residual = graph.copy()
            residual.remove_nodes_from(removed)
            parts = sorted(nx.connected_components(residual), key=lambda c: (-len(c), min(c)))
            assert len(parts[0]) == int(r["LCC"]) and len(removed) == int(r["removal_count"])
            status = np.ones(n, dtype=np.uint8)
            status[removed] = 0
            status[sorted(parts[0])] = 2
            x, top = left+(i%3)*(w+gap), 244-(i//3)*120
            text(x, top+7, f"({chr(97+i)}) {method}")
            text(x+w, top+7, f"LCC = {len(parts[0]):,}", ha="right")
            slot = (x/WIDTH, (top-h)/height, w/WIDTH, h/height)
            panel(fig.add_axes(slot), net, xy, edges, land, status)
            fig.add_artist(Rectangle(slot[:2], *slot[2:], transform=fig.transFigure,
                                     facecolor="none", edgecolor="#DCE2E5", linewidth=.42, zorder=3))
            text(x, top-h-7, f"Removed: {len(removed):,}")
            text(x+w, top-h-7, f"Components: {len(parts):,}", ha="right")
        handles = [Line2D([], [], marker="o", ls="none", mfc=face, mec=edge, mew=.85, ms=4.7, label=label)
                   for face, edge, label in (("none", REMOVED, "Removed nodes"),
                                              (LCC, LCC, "Largest connected component"),
                                              (OTHER, OTHER, "Other retained nodes"))]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5,9/height), ncol=3, fontsize=7.9,
                   frameon=False, columnspacing=2.2, handletextpad=.38, handlelength=.9, borderaxespad=0)
        fig.savefig(out/f"figure_{num}.pdf", dpi=300, metadata={"CreationDate": None})
        plt.close(fig)


def draw():
    args = analysis_args(__doc__)
    style()
    records, stats, control = transport(args.input)
    saved = {(r["network"], r["budget_ratio"], r["method"]): r for r in records}
    out = new_output(TRANS, "figures", args.output)
    distribution(out, control)
    maps(out, "london", saved, 8)
    maps(out, "airport", saved, 9)
    comparison(out, stats, control)
    print(out)


if __name__ == "__main__":
    draw()
