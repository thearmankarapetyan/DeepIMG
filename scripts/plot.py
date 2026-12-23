"""Render the PSNR comparison. Only this script requires Matplotlib."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from report import ROOT, TASKS, natural

ink, muted, rule = "#122e46", "#466075", "#dce5eb"
fig, axes = plt.subplots(1, 2, figsize=(12, 5.3), dpi=140, sharex=True)
fig.subplots_adjust(left=.213, right=.97, bottom=.12, top=.76, wspace=.13)
fig.text(.027, .91, "PSNR gap to the published result", color=ink, weight="bold", size=18)
fig.text(.027, .847, "DeepIMG minus paper, in dB   /   100 images per task", color=muted, size=11)
colors = {"DDiff": "#087c76", "DAPS": "#c74e21"}
handles = [Line2D([], [], marker="o", color=color, label=name, lw=0, ms=8)
           for name, color in colors.items()]
fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.977, .969), ncol=2,
           frameon=False, fontsize=11, handletextpad=.1, columnspacing=1)
scores = natural()
for ax, ds, title in zip(axes, ("ffhq", "imagenet"), ("FFHQ", "ImageNet")):
    ax.set_title(title, fontweight="bold", color=ink, loc="left", fontsize=13, pad=8)
    ax.set(xlim=(-7, 3.4), ylim=(7.5, -.5), xticks=[-6,-4,-2,0,2])
    ax.set_yticks(range(8), list(TASKS.values()) if ds == "ffhq" else [""] * 8)
    ax.tick_params(length=0, pad=9, labelcolor=muted, labelsize=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=rule, lw=.8)
    ax.axvline(0, color=muted, lw=1)
    for i, task in enumerate(TASKS):
        if i % 2 == 0:
            ax.axhspan(i-.5, i+.5, color="#f2f6f9", zorder=-1)
        for method, offset in [("DDiff", -.13), ("DAPS", .13)]:
            ref, actual = scores[method, ds, task]
            delta, y = actual[0]-ref[0], i+offset
            color = colors[method]
            ax.plot([0,delta], [y,y], color=color, lw=1.8)
            ax.scatter(delta, y, color=color, s=32, zorder=3)
            if abs(delta) > 1.5:
                ax.annotate(f"{delta:+.2f}", (delta,y), xytext=((7 if delta > 0 else -7),0), textcoords="offset points",
                            ha="left" if delta > 0 else "right", va="center", color=color, size=9, weight="bold")
fig.savefig(ROOT/"assets/psnr.png", facecolor="white")
