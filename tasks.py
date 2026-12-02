"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    colors = ["#cfe3f3", "#d6efd6", "#fbd9c4"]
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5],
                   colors=colors, alpha=0.85)
    class_colors = ["#1f77b4", "#2ca02c", "#d62728"]
    for k, name in enumerate(["setosa", "versicolor", "virginica"]):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], s=26, color=class_colors[k],
                      edgecolor="black", linewidth=0.4, label=name, zorder=3)
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        ax.set_xlabel("petal length $x_3$ (cm)")
        ax.set_ylabel("petal width $x_4$ (cm)")
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
   


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    levels = np.linspace(0.0, 1.0, 11)
    for k, ax in enumerate(axes):
        cf = ax.contourf(xx, yy, probabilities[:, :, k], levels=levels,
                            cmap="viridis", vmin=0.0, vmax=1.0)
        ax.set_title("P(%s)" % class_names[k], fontsize=10)
        ax.set_xlabel("petal length $x_3$ (cm)")
        ax.set_ylabel("petal width $x_4$ (cm)")
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        cb = ax.figure.colorbar(cf, ax=ax, ticks=[0, 0.25, 0.5, 0.75, 1.0])
        cb.set_label("probability", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
   


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    class_colors = {1: "#2ca02c", 2: "#d62728"}
    names = {1: "versicolor", 2: "virginica"}
    for k in (1, 2):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], s=22, color=class_colors[k],
                      edgecolor="black", linewidth=0.3, label=names[k])
 
    w = model.coef_[0]
    b = model.intercept_[0]
    gx, gy = np.meshgrid(np.linspace(X[:, 0].min(), X[:, 0].max(), 40),
                           np.linspace(X[:, 1].min(), X[:, 1].max(), 40))
    gz = -(w[0] * gx + w[1] * gy + b) / w[2]
    zlo, zhi = X[:, 2].min() - 0.3, X[:, 2].max() + 0.3
    gz = np.where((gz < zlo) | (gz > zhi), np.nan, gz)
    ax.plot_surface(gx, gy, gz, alpha=0.35, color="#4c72b0", edgecolor="none")
    ax.set_xlabel("sepal width $x_2$ (cm)")
    ax.set_ylabel("petal length $x_3$ (cm)")
    ax.set_zlabel("petal width $x_4$ (cm)")
    ax.set_zlim(0.6, 2.9)
    ax.view_init(elev=18, azim=-60)
    ax.legend(loc="upper left", fontsize=8)
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
   


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    col = list(model.classes_).index(2)
 
    n = 10
    gx = np.linspace(X[:, 0].min(), X[:, 0].max(), n)
    gy = np.linspace(X[:, 1].min(), X[:, 1].max(), n)
    gz = np.linspace(X[:, 2].min(), X[:, 2].max(), n)
    GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
    probe = np.column_stack([GX.ravel(), GY.ravel(), GZ.ravel()])
    prob = model.predict_proba(probe)[:, col]

    sc = ax.scatter(probe[:, 0], probe[:, 1], probe[:, 2], c=prob,
                      cmap="viridis", vmin=0.0, vmax=1.0, s=10, alpha=0.75)
    cb = ax.figure.colorbar(sc, ax=ax, shrink=0.7, pad=0.1)
    cb.set_label("P(virginica)", fontsize=8)

    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y,
                 cmap=ListedColormap(["#2ca02c", "#d62728"]),
                 s=14, edgecolor="black", linewidth=0.2)
    ax.set_xlabel("sepal width $x_2$ (cm)")
    ax.set_ylabel("petal length $x_3$ (cm)")
    ax.set_zlabel("petal width $x_4$ (cm)")
    ax.view_init(elev=18, azim=-60)
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
   


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")
