"""Custom Matplotlib palettes for imputation demonstrations."""

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import ListedColormap, LinearSegmentedColormap


def register_custom_colormaps():
    """Register the five custom palettes, replacing prior registrations."""
    #colors = ["gold", "darkorange", "slateblue", "rebeccapurple"]
    colors = ["#ffc400", "darkorange", "slateblue", "rebeccapurple"]
    cmap2 = LinearSegmentedColormap.from_list("OrPu", colors)
    colormaps.register(cmap2, force=True)   # force=True: re-running the cell won't error

    anchors = [
        (0.00, "#ffcf67"),   # managua's light orange-yellow
        (0.20, "#ec9a55"),   # orange
        (0.36, "#d06a86"),   # rose: bridges orange -> purple without going through brown
        (0.50, "#9b5cc4"),   # medium purple (the middle)
        (0.66, "#6d7fd6"),   # periwinkle
        (0.82, "#62b0e6"),   # sky blue
        (1.00, "#81e7ff"),   # managua's light cyan
    ]
    managua_purple = LinearSegmentedColormap.from_list("managua_purple", anchors)
    colormaps.register(managua_purple, force=True)

    t = np.linspace(0, 1, 257)
    rgb = colormaps["managua"](t)[:, :3]

    lift = 0.4
    weight = (lift * np.sin(np.pi * t) ** 2)[:, None]
    soft_rgb = rgb + weight * (1 - rgb)

    managua_soft = ListedColormap(soft_rgb, name="managua_soft")
    colormaps.register(managua_soft, force=True)

    anchors = [
        (0.00, "#f2c04e"),
        (0.20, "#e59346"),
        (0.36, "#d07a69"),
        (0.50, "#9a669c"),   # muted purple
        (0.66, "#8987bc"),   # blue-violet shoulder
        (0.82, "#548ebc"),
        (1.00, "#65cbce"),
    ]
    gold_aqua_sym = LinearSegmentedColormap.from_list("gold_aqua_sym", anchors)
    colormaps.register(gold_aqua_sym, force=True)

    anchors = [
        (0.000, "#e3c140"),   # deeper gold: L* 79 instead of 87
        (0.125, "#e3ab33"),
        (0.250, "#e2932c"),
        (0.375, "#d97f25"),   # orange, toned down to the purple side's intensity
        (0.500, "#b87567"),   # your muted middle, unchanged
        (0.625, "#8668bb"),
        (0.750, "#6f56c7"),
        (0.875, "#6b45b0"),
        (1.000, "#66339a"),   # same dark purple end
    ]
    OrPu2 = LinearSegmentedColormap.from_list("OrPu2", anchors)
    colormaps.register(OrPu2, force=True)
