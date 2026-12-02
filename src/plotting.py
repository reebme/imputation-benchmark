"""Plotting helpers for autoregressive roots and imputation demonstrations."""

import cmath
from typing import Literal, Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.font_manager import FontProperties


def pretty_2D_scatter(ax, x, y, alpha=0.5):
    ax.scatter(
        x, y,
        s=5,
        alpha=alpha
    )

    ax.spines[['top', 'right']].set_visible(False)

    '''
    grey = '0.7'
    # Axis lines
    for spine in ax.spines.values():
        spine.set_color(grey)

    # Tick marks and tick labels
    ax.tick_params(axis="both", colors=grey)
    '''
    return ax


def plot_vectors(ax, vectors, colors, mu_X):
    if vectors.shape[1] > len(colors):
        raise ValueError("Not enough colors to draw vectors")

    for j in range(vectors.shape[1]):
        # ax.scatter(*eigvec_Sigma_X[:, j], c="orange")
        ax.quiver(
            *mu_X,
            *vectors[:, j],
            angles="xy",
            scale_units="xy",
            scale=1,
            color=colors[j],
            width=0.003,
            headlength=7,
            headwidth=5
        )
    return ax


def align_vector_directions(us, vs):
    """
    Aligns the direction of vs with us.
    It is assumed vectors are in columns
    """
    dot_prods = np.sum(us * vs, axis=0)
    signs = np.where(dot_prods > 0, 1, -1)

    return vs * signs


def plot_transformed_imputations(
    base: dict,
    transformed: dict,
    missingness_mask: np.ndarray,
    ds_names: dict,
    transform_name: str,
    fig_name: str,
    plot_folder,
    color_scheme: Optional[str] = "highlight",
):
    ### input checks ###
    
    if len(base) != len(transformed) or len(base) != len(ds_names):
        raise ValueError("There has to be equal number of datasets is each dictionary.")
    if set(base.keys()) != set(transformed.keys()):
        raise ValueError(
            "Keys between input dictionaries do not match.\n"
            f"No transformation dictionary:\n{base.keys()}\n"
            f"Transformed dictionary:\n{transformed.keys()}"
        )
    if set(base.keys()) != set(ds_names.keys()):
        raise ValueError(
            "Keys between input dictionaries do not match.\n"
            f"No transformation dictionary:\n{base.keys()}\n"
            f"Dataset names dictionary:\n{ds_names.keys()}"
        )
    if "truth" not in base.keys():
        raise ValueError("One of the keys has to be `truth`.")
    
    missing_cols_idx = np.flatnonzero(missingness_mask.any(axis=0))
    if missing_cols_idx.size != 1:
        raise ValueError("This 2D demonstration assumes one column with missingness.")
    
    if None in ds_names.values():
        raise ValueError("There cannot be None in the names of the datasets.")
    if transform_name is None:
        raise ValueError("The name of transformation cannot be None.")

    if color_scheme not in {"highlight", "true_value"}:
        raise ValueError(f"color_scheme {color_scheme} not allowed. Choose from (highlight, true_value).")

    ### figure and plots config ###

    RC_CONTEXT = {
        "axes.edgecolor": "grey",
        "xtick.bottom": False,
        "xtick.labelbottom": False,
        "ytick.left": False,
        "ytick.labelleft": False,
        "lines.markersize": 2,
        "figure.titlesize": 20,
        "axes.titlesize": 15,
        "axes.labelsize": 15,
        "text.latex.preamble": r"\usepackage{amsmath}",
    }

    with plt.rc_context(RC_CONTEXT):
        no_plot_rows = len(base)
        no_cols = 2

        info_panel_height = 1.3 # [inch]
        side = 4 # size of the side of the plot [inch]
        margin = 1
        
        fig_width = no_cols * side + 1.5*margin
        fig_height = (
            info_panel_height 
            + len(base) * side 
            + margin * no_plot_rows
        )
        
        fig, axs = plt.subplots(
            no_plot_rows + 1, 
            no_cols,
            figsize=(fig_width, fig_height),
            layout="constrained",
            height_ratios=[info_panel_height / side] + [1] * no_plot_rows
        )
    
        ### info panel ###
        
        axs[0, 0].set_axis_off()
        axs[0, 1].set_axis_off()
        # axs[0, 2].set_axis_off()

        # complete data
        true_data = base["truth"]
        no_data_points = true_data.shape[0]

        # missingness info
        missing_rows_mask = missingness_mask.any(axis=1)
        no_missing_rows = missing_rows_mask.sum()
        # percentage of missing rows
        row_missingness = no_missing_rows/no_data_points

        # the information string
        info = (
            f"{no_data_points} data points\n"
            f"{no_missing_rows} rows missing ({100*row_missingness:n}%).\n"
            f"MCAR missingness in column {missing_cols_idx.item()}."
        )

        axs[0, 0].text(
            0.5, 0.5,
            # the displayed string
            info,
            # use axes coordinate system
            transform=axs[0,0].transAxes,
            # aligned by the center of the text
            ha="center", va="center",
            fontsize=16
        )

        # the legend
                
        colormap = "OrPu"
        # colormap = "coolwarm"
        # colormap = "twilight_shifted"
        # colormap = "terrain"
        # colormap = "gnuplot2"
        
        if color_scheme == "highlight":
            legend_handles = [
                #Line2D([], [], marker="o", linestyle="none", color="darkblue",
                #       label="Data with no imputation"),
                Line2D([], [], marker="o", linestyle="none", color="grey",
                       label="Complete rows"),
                Line2D([], [], marker="o", linestyle="none", color="darkorange",
                       label="Rows with missingness"),
            ]
            axs[0, 1].legend(
                handles=legend_handles,
                markerscale=3,
                #bbox_to_anchor=(0.5, 0.5),
                loc="center",
                frameon=False,
                prop=FontProperties(size=16),
            )

        elif color_scheme == "true_value":
            handles = [
                #Line2D([], [], marker="o", linestyle="none", color=grey_bg,
                #       label="Complete rows"),
                Line2D([], [], marker="o", linestyle="none", color="none",
                       markerfacecolor=plt.get_cmap(colormap)(0.6),
                       markeredgecolor="none",
                       label=f"Points coloured by true value\nof coordinate {missing_cols_idx.item()} (before deletion)."),
            ]
            axs[0, 1].legend(handles=handles, loc="upper center", frameon=False,
                             fontsize=11, markerscale=3)
            
            cax = axs[0, 1].inset_axes([0.1, 0.5, 0.8, 0.12])
            norm = plt.Normalize(true_data[:, missing_cols_idx].min(), true_data[:, missing_cols_idx].max())
            cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=colormap), cax=cax,
                                orientation="horizontal")
            cbar.set_label(f"true value of coordinate {missing_cols_idx.item()} "
                           "(before deletion)", fontsize=10)
            cbar.ax.tick_params(bottom=True, labelbottom=True, labelsize=9)
    
        ### plots ###

        # nested helper function
        def draw(ax, data, transformed_data, reference, color_scheme):
            """
            Draws a row for an imputation.
            
            reference is either missing rows mask for color_scheme == highlight
            or coloring reference values from complete data for color_scheme == true_values
            """
            if color_scheme == "highlight":
                ax[0].scatter(*data[~reference].T, color="lightgrey")
                ax[0].scatter(*data[reference].T, color="darkorange")
    
                ax[1].scatter(*transformed_data[~reference].T, color="lightgrey")
                ax[1].scatter(*transformed_data[reference].T, color="darkorange")

            if color_scheme == "true_value":                
                ax[0].scatter(*data.T, c=reference, cmap=colormap, norm=norm)
                ax[1].scatter(*transformed_data.T, c=reference, cmap=colormap, norm=norm)

        # set column titles
        axs[1, 0].set_title("no transformation")
        axs[1, 1].set_title(transform_name)

        # choose reference based on color scheme
        if color_scheme == "highlight":
            reference = missing_rows_mask
        elif color_scheme == "true_value":
            reference = true_data[:, missing_cols_idx]

        # draw scatter plots
        for row, (imp, ds) in enumerate(base.items()):
            # set row title
            axs[row + 1, 0].set_ylabel(ds_names[imp])

            # draw scatter plot using the helper function
            draw(axs[row + 1], ds, transformed[imp], reference, color_scheme)

        # make the scaterplot subplots square
        for ax in axs[1:].flatten():
            ax.set_box_aspect(1)

        fig.suptitle(fig_name)

        sf_name = f"{transform_name}_2D_Gaussian_imputations_{color_scheme}_"
        sf_name_svg = sf_name + ".svg"
        fig.savefig(plot_folder / sf_name_svg)
        sf_name_png = sf_name + ".png"
        fig.savefig(plot_folder / sf_name_png, dpi=300)
        
        plt.show()


def plot_roots_with_unit_circle(roots, f_name):
    """
    Plot the roots on the complex plane with a unit circle reference.

    Parameters:
        roots (array-like): An array (or list) of complex numbers representing the roots.
    """
    # Ensure roots is a NumPy array
    roots = np.array(roots)

    # Create a new figure and axis
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # Plot the unit circle
    unit_circle = plt.Circle((0, 0), 1, color='r', fill=False, linestyle='--')
    ax.add_artist(unit_circle)
    
    # Plot the roots as blue crosses
    ax.scatter(roots.real, roots.imag, color='b', marker='.')

    for r in roots:
        ax.plot([0, r.real], [0, r.imag], color='blue', linestyle=':', linewidth=1)
    
    # Draw x and y axes through the origin
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axvline(0, color='black', linewidth=0.5)
    
    # Set labels and title
    ax.set_xlabel('Real')
    ax.set_ylabel('Imaginary')

    root_str = "\n".join([str(np.round(r, 4)) for r in roots])
    magnitudes = ", ".join([str(np.round(r, 4)) for r in np.abs(roots)])
    title = "\n".join(["Roots:", root_str, "Magnitudes of roots:", magnitudes])
    ax.set_title(title)
    
    # Determine axis limits: use the maximum of 1 and the absolute value of any root
    max_val = max(1, np.max(np.abs(roots)))
    margin = 0.5
    ax.set_xlim([-max_val - margin, max_val + margin])
    ax.set_ylim([-max_val - margin, max_val + margin])
    
    # Ensure the plot has equal aspect ratio
    ax.set_aspect('equal', adjustable='datalim')
    
    # Add a grid and legend
    ax.grid(True, linestyle='--', alpha=0.5)
    
    plt.savefig(f_name, bbox_inches='tight')
    plt.show()


def plot_contribution_from_roots(rradius, rangle, bradius, bangle, lags, f_name):
    """
    Plots the contribution of a pair of complex conjugate roots
    or a real root (indicated by rangle equal to a multiple of pi)
    to the autocovariance over a series of lags.

    Parameters:
        rradius (float):
            The magnitude (radius) of the complex conjugate roots
            or of the real root.
        rangle (float) [radians]:
            The angle associated with the conjugate roots,
            if the root is real, this is 0 or +/-pi.
        bradius (float):
            The radius of the coefficient in the solution
            to a difference Yule-Walker equation associated with the root(s).
        bangle (float):
            The angle of the coefficient in the solution
            to a difference Yule-Walker equation associated with the root(s).
        lags (int):
            The number of discrete time steps (lags)
            over which to calculate and display the contribution.
        fname (string):
            Name of the file to save the plot in.
    """
    # Real roots have real coefficients, allowing either sign and rounding error.
    is_real_root = np.isclose(np.sin(rangle), 0, atol=1e-12)
    if is_real_root and not np.isclose(np.sin(bangle), 0, atol=1e-12):
        raise ValueError("For a real root, the coefficient must be real (bangle = 0 or +/-pi).")
    
    if is_real_root:
        ampl_scaling = 1
        roots_str = " ".join([str(np.round(cmath.rect(rradius, rangle), 3))])
    else:
        ampl_scaling = 2
        roots_str = " ".join([str(np.round(cmath.rect(rradius, rangle), 3)), 
                                str(np.round(cmath.rect(rradius, -rangle), 3))])
   
    plt.figure(figsize = (10,7))

    y_str = (
        f"f(x) = "
        f"{ampl_scaling} * "
        f"{np.round(np.abs(bradius), 3)} * "
        f"{np.round(rradius, 3)}^x * "
        f"cos({np.round(rangle, 3)}* x + {np.round(bangle, 3)})"
    )

 
    x_axis = np.arange(0, lags)
    y = ampl_scaling * bradius * np.pow(rradius, x_axis) * np.cos(rangle*x_axis + bangle)
    plt.scatter(x_axis, y)

    for i in range(len(x_axis)):
        ymin_pt = np.min([0, y[i]])
        ymax_pt = np.max([0, y[i]])
        plt.vlines(x = x_axis[i], ymin = ymin_pt, ymax = ymax_pt, linewidth = 2)

    x_axis = np.arange(0, lags, 0.05)
    y = ampl_scaling * bradius * np.pow(rradius, x_axis) * np.cos(rangle*x_axis + bangle)
    plt.fill_between(x_axis, y, color = 'orange', alpha = 0.3)
    #plt.plot(x_axis, y, color = "orange")
    
    plt.axhline(y = 0, c = 'black')
    plt.axvline(x = 0, c = 'black')
    plt.grid(True)

    rc = " ".join(["Contribution of the root(s)", roots_str, "to the autocovariance"])
    title = "\n".join([rc, y_str])
    plt.title(title)

    plt.savefig(f_name, bbox_inches='tight')

    plt.show()


def scatter_2D_datasets(
    datasets,
    titles = None,
    colorscheme: Literal["highlight", "smooth"] | None = None,
    row_set = None, # for highlight
    reference_ds = None, # the reference dataset name for smooth
    reference_col = None, # the reference column for smooth
    color_map = "Spectral",
    plot_folder = None,
):
    if colorscheme == "highlight" and (row_set is None or len(row_set) == 0):
        raise ValueError("For `highlight` colorscheme, non empty row_set must be provided.")

    if colorscheme == "smooth" and reference_ds is None:
        raise ValueError("Empty reference dataset provided for `smooth` colorscheme.")

    if colorscheme == "smooth" and reference_ds not in set(datasets.keys()):
        raise ValueError(f"Invalid reference dataset name provided: {reference_ds}")

    if colorscheme == "smooth" and (reference_col is None or reference_col not in [0, 1]):
        raise ValueError(f"Invalid reference column provided: {reference_col}")
    
    if len(datasets) != len(titles):
        raise ValueError(f"{len(titles)} given for {len(datasets)} datasets.")

    if set(datasets.keys()) != set(titles.keys()):
        raise ValueError("The keys of titles do not match the keys of datasets.")

    if titles is None:
        titles = {name: name for name in datasets}
    
    # panels configuration
    
    no_datasets = len(datasets)
    if no_datasets <= 3:
        no_plot_rows = 1
        no_plot_cols = no_datasets
    elif no_datasets == 4:
        no_plot_rows = 2
        no_plot_cols = 2
    else:
        no_plot_rows = int(np.ceil(no_datasets / 3))
        no_plot_cols = 3

    # figure size
    panel_side = 5
    header_height = 1
    
    fig_width = no_plot_cols * panel_side
    fig_height = no_plot_rows * panel_side + header_height

    RC_CONTEXT = {
        "lines.markersize": 3,
        "axes.edgecolor": "grey",
        "xtick.color": "grey",
        "ytick.color": "grey",
        "font.size": 20,
        "axes.titlesize": 22,
    }

    with plt.rc_context(RC_CONTEXT):
        fig = plt.figure(
            figsize=(fig_width, fig_height),
            layout="constrained",
            # facecolor="lightgrey"
        )
        # 2 rows, 1 column
        outer = fig.add_gridspec(
            2, 1,
            hspace=0,
            height_ratios=[header_height, fig_height - header_height]
        )

        top = fig.add_subfigure(outer[0, 0])
        bottom = fig.add_subfigure(outer[1, 0])
        
        gs = bottom.add_gridspec(no_plot_rows, no_plot_cols, wspace=0, hspace=0)
        axs = gs.subplots(sharex=True, sharey=True, squeeze=False)
    
        # make unnecesary plots invisible
        if no_datasets > 1:
            no_inv = no_plot_rows * no_plot_cols - no_datasets
            for ax in axs.flatten()[::-1][:no_inv]:
                ax.set_visible(False)
        
        if colorscheme == "smooth":
            '''
            if row_set is not None:
                ref_col = datasets[reference_ds][row_set, reference_col]
            else:
                ref_col = datasets[reference_ds][:, reference_col]
            ref_min = np.quantile(ref_col, 0.02)
            ref_max = np.quantile(ref_col, 0.98)
            norm = plt.Normalize(ref_min, ref_max)
            '''
            ref_col = datasets[reference_ds][:, reference_col]
            ref_min = np.quantile(ref_col, 0.02)
            ref_max = np.quantile(ref_col, 0.98)
            norm = plt.Normalize(ref_min, ref_max)
            if row_set is not None:
                ref_col = datasets[reference_ds][row_set, reference_col]

        def cs_scatter_ds(ax, ds, colorscheme, row_set, color_map):
            if row_set is not None:
                row_mask = np.zeros(ds.shape[0], dtype=bool)
                row_mask[row_set] = True
            else:
                row_mask = None
            if colorscheme == "highlight":
                ax.scatter(*ds[~row_mask].T, color="lightgrey", label = "Observed rows")
                ax.scatter(*ds[row_mask].T, color="darkorange", label = "Rows with a missing coordinate")
            elif colorscheme == "smooth":
                if row_mask is not None:
                    ax.scatter(*ds[~row_mask].T, color="lightgrey", alpha=0.4)
                    ax.scatter(*ds[row_mask].T, cmap=color_map, c=ref_col, norm=norm)
                else:
                    ax.scatter(*ds.T, cmap=color_map, c=ref_col, norm=norm)
            elif colorscheme is None:
                ax.scatter(*ds.T, color="lightgrey", alpha=0.5)
                
        for ax, (name, ds) in zip(axs.flatten(), datasets.items()):
            cs_scatter_ds(ax, ds, colorscheme, row_set, color_map)
            
            ax.set_title(titles[name])

            ax_labels = [r"$X_1$", r"$X_2$"]
                
            ax.set_xlabel(ax_labels[0])
            ax.set_ylabel(ax_labels[1])
            # keep only the edge labels
            ax.label_outer()
    
            # make the subplots square
            # ax.set_box_aspect(1)
        
        if colorscheme == "highlight":
            handles, labels = axs[0, 0].get_legend_handles_labels()
            top.legend(handles, labels, loc="center", ncols=2, frameon=False)
        elif colorscheme == "smooth":
            sm = plt.cm.ScalarMappable(norm=norm, cmap=color_map)
            # [left, bottom, width, height], as fractions of the top subfigure
            bar_ax = top.add_axes([0.1, 0.60, 0.4, 0.15])
            cbar = top.colorbar(sm, cax=bar_ax, location="bottom")
            cbar.ax.text(
                1.05, 0.5,
                rf"true $X_{{{reference_col + 1}}}$",
                transform=cbar.ax.transAxes,
                ha="left", va="center",
            )

        # fit figure size so each axes is panel_side x panel_side inches
        for _ in range(2):
            fig.draw_without_rendering()
            bb = axs[0, 0].get_window_extent()
            w_ax, h_ax = bb.width / fig.dpi, bb.height / fig.dpi
            W, H = fig.get_size_inches()
            W_new = no_plot_cols * panel_side + (W - no_plot_cols * w_ax)
            H_new = no_plot_rows * panel_side + (H - no_plot_rows * h_ax)
            outer.set_height_ratios([header_height, H_new - header_height])
            fig.set_size_inches(W_new, H_new)
            
        if plot_folder is not None:
            fname = (
                f"datasets_{colorscheme}"
                if colorscheme is not None 
                else "datasets"
            )
            if colorscheme == "smooth":
                fname += f"_{color_map}"
                if row_set is not None:
                    fname += "_imputed_rows"
            fig.savefig(plot_folder / (fname + ".png"), dpi=200, bbox_inches="tight")
    
        return fig, axs


def plot_with_curves_errorbars(
    ax,
    data,
    data_col,
    legend_handles=None,
    offset=0.005,
    x_label=None,
    y_label=None,
    curves=None,
    **curve_kwargs
):
    markers = ["o", "^", "s"]
    imp_markers = dict(zip(data_col, markers))

    cm = "managua"
    cm_points=np.linspace(0.25, 0.75, len(data_col))
    colors = colormaps[cm](cm_points)
    imp_colors = dict(zip(data_col, colors))

    up = int(np.ceil(len(data_col)/3))
    offsets = [[-i*offset, i*offset]  if i > 0 else [0] for i in range(up + 1)]
    offsets = [item for in_list in offsets for item in in_list]
    imp_offsets = dict(zip(data_col, offsets))

    # curve x axis
    x_min = data.index.min()
    x_max = data.index.max()
    x_axis = np.linspace(x_min, x_max, 300)
    x_axis_name = data.index.name
    
    for col in data_col:
        plot_data = data[col]
        data_mean = plot_data["mean"]
        ax.errorbar(
            data.index + imp_offsets[col],
            data_mean,
            yerr=[data_mean - plot_data["q05"], plot_data["q95"] - data_mean],
            fmt=imp_markers[col],
            label=legend_handles[col] if legend_handles is not None else None,
            color=imp_colors[col],
            markersize=4,
            elinewidth=0.5
        )
        if curves is not None:
            curve = curves[col]
            y_curve = [curve(**{x_axis_name: x}, **curve_kwargs) for x in x_axis]
            ax.plot(
                x_axis,
                y_curve,
                color=imp_colors[col],
                ls="--",
                lw=0.8,
                #alpha=0.8
            )

    n_ticks = len(data.index)
    if n_ticks >= 20:
        step = 4
    elif n_ticks >= 15:
        step = 3
    elif n_ticks >= 10:
        step=2
    else:
        step=1
    ax.set_xticks(data.index[::step])

    if x_label is not None:
        ax.set_xlabel(x_label)
    if y_label is not None:
        ax.set_ylabel(y_label)
    
    if legend_handles is not None:
        ax.legend(
            frameon=False,
            #loc="lower left"
        )
    
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", color="0.9", linewidth=0.4)


    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
