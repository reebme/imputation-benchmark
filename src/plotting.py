"""Plotting helpers for autoregressive roots and imputation demonstrations."""

import cmath
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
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
                
        colormap = "Spectral"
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

        sf_name = f"{transform_name}_2D_Gaussian_imputations"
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
    or a real root (indicated by rangle and bangle equal 0)
    to the autocovariance over a series of lags.

    Parameters:
        rradius (float):
            The magnitude (radius) of the complex conjugate roots
            or of the real root.
        rangle (float) [radians]:
            The angle associated with the conjugate roots,
            if the root is real, this is 0.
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
    # For a real root: rangle is 0 or pi, and bangle must be 0
    if (rangle in [0, np.pi]) and (bangle != 0):
        raise ValueError("For a real root (rangle = 0 or pi), bangle must be 0.")

    # For a complex-conjugate root pair: rangle not in [0, pi], so bangle must be nonzero
    elif (rangle not in [0, np.pi]) and (bangle == 0):
        raise ValueError("For complex roots, bangle must be nonzero.")
    
    if rangle in [0, np.pi]:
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
