import numpy as np
import matplotlib.pyplot as plt

def plot_templates(templates: np.ndarray, save_results: bool = False, show_figure: bool = True):
    """
    Plots a random selection of templates.
    templates: (N x T x C) array of templates
    save_results: whether to save the plot as PNG
    show_figure: whether to display the plot
    """
    fig = plt.figure(figsize=(10, 6))
    axs = fig.subplots(5, 4)
    np.random.seed(0)
    rand_units = np.sort(np.random.choice(templates.shape[0], size=20, replace=False))
    for ax, unit_idx in zip(axs.flatten(), rand_units):
        template = templates[unit_idx]
        mint = np.min(template)
        maxt = np.max(template)
        range_max = np.max([np.abs(mint), np.abs(maxt)])
        img = ax.imshow(template.T, cmap="seismic", alpha=0.5, aspect="auto", vmin=-range_max, vmax=range_max)
        ax.set_title(f"Unit {unit_idx}")
        fig.colorbar(img, ax=ax)
    plt.tight_layout()
    if save_results:
        plt.savefig("random_templates.png", dpi=300)
    if show_figure:
        plt.show()

def plot_traces(x: np.ndarray, fs: float, good_units: list[tuple[int, int]] = None, multi_units: list[tuple[int, int]] = None, peaks: list[tuple[int, int]] = None, save_results: bool = False, show_figure: bool = True):
    """
    Plots traces with optional overlays for good units, multi units, and detected peaks.
    x: (T x C) time x channels
    fs: sampling frequency in Hz
    good_units: list of (sample, channel) tuples for good units
    multi_units: list of (sample, channel) tuples for multi-unit activity
    peaks: list of (sample, channel) tuples for detected peaks
    save_results: whether to save the plot as PNG
    show_figure: whether to display the plot
    It helps if the data to plot is relatively small and traces are normalized using the scale_channels_mad function.
    """
    fig = plt.figure(figsize = (15, 10))
    ax = fig.add_subplot()
    ax.plot((x + np.arange(x.shape[0])[:,np.newaxis]).T, color="black", alpha=0.2)
    if good_units is not None:
        for ss, sc in good_units:
            ax.plot(ss, sc, color="green", marker="o", markersize=8, alpha=0.3)
    if multi_units is not None:
        for ss, sc in multi_units:
            ax.plot(ss, sc, color="red", marker="o", markersize=8, alpha=0.3)
    if peaks is not None:
        for ss, sc in peaks:
            ax.plot(ss, sc, color="blue", marker="o", markersize=8, alpha=0.3)
    if save_results:
        plt.savefig("spike_detection_results.png", dpi=300)
    if show_figure:
        plt.show()

def plot_spatial_localization(events: list[tuple[int, int, float]], locations: list[np.ndarray], geometry: np.ndarray, save_results: bool = False, show_figure: bool = True):
    """
    Plots spatial localization of events.
    events: list of spatial locations (C x D) arrays
    geometry: (C x D) array (e.g., x,y in spatial units)
    save_results: whether to save the plot as PNG
    show_figure: whether to display the plot
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(geometry[:, 0], geometry[:, 1], c='lightgray', marker="s", label='Channels')
    colors = plt.cm.rainbow(np.linspace(0, 1, len(geometry)))
    # Organize events by main channel for coloring
    locs = [[] for _ in range(len(geometry))]
    for event, loc in zip(events, locations):
        if loc is not None:
            locs[event[1]].append(loc)
    for ch, loc_list in enumerate(locs):
        if loc_list:
            loc_array = np.array(loc_list)
            ax.scatter(loc_array[:, 0], loc_array[:, 1], color=colors[ch], alpha=0.6, label=f'Events Ch {ch}')
    ax.set_aspect('equal', 'box')
    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    ax.set_title('Spatial Localization of Events')
    if save_results:
        plt.savefig("spatial_localization.png", dpi=300)
    if show_figure:
        plt.show()