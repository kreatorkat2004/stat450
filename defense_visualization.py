"""
Single Visualization: Defensive Context for Three Elite Shooters

Creates one simple violin plot showing defensive pressure distributions.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Configuration - match academic plot style
plt.rcParams.update({
    'figure.dpi': 150,
    'font.size': 9,
    'font.family': 'sans-serif',
    'axes.linewidth': 0.8,
})

# Paths
DATA_DIR = Path("/Users/aaronwu/Desktop/RiceUniversity/stat450/data")
OUTPUT_DIR = Path("/Users/aaronwu/Desktop/RiceUniversity/stat450/visualizations")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Player configuration - exact colors from slides
PLAYERS = {
    "Stephen Curry": {
        "file": DATA_DIR / "stephen_curry_defender_distances.csv",
        "color": "#345697",
        "ellipse_size": "Largest",
        "short_name": "Stephen Curry"
    },
    "Kobe Bryant": {
        "file": DATA_DIR / "kobe_bryant_defender_distances.csv",
        "color": "#fdbc32",
        "ellipse_size": "Medium",
        "short_name": "Kobe Bryant"
    },
    "James Harden": {
        "file": DATA_DIR / "james_harden_defender_distances.csv",
        "color": "#d22451",
        "ellipse_size": "Tightest",
        "short_name": "James Harden"
    },
}


def load_data():
    """Load defender distance data for all players."""
    data = {}
    for player_name, config in PLAYERS.items():
        df = pd.read_csv(config["file"])
        df = df[df['CLOSEST_DEFENDER_DIST'].notna()]
        data[player_name] = df['CLOSEST_DEFENDER_DIST'].values
    return data


def create_defense_visualization():
    """Create 1D boxplot with individual points."""

    # Load data
    data = load_data()

    # Clip data at 15 ft (anything larger becomes 15)
    data_clipped = {}
    for player_name, defender_dist in data.items():
        data_clipped[player_name] = np.clip(defender_dist, 0, 15)

    # Create figure with white background
    fig, ax = plt.subplots(figsize=(10, 6), facecolor='white')
    ax.set_facecolor('white')

    # Calculate summary stats
    stats = {}
    for player_name in PLAYERS.keys():
        defender_dist = data_clipped[player_name]
        stats[player_name] = {
            'mean': defender_dist.mean(),
            'median': np.median(defender_dist),
            'std': defender_dist.std(),
        }

    # Order: Curry, Harden, Kobe (to match your other plots)
    plot_order = ["Stephen Curry", "James Harden", "Kobe Bryant"]

    # Create boxplot
    positions = [0, 1, 2]
    boxplot_data = [data_clipped[player] for player in plot_order]

    bp = ax.boxplot(boxplot_data, positions=positions, widths=0.5,
                    patch_artist=True,
                    boxprops=dict(linewidth=1.5),
                    medianprops=dict(color='black', linewidth=1),  # Thinner median line
                    whiskerprops=dict(linewidth=1.5),
                    capprops=dict(linewidth=1.5),
                    showfliers=False)  # Don't show outliers, we'll plot all points

    # Color the boxes with semi-transparent fills
    for i, (box, player_name) in enumerate(zip(bp['boxes'], plot_order)):
        box.set_facecolor(PLAYERS[player_name]['color'])
        box.set_alpha(0.3)
        box.set_edgecolor('black')

    # Add individual data points as dots (only those below 15 ft)
    # Color by make/miss: green = made, red = missed
    for i, player_name in enumerate(plot_order):
        # Load the full CSV to get SHOT_MADE_FLAG
        df = pd.read_csv(PLAYERS[player_name]['file'])
        df = df[df['CLOSEST_DEFENDER_DIST'].notna()]

        defender_dist_original = df['CLOSEST_DEFENDER_DIST'].values
        shot_made = df['SHOT_MADE_FLAG'].values

        # Only show points <= 15 ft (remove outliers)
        mask = defender_dist_original <= 15
        defender_dist_to_plot = defender_dist_original[mask]
        shot_made_to_plot = shot_made[mask]

        # Add jitter to x-position for visibility
        np.random.seed(42)  # Reproducible jitter
        jitter = np.random.normal(0, 0.04, size=len(defender_dist_to_plot))
        x_positions = np.full(len(defender_dist_to_plot), i) + jitter

        # Split into makes and misses
        makes_mask = shot_made_to_plot == 1
        misses_mask = shot_made_to_plot == 0

        # Plot makes in green
        ax.scatter(x_positions[makes_mask], defender_dist_to_plot[makes_mask],
                  color='green', alpha=0.5, s=15, zorder=2, edgecolors='none',
                  label='Made' if i == 0 else '')

        # Plot misses in red
        ax.scatter(x_positions[misses_mask], defender_dist_to_plot[misses_mask],
                  color='red', alpha=0.5, s=15, zorder=2, edgecolors='none',
                  label='Missed' if i == 0 else '')

    # Styling to match cov_eli.png
    ax.set_xticks(positions)
    ax.set_xticklabels([PLAYERS[p]['short_name'] for p in plot_order], fontsize=10)
    ax.set_ylabel('Closest Defender Distance (ft)', fontsize=11)
    ax.set_title('Defender Distance Distributions', fontsize=12)

    # Minimal grid visible through transparent boxes
    ax.grid(axis='y', alpha=0.25, linestyle='-', linewidth=0.5, color='gray')
    ax.set_axisbelow(True)  # Grid behind boxes

    # Keep all spines for professional look
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    ax.set_ylim(0, 16)  # Range 0-16 ft (15 ft cutoff + 1 ft buffer)

    # Add legend with colors from cov_eli.png
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=PLAYERS[p]['color'], alpha=0.5,
                            edgecolor='black', linewidth=1,
                            label=PLAYERS[p]['short_name'])
                      for p in plot_order]
    ax.legend(handles=legend_elements, loc='upper right', frameon=True,
             fancybox=False, fontsize=9, edgecolor='black', framealpha=1)

    plt.tight_layout()

    # Save
    plt.savefig(OUTPUT_DIR / 'defense_context_single.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("\nVisualization saved to:")
    print(f"  {OUTPUT_DIR / 'defense_context_single.png'}")
    print("\nPlayer Summary:")
    for player_name in plot_order:
        mean_def = stats[player_name]['mean']
        ellipse = PLAYERS[player_name]['ellipse_size']
        print(f"  {PLAYERS[player_name]['short_name']}: {mean_def:.2f} ft avg (ellipse: {ellipse})")


if __name__ == "__main__":
    create_defense_visualization()
