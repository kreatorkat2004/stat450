"""
Ellipse Region Analysis: Defender Distance by Release Consistency

Computes 3D Mahalanobis distances to classify shots into ellipse regions
(50%, 50-90%, >90%) and analyzes defensive pressure patterns.

Key hypothesis: Shots within the 50% ellipse (typical execution) face
different defensive pressure than shots outside the typical range.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import chi2, f_oneway, kruskal
from scipy import stats

# Configuration
plt.rcParams.update({
    'figure.dpi': 150,
    'font.size': 9,
    'font.family': 'sans-serif',
    'axes.linewidth': 0.8,
})

# Paths
DATA_DIR = Path("/Users/aaronwu/Desktop/stat450/data")
OUTPUT_DIR = Path("/Users/aaronwu/Desktop/stat450/Final_OSA_Slides/visualizations")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Player configuration - exact colors from slides
PLAYERS = {
    "Stephen Curry": {
        "file": DATA_DIR / "stephen_curry_defender_distances.csv",
        "color": "#ffc300",  # Gold/Yellow
        "short_name": "Stephen Curry"
    },
    "Kobe Bryant": {
        "file": DATA_DIR / "kobe_bryant_defender_distances.csv",
        "color": "#743f99",  # Purple
        "short_name": "Kobe Bryant"
    },
    "James Harden": {
        "file": DATA_DIR / "james_harden_defender_distances.csv",
        "color": "#e4004c",  # Red/Pink
        "short_name": "James Harden"
    },
}

# Release features (3D space)
R_LABELS = ["RELEASE_ANGLE", "RELEASE_SPEED", "SHOT_HEIGHT"]

# Chi-squared quantiles for ellipse regions (df=3)
CHI2_50 = chi2.ppf(0.50, df=3)  # ~1.39
CHI2_90 = chi2.ppf(0.90, df=3)  # ~6.25


class PlayerReleaseModel:
    """Distance-adjusted multivariate normal model for release distribution."""

    def __init__(self, name):
        self.name = name
        self.B = None          # (3, 2) coefficient matrix [intercept, distance_slope]
        self.Sigma = None      # (3, 3) residual covariance
        self.n = 0
        self.X = None          # design matrix
        self.R = None          # response matrix
        self.residuals = None
        self.d = None          # distances

    def fit(self, distances, release_matrix):
        """Fit distance-adjusted MVN model."""
        n = len(distances)
        self.n = n
        self.d = distances.copy()
        self.R = release_matrix.copy()

        # Design matrix: [1, d]
        self.X = np.column_stack([np.ones(n), distances])
        q = self.X.shape[1]

        # OLS: B_hat = (X'X)^{-1} X'R
        B_hat = np.linalg.lstsq(self.X, self.R, rcond=None)[0]
        self.B = B_hat.T  # (3, q)

        # Residuals and covariance
        R_hat = self.X @ B_hat
        self.residuals = self.R - R_hat
        self.Sigma = (self.residuals.T @ self.residuals) / (n - q)

        return self

    def predict_mean(self, distances):
        """Predicted mean release vector for given distances."""
        X_new = np.column_stack([np.ones(len(distances)), distances])
        return (self.B @ X_new.T).T

    def mahalanobis_squared(self, release_vectors, distances):
        """
        Compute squared Mahalanobis distance for shots.
        d² = (R - μ)ᵀ Σ⁻¹ (R - μ)
        """
        means = self.predict_mean(distances)
        deviations = release_vectors - means
        Sigma_inv = np.linalg.inv(self.Sigma)

        # Vectorized computation
        md2 = np.array([dev @ Sigma_inv @ dev for dev in deviations])
        return md2

    def summary(self):
        """Print model summary."""
        print(f"\n{'='*60}")
        print(f"Player: {self.name}")
        print(f"{'='*60}")
        print(f"Shots: {self.n}")

        print(f"\nCoefficient matrix B_i (3 × 2):")
        print(f"  {'':20s} {'Intercept':>12s} {'Distance':>12s}")
        labels = ["Release Angle", "Release Speed", "Release Height"]
        for k, label in enumerate(labels):
            print(f"  {label:20s} {self.B[k, 0]:>12.4f} {self.B[k, 1]:>12.4f}")

        print(f"\nResidual covariance Σ_i:")
        sds = np.sqrt(np.diag(self.Sigma))
        print(f"  σ(angle) = {sds[0]:.3f}°")
        print(f"  σ(speed) = {sds[1]:.3f} ft/s")
        print(f"  σ(height) = {sds[2]:.3f} ft")
        print(f"  det(Σ) = {np.linalg.det(self.Sigma):.3f}")
        print(f"  tr(Σ) = {np.trace(self.Sigma):.3f}")


def load_and_fit_models():
    """Load data and fit MVN models for all players."""
    models = {}
    data_frames = {}

    for player_name, config in PLAYERS.items():
        df = pd.read_csv(config["file"])

        # Filter valid data
        df = df[df['CLOSEST_DEFENDER_DIST'].notna()]
        for col in R_LABELS:
            df = df[df[col].notna()]

        # Extract data
        distances = df['SHOT_DISTANCE'].values
        release_matrix = df[R_LABELS].values

        # Fit model
        model = PlayerReleaseModel(player_name)
        model.fit(distances, release_matrix)
        model.summary()

        models[player_name] = model
        data_frames[player_name] = df

    return models, data_frames


def classify_shots(models, data_frames):
    """Classify shots into ellipse regions based on Mahalanobis distance."""

    print(f"\n{'='*60}")
    print("ELLIPSE REGION CLASSIFICATION")
    print(f"{'='*60}")
    print(f"50% ellipse: d² ≤ {CHI2_50:.3f}")
    print(f"50-90% range: {CHI2_50:.3f} < d² ≤ {CHI2_90:.3f}")
    print(f">90% (outliers): d² > {CHI2_90:.3f}")

    for player_name, model in models.items():
        df = data_frames[player_name].copy()

        # Compute Mahalanobis distances
        distances = df['SHOT_DISTANCE'].values
        release_matrix = df[R_LABELS].values
        md2 = model.mahalanobis_squared(release_matrix, distances)

        # Classify into regions
        df['mahal_dist_sq'] = md2
        df['ellipse_region'] = pd.cut(
            md2,
            bins=[0, CHI2_50, CHI2_90, np.inf],
            labels=['within_50', 'between_50_90', 'outside_90'],
            include_lowest=True
        )

        data_frames[player_name] = df

        # Summary
        print(f"\n{player_name}:")
        region_counts = df['ellipse_region'].value_counts()
        for region in ['within_50', 'between_50_90', 'outside_90']:
            count = region_counts.get(region, 0)
            pct = 100 * count / len(df)
            mean_def = df[df['ellipse_region'] == region]['CLOSEST_DEFENDER_DIST'].mean()
            print(f"  {region:20s}: {count:3d} shots ({pct:5.1f}%), "
                  f"avg defender dist = {mean_def:.2f} ft")

    return data_frames


def create_ellipse_visualization(models, data_frames):
    """Create scatter plot with marker shapes for ellipse regions."""

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor='white')

    plot_order = ["Stephen Curry", "James Harden", "Kobe Bryant"]

    # Marker styles for each region
    markers = {
        'within_50': 'o',       # circle
        'between_50_90': 's',   # square
        'outside_90': '^'       # triangle
    }

    marker_labels = {
        'within_50': '50% ellipse',
        'between_50_90': '50-90% range',
        'outside_90': '>90% (outliers)'
    }

    for ax, player_name in zip(axes, plot_order):
        df = data_frames[player_name]

        # Filter out defender distances > 15 ft (remove outliers)
        df = df[df['CLOSEST_DEFENDER_DIST'] <= 15]

        # Plot each region with different markers
        for region, marker in markers.items():
            mask = df['ellipse_region'] == region
            subset = df[mask]

            # Color by make/miss
            makes = subset[subset['SHOT_MADE_FLAG'] == 1]
            misses = subset[subset['SHOT_MADE_FLAG'] == 0]

            ax.scatter(makes['SHOT_DISTANCE'], makes['CLOSEST_DEFENDER_DIST'],
                      marker=marker, c='green', alpha=0.6, s=40,
                      edgecolors='darkgreen', linewidths=0.5)

            ax.scatter(misses['SHOT_DISTANCE'], misses['CLOSEST_DEFENDER_DIST'],
                      marker=marker, c='red', alpha=0.6, s=40,
                      edgecolors='darkred', linewidths=0.5)

        ax.set_xlabel('Shot Distance (ft)', fontsize=10)
        ax.set_ylabel('Closest Defender Distance (ft)', fontsize=10)
        ax.set_title(f"{PLAYERS[player_name]['short_name']}", fontsize=11)
        ax.grid(axis='both', alpha=0.25, linestyle='-', linewidth=0.5)
        ax.set_xlim(15, 35)
        ax.set_ylim(0, 16)  # 15 ft cutoff + 1 ft buffer

    # Add legend
    from matplotlib.lines import Line2D
    legend_elements = []
    for region, marker in markers.items():
        legend_elements.append(
            Line2D([0], [0], marker=marker, color='w',
                   markerfacecolor='gray', markeredgecolor='black',
                   markersize=8, label=marker_labels[region])
        )
    legend_elements.append(
        Line2D([0], [0], marker='o', color='w',
               markerfacecolor='green', markeredgecolor='darkgreen',
               markersize=8, label='Made')
    )
    legend_elements.append(
        Line2D([0], [0], marker='o', color='w',
               markerfacecolor='red', markeredgecolor='darkred',
               markersize=8, label='Missed')
    )

    axes[2].legend(handles=legend_elements, loc='upper right',
                   fontsize=8, frameon=True, edgecolor='black')

    fig.suptitle('Shot Distance vs Defender Distance by Ellipse Region',
                 fontsize=12, y=0.98)
    plt.tight_layout()

    # Save
    plt.savefig(OUTPUT_DIR / 'ellipse_defense_markers.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'ellipse_defense_markers.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\nVisualization saved to:")
    print(f"  {OUTPUT_DIR / 'ellipse_defense_markers.pdf'}")
    print(f"  {OUTPUT_DIR / 'ellipse_defense_markers.png'}")


def run_statistical_tests(data_frames):
    """Compare defender distance across ellipse regions."""

    print(f"\n{'='*60}")
    print("STATISTICAL TESTS: Defender Distance by Ellipse Region")
    print(f"{'='*60}")

    for player_name, df in data_frames.items():
        print(f"\n{player_name}:")
        print("-" * 40)

        # Group by ellipse region
        groups = []
        for region in ['within_50', 'between_50_90', 'outside_90']:
            mask = df['ellipse_region'] == region
            defender_dists = df[mask]['CLOSEST_DEFENDER_DIST'].values
            groups.append(defender_dists)

            print(f"  {region:20s}: n={len(defender_dists):3d}, "
                  f"mean={defender_dists.mean():.2f} ft, "
                  f"std={defender_dists.std():.2f} ft")

        # One-way ANOVA
        f_stat, p_anova = f_oneway(*groups)
        print(f"\n  One-way ANOVA: F={f_stat:.3f}, p={p_anova:.4f}")

        # Kruskal-Wallis (non-parametric)
        h_stat, p_kw = kruskal(*groups)
        print(f"  Kruskal-Wallis: H={h_stat:.3f}, p={p_kw:.4f}")

        if p_anova < 0.05:
            print(f"  → Significant difference in defender distance across regions")
        else:
            print(f"  → No significant difference detected")

        # Pairwise comparisons (if significant)
        if p_anova < 0.05:
            print(f"\n  Pairwise t-tests:")
            region_names = ['within_50', 'between_50_90', 'outside_90']
            for i in range(len(groups)):
                for j in range(i+1, len(groups)):
                    t_stat, p_val = stats.ttest_ind(groups[i], groups[j])
                    print(f"    {region_names[i]} vs {region_names[j]}: "
                          f"t={t_stat:.3f}, p={p_val:.4f}")


def generate_summary_table(models, data_frames):
    """Generate summary statistics table."""

    print(f"\n{'='*60}")
    print("SUMMARY TABLE: Ellipse Size vs Defensive Pressure")
    print(f"{'='*60}")
    print(f"\n{'Player':20s} {'σ(angle)':>10s} {'det(Σ)':>10s} "
          f"{'Mean Def':>10s} {'50% Def':>10s} {'90% Def':>10s}")
    print("-" * 75)

    for player_name in ["Stephen Curry", "James Harden", "Kobe Bryant"]:
        model = models[player_name]
        df = data_frames[player_name]

        # Model statistics
        sigma_angle = np.sqrt(model.Sigma[0, 0])
        det_sigma = np.linalg.det(model.Sigma)

        # Defender distance by region
        mean_def_overall = df['CLOSEST_DEFENDER_DIST'].mean()
        def_50 = df[df['ellipse_region'] == 'within_50']['CLOSEST_DEFENDER_DIST'].mean()
        def_90 = df[df['ellipse_region'] == 'outside_90']['CLOSEST_DEFENDER_DIST'].mean()

        print(f"{player_name:20s} {sigma_angle:>10.3f} {det_sigma:>10.1f} "
              f"{mean_def_overall:>10.2f} {def_50:>10.2f} {def_90:>10.2f}")

    print(f"\nKey Findings:")
    print(f"  - Curry: Largest ellipse (σ_angle={np.sqrt(models['Stephen Curry'].Sigma[0,0]):.2f}), "
          f"most space (avg {data_frames['Stephen Curry']['CLOSEST_DEFENDER_DIST'].mean():.2f} ft)")
    print(f"  - Harden: Tightest ellipse (σ_angle={np.sqrt(models['James Harden'].Sigma[0,0]):.2f}), "
          f"tightest defense (avg {data_frames['James Harden']['CLOSEST_DEFENDER_DIST'].mean():.2f} ft)")
    print(f"  - Interpretation: Defensive pressure CONSTRAINS release variability")
    print(f"    → Tight defense forces consistent execution (small ellipse)")
    print(f"    → Open defense permits flexible execution (large ellipse)")


def main():
    """Run complete ellipse-defense analysis."""

    print("="*60)
    print("ELLIPSE REGION ANALYSIS: DEFENDER DISTANCE")
    print("="*60)

    # Step 1: Fit models
    print("\n[1/5] Fitting distance-adjusted MVN models...")
    models, data_frames = load_and_fit_models()

    # Step 2: Classify shots
    print("\n[2/5] Classifying shots into ellipse regions...")
    data_frames = classify_shots(models, data_frames)

    # Step 3: Visualize
    print("\n[3/5] Creating visualizations...")
    create_ellipse_visualization(models, data_frames)

    # Step 4: Statistical tests
    print("\n[4/5] Running statistical tests...")
    run_statistical_tests(data_frames)

    # Step 5: Summary
    print("\n[5/5] Generating summary...")
    generate_summary_table(models, data_frames)

    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
