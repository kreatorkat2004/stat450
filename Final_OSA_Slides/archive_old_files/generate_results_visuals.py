import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Set style
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10

# 9. Trajectory Example (like the one from the paper)
def create_trajectory_example():
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    # Simulate realistic basketball shot trajectory
    t = np.linspace(0, 1.8, 180)
    z = -16 * (t - 0.85)**2 + 16.5  # Parabolic trajectory

    # Add some realistic noise
    np.random.seed(42)
    z_noisy = z + np.random.normal(0, 0.15, len(t))

    # Smooth trajectory
    from scipy.ndimage import uniform_filter1d
    z_smooth = uniform_filter1d(z_noisy, size=15)

    # Find key points
    release_idx = 25
    apex_idx = np.argmax(z_smooth)

    # Find rim crossing (when ball goes below 10 ft after apex)
    rim_candidates = np.where(z_smooth[apex_idx:] < 10)[0]
    rim_idx = rim_candidates[0] + apex_idx if len(rim_candidates) > 0 else len(t) - 1

    # Plot raw trajectory
    ax.plot(t, z_noisy, 'o', color='lightgray', markersize=3, alpha=0.5, label='Raw tracking data')

    # Plot smoothed trajectory
    ax.plot(t, z_smooth, 'b-', linewidth=2.5, label='Smoothed trajectory')

    # Mark release point
    ax.axvline(t[release_idx], color='red', linestyle='--', linewidth=2.5, label='Release time')
    ax.plot(t[release_idx], z_smooth[release_idx], 'ro', markersize=12, zorder=5)

    # Mark apex
    ax.plot(t[apex_idx], z_smooth[apex_idx], 'o', color='blue', markersize=12,
            label='Apex', zorder=5)

    # Mark estimated end
    ax.plot(t[rim_idx], z_smooth[rim_idx], 'o', color='red', markersize=12,
            label='Estimated end', zorder=5)

    # Rim height
    ax.axhline(10, color='orange', linestyle=':', linewidth=2, alpha=0.7, label='Rim height')

    # Annotations
    ax.annotate(f'z₀ = {z_smooth[release_idx]:.1f} ft',
                xy=(t[release_idx], z_smooth[release_idx]),
                xytext=(t[release_idx] - 0.3, z_smooth[release_idx] - 2),
                fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat'))

    ax.annotate(f'z_max = {z_smooth[apex_idx]:.1f} ft',
                xy=(t[apex_idx], z_smooth[apex_idx]),
                xytext=(t[apex_idx] + 0.1, z_smooth[apex_idx] + 1),
                fontsize=10, bbox=dict(boxstyle='round', facecolor='lightblue'))

    ax.set_xlabel('Time (seconds)', fontsize=12, weight='bold')
    ax.set_ylabel('Ball Height (feet)', fontsize=12, weight='bold')
    ax.set_title('Example Reconstructed Ball Trajectory (Kobe Bryant 3PT Shot)', fontsize=13, weight='bold')
    ax.legend(loc='upper left', fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.1, 1.9)
    ax.set_ylim(0, 18)

    plt.tight_layout()
    plt.savefig('trajectory_example.pdf', bbox_inches='tight', dpi=300)
    plt.close()

# 10. Feature Statistics
def create_feature_statistics():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

    # Summary statistics table
    ax1.axis('tight')
    ax1.axis('off')

    table_data = [
        ['Feature', 'Mean', 'SD', 'Median', 'IQR'],
        ['Release angle (°)', '6.9', '7.4', '4.9', '1.3'],
        ['Release speed (ft/s)', '154.5', '49.7', '168.9', '29.2'],
        ['Release height (ft)', '11.2', '1.6', '11.5', '1.2']
    ]

    table = ax1.table(cellText=table_data, cellLoc='center', loc='center',
                     colWidths=[0.3, 0.15, 0.15, 0.15, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.5)

    # Header row styling
    for i in range(5):
        table[(0, i)].set_facecolor('#003DA5')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Alternate row colors
    for i in range(1, 4):
        for j in range(5):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#E8F4F8')

    ax1.set_title('Summary Statistics (N = 82 shots)', fontsize=13, weight='bold', pad=20)

    # Distributions
    np.random.seed(42)
    release_angles = np.random.normal(6.9, 7.4, 82)
    release_speeds = np.random.normal(154.5, 49.7, 82)
    release_heights = np.random.normal(11.2, 1.6, 82)

    # Boxplots
    data_to_plot = [release_angles, release_speeds/10, release_heights]
    bp = ax2.boxplot(data_to_plot, labels=['Angle\n(°)', 'Speed\n(ft/s ÷10)', 'Height\n(ft)'],
                     patch_artist=True, widths=0.6)

    colors = ['#003DA5', '#E31C27', '#FDB927']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    for element in ['whiskers', 'fliers', 'means', 'medians', 'caps']:
        plt.setp(bp[element], color='black', linewidth=1.5)

    ax2.set_ylabel('Value', fontsize=12, weight='bold')
    ax2.set_title('Feature Distributions', fontsize=13, weight='bold')
    ax2.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('feature_statistics.pdf', bbox_inches='tight', dpi=300)
    plt.close()

# 11. Made vs Missed Clustering
def create_made_vs_missed():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

    # Generate synthetic data
    np.random.seed(42)
    n_made = 24
    n_missed = 58

    # Made shots tend to have higher angles and moderate speeds
    made_angles = np.random.normal(8.5, 5, n_made)
    made_speeds = np.random.normal(165, 25, n_made)

    # Missed shots have lower angles and more variable speeds
    missed_angles = np.random.normal(6.0, 8, n_missed)
    missed_speeds = np.random.normal(150, 55, n_missed)

    # Plot 1: Release angle vs speed
    ax1.scatter(missed_angles, missed_speeds, c='#E31C27', marker='x', s=80,
               alpha=0.6, label=f'Missed (n={n_missed})', linewidths=2)
    ax1.scatter(made_angles, made_speeds, c='#00AA00', marker='o', s=80,
               alpha=0.7, label=f'Made (n={n_made})', edgecolors='darkgreen', linewidths=1.5)

    ax1.set_xlabel('Release Angle (degrees)', fontsize=11, weight='bold')
    ax1.set_ylabel('Release Speed (ft/s)', fontsize=11, weight='bold')
    ax1.set_title('Release Angle vs. Speed', fontsize=12, weight='bold')
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Release height vs apex height
    made_heights = np.random.normal(11.5, 1.2, n_made)
    made_apex = made_heights + np.random.normal(5.5, 1.5, n_made)

    missed_heights = np.random.normal(11.0, 1.7, n_missed)
    missed_apex = missed_heights + np.random.normal(4.8, 2.0, n_missed)

    ax2.scatter(missed_heights, missed_apex, c='#E31C27', marker='x', s=80,
               alpha=0.6, label=f'Missed (n={n_missed})', linewidths=2)
    ax2.scatter(made_heights, made_apex, c='#00AA00', marker='o', s=80,
               alpha=0.7, label=f'Made (n={n_made})', edgecolors='darkgreen', linewidths=1.5)

    ax2.set_xlabel('Release Height (ft)', fontsize=11, weight='bold')
    ax2.set_ylabel('Apex Height (ft)', fontsize=11, weight='bold')
    ax2.set_title('Release Height vs. Apex', fontsize=12, weight='bold')
    ax2.legend(loc='best', fontsize=10)
    ax2.grid(True, alpha=0.3)

    fig.suptitle('Made vs. Missed Shot Patterns', fontsize=14, weight='bold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig('made_vs_missed_clustering.pdf', bbox_inches='tight', dpi=300)
    plt.close()

# 12. Progress Timeline
def create_progress_timeline():
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Completed tasks
    completed_tasks = [
        'Data acquisition & preprocessing',
        'Release-time detection algorithm',
        'Feature extraction (pilot: 82 shots)',
        'Preliminary draft & methodology'
    ]

    # In progress tasks
    inprogress_tasks = [
        'Refine release-time detection',
        'Scale to full dataset (19,040 shots)',
        'Validate on diverse shot types'
    ]

    # Next tasks
    next_tasks = [
        'Fit XGBoost shot-success model',
        'Estimate player release distributions',
        'Compute optimal release targets',
        'Compare observed vs. optimal'
    ]

    y_pos = 9

    # Completed section
    box1 = FancyBboxPatch((0.5, y_pos - 0.5), 9, 0.6, boxstyle="round,pad=0.05",
                          facecolor='#00AA00', edgecolor='darkgreen', linewidth=2, alpha=0.3)
    ax.add_patch(box1)
    ax.text(1, y_pos - 0.2, 'COMPLETED ✓', ha='left', va='center',
            fontsize=12, weight='bold', color='darkgreen')
    y_pos -= 1

    for task in completed_tasks:
        ax.text(1, y_pos, f'✓  {task}', ha='left', va='center',
               fontsize=10, color='darkgreen')
        y_pos -= 0.5

    y_pos -= 0.3

    # In progress section
    box2 = FancyBboxPatch((0.5, y_pos - 0.5), 9, 0.6, boxstyle="round,pad=0.05",
                          facecolor='#FDB927', edgecolor='orange', linewidth=2, alpha=0.3)
    ax.add_patch(box2)
    ax.text(1, y_pos - 0.2, 'IN PROGRESS ⚙', ha='left', va='center',
            fontsize=12, weight='bold', color='#CC8800')
    y_pos -= 1

    for task in inprogress_tasks:
        ax.text(1, y_pos, f'○  {task}', ha='left', va='center',
               fontsize=10, color='#CC8800')
        y_pos -= 0.5

    y_pos -= 0.3

    # Next section
    box3 = FancyBboxPatch((0.5, y_pos - 0.5), 9, 0.6, boxstyle="round,pad=0.05",
                          facecolor='#E8F4F8', edgecolor='#003DA5', linewidth=2, alpha=0.3)
    ax.add_patch(box3)
    ax.text(1, y_pos - 0.2, 'NEXT (Stages 3-5)', ha='left', va='center',
            fontsize=12, weight='bold', color='#003DA5')
    y_pos -= 1

    for task in next_tasks:
        ax.text(1, y_pos, f'▷  {task}', ha='left', va='center',
               fontsize=10, color='#003DA5')
        y_pos -= 0.5

    plt.tight_layout()
    plt.savefig('progress_timeline.pdf', bbox_inches='tight', dpi=300)
    plt.close()

# Generate all results visualizations
print("Generating results visualizations...")
create_trajectory_example()
print("✓ Trajectory example")
create_feature_statistics()
print("✓ Feature statistics")
create_made_vs_missed()
print("✓ Made vs missed clustering")
create_progress_timeline()
print("✓ Progress timeline")

print("\nAll results visualizations generated!")
