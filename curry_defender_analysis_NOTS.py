"""
Find Closest Defender Distance for Player Shots - NOTS Version

This script:
1. Loads all shot data from the refined CSV files
2. Filters for a specific player's shots
3. Calculates the closest defender distance for each shot
4. Outputs results to a CSV file

IMPORTANT: This version is configured for NOTS paths
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
import sys


# Player IDs
CURRY_PLAYER_ID = 201939
KOBE_PLAYER_ID = 977
HARDEN_PLAYER_ID = 201935

# Data paths - CONFIGURED FOR NOTS
# Read data from acs22's directory
SCRATCH_DATA_DIR = Path("/scratch/acs22/basketball450/data")
SHOTS_DIR = SCRATCH_DATA_DIR / "shots"
CONVERTED_DIR = Path("/scratch/acs22/basketball450/data/converted_data")

# Write output to your home directory
OUTPUT_DIR = Path("/home/aw80/defender_results")
# Create output directory if it doesn't exist
OUTPUT_DIR.mkdir(exist_ok=True)


def identify_closest_defender(movement_df, shot_event_id, shooter_team_id, shot_x, shot_y, max_distance=30.0):
    """
    Identify the closest defender at shot time using player positions.

    Args:
        movement_df: Movement tracking DataFrame with columns:
                     team_id, player_id, x_loc_original, y_loc_original, event_id, game_clock
        shot_event_id: Event ID of the shot
        shooter_team_id: Team ID of the shooter (to exclude teammates)
        shot_x: Shot location X coordinate (not used in current implementation)
        shot_y: Shot location Y coordinate (not used in current implementation)
        max_distance: Maximum realistic defender distance in feet (default: 30)

    Returns:
        Dictionary with closest defender info: {distance, player_id}
        Returns None if no defender found within max_distance
    """
    # Filter to shot event frames
    shot_frames = movement_df[movement_df['event_id'] == shot_event_id].copy()

    if len(shot_frames) == 0:
        return None

    # Get ball positions (team_id = -1) for this event
    ball_data = shot_frames[shot_frames['team_id'] == -1].copy()

    if len(ball_data) == 0:
        return None

    # Find when the shooter has possession (ball and player are closest)
    # Get shooter positions
    shooter_data = shot_frames[shot_frames['team_id'] == shooter_team_id].copy()

    # For each timestamp, find distance between ball and all teammates
    # Then use the moment when ANY teammate is closest to ball (likely the shooter)
    timestamps = ball_data['game_clock'].unique()
    min_dist_per_time = []

    for time in timestamps:
        ball_pos = ball_data[ball_data['game_clock'] == time][['x_loc_original', 'y_loc_original']].iloc[0]
        teammates_at_time = shooter_data[shooter_data['game_clock'] == time]

        if len(teammates_at_time) > 0:
            teammates_at_time = teammates_at_time.copy()
            teammates_at_time['dist_to_ball'] = np.sqrt(
                (teammates_at_time['x_loc_original'] - ball_pos['x_loc_original'])**2 +
                (teammates_at_time['y_loc_original'] - ball_pos['y_loc_original'])**2
            )
            min_dist = teammates_at_time['dist_to_ball'].min()
            min_dist_per_time.append({'game_clock': time, 'min_dist': min_dist})

    if len(min_dist_per_time) == 0:
        return None

    min_dist_df = pd.DataFrame(min_dist_per_time)
    # Get the game_clock when a teammate (shooter) is closest to ball
    shot_release_time = min_dist_df.loc[min_dist_df['min_dist'].idxmin(), 'game_clock']

    # Get all entities (ball + players) at this exact game_clock
    shot_moment = shot_frames[shot_frames['game_clock'] == shot_release_time].copy()

    # Get ball position at this moment (use original coordinates in feet)
    ball_at_shot = shot_moment[shot_moment['team_id'] == -1]
    if len(ball_at_shot) == 0:
        return None

    shooter_x = ball_at_shot['x_loc_original'].iloc[0]
    shooter_y = ball_at_shot['y_loc_original'].iloc[0]

    # Get all players at this moment (exclude ball)
    players = shot_moment[shot_moment['team_id'] != -1].copy()

    if len(players) == 0:
        return None

    # Compute Euclidean distances to shooter position (in feet)
    players['distance_to_shooter'] = np.sqrt(
        (players['x_loc_original'] - shooter_x)**2 +
        (players['y_loc_original'] - shooter_y)**2
    )

    # Filter to opposing team only (exclude shooter's team)
    defenders = players[players['team_id'] != shooter_team_id]

    if len(defenders) == 0:
        # If we can't determine teams, just get the closest player
        # (excluding the very closest which is likely the shooter themselves)
        defenders = players.nsmallest(5, 'distance_to_shooter')[1:]
        if len(defenders) == 0:
            return None

    # Filter to realistic defender distances only
    defenders = defenders[defenders['distance_to_shooter'] <= max_distance]

    if len(defenders) == 0:
        # No defenders within realistic distance
        return None

    # Find closest defender
    closest = defenders.nsmallest(1, 'distance_to_shooter')

    if len(closest) == 0:
        return None

    return {
        'distance': closest['distance_to_shooter'].iloc[0],
        'defender_player_id': int(closest['player_id'].iloc[0]),
    }


def process_player_shots(player_id, player_name, shots_file=None):
    """
    Process all shots for a specific player and calculate closest defender distances.

    Args:
        player_id: NBA player ID
        player_name: Player name for display
        shots_file: Path to shots CSV file (default: shots_refined_Mar30.csv)

    Returns:
        DataFrame with player shots and defender distances
    """
    # Load shot data
    if shots_file is None:
        shots_file = SHOTS_DIR / "shots_hangle_v2.csv"

    print(f"Loading shots from: {shots_file}")
    shots_df = pd.read_csv(shots_file)
    print(f"Total shots loaded: {len(shots_df)}")

    # Filter for specific player shots only
    player_shots = shots_df[shots_df['PLAYER_ID'] == player_id].copy()
    print(f"{player_name} shots: {len(player_shots)}")

    if len(player_shots) == 0:
        print(f"No {player_name} shots found!")
        return None

    # Initialize defender distance column
    player_shots['CLOSEST_DEFENDER_DIST'] = np.nan
    player_shots['DEFENDER_PLAYER_ID'] = np.nan

    # Process each game
    unique_games = player_shots['GAME_ID'].unique()
    print(f"\nProcessing {len(unique_games)} games...")

    for game_id in unique_games:
        # Load movement/tracking data for this game
        # Try with zero-padded game ID (format: 0021500XXX)
        game_id_padded = f"{int(game_id):010d}"
        movement_file = CONVERTED_DIR / f"{game_id_padded}_converted.csv"

        if not movement_file.exists():
            # Also try without padding
            movement_file = CONVERTED_DIR / f"{game_id}_converted.csv"
            if not movement_file.exists():
                print(f"  Game {game_id}: Movement file not found - SKIPPING")
                continue

        print(f"  Game {game_id}: Loading tracking data...")
        movement_df = pd.read_csv(movement_file)

        # Get shots for this game
        game_shots = player_shots[player_shots['GAME_ID'] == game_id]
        print(f"    Found {len(game_shots)} {player_name} shots in this game")

        # Process each shot
        for idx, shot in game_shots.iterrows():
            defender_info = identify_closest_defender(
                movement_df,
                shot['GAME_EVENT_ID'],
                shot['TEAM_ID'],
                shot['LOC_X'],
                shot['LOC_Y']
            )

            if defender_info is not None:
                player_shots.loc[idx, 'CLOSEST_DEFENDER_DIST'] = defender_info['distance']
                player_shots.loc[idx, 'DEFENDER_PLAYER_ID'] = defender_info['defender_player_id']

    # Count successful calculations
    n_with_defenders = player_shots['CLOSEST_DEFENDER_DIST'].notna().sum()
    print(f"\n{'='*60}")
    print(f"Successfully calculated defender distances for {n_with_defenders}/{len(player_shots)} shots")
    print(f"{'='*60}")

    return player_shots


def save_results(player_shots_df, player_name, output_path=None):
    """
    Save results to CSV file.

    Args:
        player_shots_df: DataFrame with player shots and defender distances
        player_name: Player name for filename
        output_path: Where to save the CSV
    """
    if output_path is None:
        player_name_clean = player_name.lower().replace(' ', '_')
        output_path = OUTPUT_DIR / f"{player_name_clean}_defender_distances.csv"

    # Select relevant columns for output
    output_cols = [
        'GAME_ID', 'GAME_EVENT_ID', 'PLAYER_ID', 'PLAYER_NAME',
        'TEAM_ID', 'TEAM_NAME', 'PERIOD',
        'LOC_X', 'LOC_Y', 'SHOT_DISTANCE', 'SHOT_MADE_FLAG',
        'SHOT_HEIGHT', 'RELEASE_SPEED', 'RELEASE_ANGLE',
        'CLOSEST_DEFENDER_DIST', 'DEFENDER_PLAYER_ID'
    ]

    # Only include columns that exist in the dataframe
    available_cols = [col for col in output_cols if col in player_shots_df.columns]

    output_df = player_shots_df[available_cols].copy()

    # Save to CSV
    output_df.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")
    print(f"Total rows: {len(output_df)}")
    print(f"Columns: {list(output_df.columns)}")

    # Print summary statistics
    print(f"\n{'='*60}")
    print("SUMMARY STATISTICS")
    print(f"{'='*60}")
    print(f"Total {player_name} shots: {len(output_df)}")
    print(f"Made shots: {output_df['SHOT_MADE_FLAG'].sum()}")
    print(f"Missed shots: {len(output_df) - output_df['SHOT_MADE_FLAG'].sum()}")
    print(f"Field Goal %: {output_df['SHOT_MADE_FLAG'].mean():.1%}")

    if output_df['CLOSEST_DEFENDER_DIST'].notna().sum() > 0:
        print(f"\nDefender Distance Statistics (feet):")
        print(f"  Mean: {output_df['CLOSEST_DEFENDER_DIST'].mean():.2f}")
        print(f"  Median: {output_df['CLOSEST_DEFENDER_DIST'].median():.2f}")
        print(f"  Min: {output_df['CLOSEST_DEFENDER_DIST'].min():.2f}")
        print(f"  Max: {output_df['CLOSEST_DEFENDER_DIST'].max():.2f}")
        print(f"  Std: {output_df['CLOSEST_DEFENDER_DIST'].std():.2f}")


def analyze_single_player(player_id, player_name):
    """Analyze a single player and save results."""
    print("="*60)
    print(f"{player_name.upper()} DEFENDER DISTANCE ANALYSIS")
    print("="*60)

    # Process player shots
    player_shots = process_player_shots(player_id, player_name)

    if player_shots is None or len(player_shots) == 0:
        print(f"No {player_name} data to save.")
        return None

    # Save results
    save_results(player_shots, player_name)

    return player_shots


def analyze_all_players():
    """Analyze all three elite shooters at once."""
    print("="*60)
    print("ANALYZING ALL ELITE SHOOTERS")
    print("="*60)
    print()

    players = [
        (CURRY_PLAYER_ID, "Stephen Curry"),
        (KOBE_PLAYER_ID, "Kobe Bryant"),
        (HARDEN_PLAYER_ID, "James Harden"),
    ]

    results = {}

    for player_id, player_name in players:
        result = analyze_single_player(player_id, player_name)
        results[player_name] = result
        print()

    # Print summary
    print("="*60)
    print("FINAL SUMMARY - ALL PLAYERS")
    print("="*60)
    for player_name, df in results.items():
        if df is not None:
            n_total = len(df)
            n_with_defenders = df['CLOSEST_DEFENDER_DIST'].notna().sum()
            print(f"{player_name:20s}: {n_with_defenders:3d}/{n_total:3d} shots with defender data")
        else:
            print(f"{player_name:20s}: No data")

    print("\nAll done!")


def main(player_id=None, player_name=None):
    """Main execution function."""
    if player_id is not None and player_name is not None:
        # Single player mode
        analyze_single_player(player_id, player_name)
    else:
        # Analyze all players
        analyze_all_players()


if __name__ == "__main__":
    # Check command line arguments
    if len(sys.argv) > 1:
        player_arg = sys.argv[1].lower()
        if player_arg == "curry":
            main(CURRY_PLAYER_ID, "Stephen Curry")
        elif player_arg == "kobe":
            main(KOBE_PLAYER_ID, "Kobe Bryant")
        elif player_arg == "harden":
            main(HARDEN_PLAYER_ID, "James Harden")
        elif player_arg == "all":
            main()  # Analyze all players
        else:
            print(f"Unknown player: {player_arg}")
            print("Available: curry, kobe, harden, all")
            sys.exit(1)
    else:
        # Default: analyze all players
        main()
