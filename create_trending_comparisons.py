"""
Create TRENDING COMPARISON files from existing OUTPUT files
"""
import pandas as pd
import numpy as np

def calculate_trending_score(row):
    """Calculate trending score (0-100) based on position, growth, and streams"""
    score = 0
    
    # Factor 1: Chart Position (50 points) - lower position = higher score
    pos = row.get('position', row.get('position_current', 100))
    if pos <= 10:
        score += 50
    elif pos <= 30:
        score += 40
    elif pos <= 50:
        score += 30
    elif pos <= 100:
        score += 20
    else:
        score += max(0, 10 - (pos - 100) / 20)
    
    # Factor 2: Predicted Position Change (30 points) - rising = higher score
    rank_change = row.get('predicted_rank_change_approx', row.get('pred_rank_change', 0))
    if rank_change < 0:  # Moving UP (negative = improvement)
        score += min(30, abs(rank_change))
    
    # Factor 3: Growth Rate (20 points)
    growth = row.get('predicted_streams_growth', row.get('pred_streams_growth', 0))
    if growth > 0:
        score += min(20, growth * 50)
    
    return min(100, score)

def calculate_actual_trending_score(row):
    """Calculate actual trending score based on what happened"""
    score = 0
    
    # Final position after the week
    pos = row.get('position', row.get('position_current', 100))
    final_pos = pos - row['actual_rank_change']
    
    # Factor 1: Final Position (50 points)
    if final_pos <= 10:
        score += 50
    elif final_pos <= 30:
        score += 40
    elif final_pos <= 50:
        score += 30
    elif final_pos <= 100:
        score += 20
    else:
        score += max(0, 10 - (final_pos - 100) / 20)
    
    # Factor 2: Actual Position Change (30 points)
    if row['actual_rank_change'] > 0:  # Moved up
        score += min(30, row['actual_rank_change'])
    
    # Factor 3: Actual Growth (20 points)
    if row['actual_streams_growth'] > 0:
        score += min(20, row['actual_streams_growth'] * 50)
    
    return min(100, score)

# Process each week
weeks = [
    {'file': 'WEEK1_OUTPUT_Feb_1_8_2020.csv', 'name': 'Week 1 (Feb 1-8, 2020)'},
    {'file': 'WEEK2_OUTPUT_Jun_1_8_2020.csv', 'name': 'Week 2 (Jun 1-8, 2020)'},
    {'file': 'WEEK3_OUTPUT_Aug_1_8_2020.csv', 'name': 'Week 3 (Aug 1-8, 2020)'},
    {'file': 'WEEK4_OUTPUT_Sep_1_8_2020.csv', 'name': 'Week 4 (Sep 1-8, 2020)'}
]

for week in weeks:
    print(f"\n{'='*80}")
    print(f"Processing: {week['name']}")
    print('='*80)
    
    # Load output file
    df = pd.read_csv(week['file'])
    
    # Rename columns if needed
    if 'position_current' in df.columns and 'position' not in df.columns:
        df['position'] = df['position_current']
    
    # Calculate trending scores
    df['predicted_trending_score'] = df.apply(calculate_trending_score, axis=1)
    df['actual_trending_score'] = df.apply(calculate_actual_trending_score, axis=1)
    
    # Get PREDICTED Top 20 Trending
    predicted_trending = df.nlargest(20, 'predicted_trending_score').copy()
    
    # Get ACTUAL Top 20 Trending
    actual_trending = df.nlargest(20, 'actual_trending_score').copy()
    
    # Create side-by-side comparison
    comparison = pd.DataFrame({
        'Rank': range(1, 21),
        'Predicted_Song': predicted_trending['title'].values,
        'Predicted_Artist': predicted_trending['artist'].values,
        'Predicted_Pos': predicted_trending['position'].astype(int).values,
        'Pred_Score': predicted_trending['predicted_trending_score'].astype(int).values,
        'Actual_Song': actual_trending['title'].values,
        'Actual_Artist': actual_trending['artist'].values,
        'Actual_Pos': actual_trending['position'].astype(int).values,
        'Act_Score': actual_trending['actual_trending_score'].astype(int).values
    })
    
    # Check matches
    predicted_set = set(zip(predicted_trending['title'], predicted_trending['artist']))
    actual_set = set(zip(actual_trending['title'], actual_trending['artist']))
    matches = predicted_set & actual_set
    
    # Add match column
    comparison['Match'] = comparison.apply(
        lambda row: '✅' if (row['Predicted_Song'], row['Predicted_Artist']) in actual_set else '❌',
        axis=1
    )
    
    # Calculate overlap
    overlap = len(matches)
    overlap_percent = (overlap / 20) * 100
    
    # Save comparison file
    comparison_file = week['file'].replace('OUTPUT', 'TRENDING_COMPARISON')
    comparison.to_csv(comparison_file, index=False)
    
    print(f"✅ Created: {comparison_file}")
    print(f"📊 Trending Overlap: {overlap}/20 ({overlap_percent:.0f}%)")
    print(f"\nMatching Songs:")
    for song, artist in sorted(matches):
        print(f"  ✅ {song} - {artist}")

print(f"\n{'='*80}")
print("✅ ALL TRENDING COMPARISON FILES CREATED!")
print('='*80)
