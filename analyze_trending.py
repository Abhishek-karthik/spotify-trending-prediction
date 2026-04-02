import pandas as pd

# Read the trending comparison file
df = pd.read_csv('WEEK2_TRENDING_COMPARISON_Jun_1_8_2020.csv')

# Get predicted and actual song lists
predicted_songs = set()
actual_songs = set()

for idx, row in df.iterrows():
    pred_song = str(row['Predicted_Song']).strip() + " - " + str(row['Predicted_Artist']).strip()
    actual_song = str(row['Actual_Song']).strip() + " - " + str(row['Actual_Artist']).strip()
    predicted_songs.add(pred_song)
    actual_songs.add(actual_song)

# Find matching songs
matches = predicted_songs.intersection(actual_songs)

print("="*80)
print("WEEK 2 TRENDING COMPARISON ANALYSIS")
print("="*80)
print(f"\n📊 PREDICTED TRENDING SONGS (Top 20):")
for i, song in enumerate(sorted(predicted_songs), 1):
    match_indicator = "✅" if song in matches else "❌"
    print(f"{i:2d}. {match_indicator} {song}")

print(f"\n📊 ACTUAL TRENDING SONGS (Top 20):")
for i, song in enumerate(sorted(actual_songs), 1):
    match_indicator = "✅" if song in matches else "❌"
    print(f"{i:2d}. {match_indicator} {song}")

print(f"\n🎯 OVERLAP ANALYSIS:")
print(f"   Total Predicted: {len(predicted_songs)}")
print(f"   Total Actual: {len(actual_songs)}")
print(f"   Matches: {len(matches)}")
print(f"   Overlap Percentage: {len(matches)/20*100:.1f}%")
print(f"\n✅ MATCHING SONGS:")
for song in sorted(matches):
    print(f"   • {song}")
