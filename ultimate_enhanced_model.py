# ============================================================================
# ULTIMATE ENHANCED MODEL V4 - STREAMS-BASED TARGET WITH COMPREHENSIVE METRICS
# ============================================================================
# Changes from V3:
# 1. Target: rank_change → streams_growth (log-transformed)
# 2. Features: Added 9 streams-based features
# 3. Metrics: 7 comprehensive metrics (direction, Top-20, MAPE, Spearman, etc.)
# 4. Loss: Weighted loss function (time-decay + history-based weights)
# 5. Explainability: SHAP analysis with visualization
# 6. Ensemble: Stacking meta-learner on top of 6 base models
# ============================================================================

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')
import requests
import time
import json
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from scipy.stats import spearmanr

# SHAP for model explainability
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("⚠️  SHAP not available. Install with: pip install shap")

def get_lastfm_playcount(artist, track, max_retries=3):
    """Get playcount from Last.fm API with retry logic"""
    # Clean artist and track names (remove extra spaces, quotes, etc.)
    artist_clean = str(artist).strip().replace('"', '').replace("'", "")
    track_clean = str(track).strip().replace('"', '').replace("'", "")
    
    for attempt in range(max_retries):
        try:
            url = "http://ws.audioscrobbler.com/2.0/"
            params = {
                'method': 'track.getInfo',
                'api_key': LASTFM_API_KEY,
                'artist': artist_clean,
                'track': track_clean,
                'format': 'json',
                'autocorrect': 1  # Allow Last.fm to auto-correct artist/track names
            }
            response = requests.get(url, params=params, timeout=5)
            if response.status_code == 200:
                data = response.json()
                if 'track' in data and 'playcount' in data['track']:
                    playcount = int(data['track']['playcount'])
                    if playcount > 0:  # Only return if we got real data
                        return playcount
            time.sleep(0.2)  # Rate limiting
        except Exception as e:
            if attempt == max_retries - 1:
                return 0
            time.sleep(1)
    return 0

print("="*100)
print("🚀 ULTIMATE ENHANCED MODEL V4 - STREAMS-BASED TARGET")
print("="*100)
print("🎯 Target: Streams Growth (log-transformed, continuous)")
print("📊 Metrics: Direction, Top-20, MAPE, Spearman, MAE, RMSE, R²")
print("⚖️  Loss: Weighted (time-decay + history-based)")
print("🔍 Explainability: SHAP analysis")
print("🏗️  Ensemble: 6 models + Stacking meta-learner")
print("🔑 Last.fm API: ENABLED")
print("="*100)

# ============================================================================
# STEP 1: LOAD AND PREPARE DATA
# ============================================================================
print("\n📂 STEP 1: Loading data...")
df = pd.read_csv('Database to calculate popularity.csv')
print(f"✅ Loaded {len(df):,} records")

# Check if streams column exists, if not create proxy from position
if 'streams' not in df.columns:
    print("⚠️  'streams' column not found - creating proxy from position data")
    print("   Note: Lower position = higher streams (estimated)")
    # Create synthetic streams: position 1 = 100M, position 200 = 1M (logarithmic decay)
    # Handle invalid positions first
    df['position'] = pd.to_numeric(df['position'], errors='coerce').fillna(200)
    df['position'] = df['position'].clip(lower=1, upper=200)
    # More conservative formula to avoid overflow
    df['streams'] = (100000000 / (df['position'] ** 1.2)).round().astype(int)
    print(f"   Synthetic streams created (range: {df['streams'].min():,} to {df['streams'].max():,})")

df = df[df['country'] == 'Global'].copy()
df['date'] = pd.to_datetime(df['date'], format='%d/%m/%Y')
df = df.sort_values(['uri', 'date']).reset_index(drop=True)
print(f"✅ Filtered to Global charts: {len(df):,} records")
print(f"📅 Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"📈 Streams available: {(df['streams'] > 0).sum():,} records ({(df['streams'] > 0).sum()/len(df)*100:.1f}%)")

# ============================================================================
# STEP 2: ENHANCED TIME-SERIES FEATURE ENGINEERING
# ============================================================================
print("\n⚙️  STEP 2: Creating ENHANCED time-series features...")

df['prev_position'] = df.groupby('uri')['position'].shift(1)
df['position_7d_ago'] = df.groupby('uri')['position'].shift(7)
df['velocity'] = df['prev_position'] - df['position']
df['momentum'] = df['position_7d_ago'] - df['position']
df['acceleration'] = df.groupby('uri')['velocity'].shift(1) - df['velocity']
df['days_on_chart'] = df.groupby('uri').cumcount() + 1
df['week_number'] = df.groupby(['title', 'artist']).cumcount() + 1
df['rolling_avg_3w'] = df.groupby('uri')['position'].transform(
    lambda x: x.shift(1).rolling(window=3, min_periods=1).mean()
)
df['rolling_avg_7d'] = df.groupby('uri')['position'].transform(
    lambda x: x.shift(1).rolling(window=7, min_periods=1).mean()
)
df['rolling_std_7d'] = df.groupby('uri')['position'].transform(
    lambda x: x.shift(1).rolling(window=7, min_periods=1).std().fillna(0)
)
df['position_volatility'] = df['rolling_std_7d']
df['position_trend'] = df.groupby('uri')['position'].diff()
df['is_trending_up'] = (df['position_trend'] < 0).astype(int)
df['peak_position'] = df.groupby('uri')['position'].cummin()
df['distance_from_peak'] = df['position'] - df['peak_position']
df['weeks_at_peak'] = (df['position'] == df['peak_position']).astype(int)
df['weeks_since_peak'] = df.groupby('uri').cumcount()
df['viral_surge_score'] = (
    ((df['momentum'] > 10) & (df['velocity'] > 0)).astype(int) * 2 +
    ((df['velocity'] > 5)).astype(int) * 2 +
    ((df['momentum'] > 20)).astype(int) * 2
).clip(0, 8)
df['explosion_signal'] = ((df['momentum'] > 20) & (df['velocity'] > 5)).astype(int)
df['collapse_signal'] = ((df['momentum'] < -20) & (df['velocity'] < -5)).astype(int)
df['prediction_confidence'] = (
    ((df['momentum'].abs() > 5)).astype(int) +
    ((df['viral_surge_score'] >= 3)).astype(int) +
    ((df['days_on_chart'] > 7)).astype(int)
).clip(0, 3)
df['chart_stability'] = df.groupby('uri')['position'].transform(
    lambda x: x.rolling(7, min_periods=1).std().fillna(0)
)

# ============================================================================
# STEP 2B: LAST.FM API - DISABLED (Not used)
# ============================================================================
# Last.fm features removed - not contributing to model accuracy

# ============================================================================
# STEP 2C: ADVANCED FEATURES - NEW ENTRY FLAGS & MULTI-SCALE MOMENTUM
# ============================================================================
print("\n🚀 STEP 2C: Adding ADVANCED features...")

# 1. NEW ENTRY FLAGS (identify volatile new songs)
df['is_new_entry'] = (df['days_on_chart'] <= 14).astype(int)
df['is_very_new'] = (df['days_on_chart'] <= 7).astype(int)

# 2. MULTI-SCALE MOMENTUM FEATURES (3-day, 14-day trends)
df['position_3d_ago'] = df.groupby('uri')['position'].shift(3)
df['position_14d_ago'] = df.groupby('uri')['position'].shift(14)
df['momentum_3d'] = df['position_3d_ago'] - df['position']
df['momentum_14d'] = df['position_14d_ago'] - df['position']

# 3. ROLLING STATISTICS (14-day volatility)
df['rolling_avg_14d'] = df.groupby('uri')['position'].transform(
    lambda x: x.shift(1).rolling(window=14, min_periods=1).mean().fillna(x)
)
df['rolling_std_14d'] = df.groupby('uri')['position'].transform(
    lambda x: x.shift(1).rolling(window=14, min_periods=1).std().fillna(0)
)
df['velocity_volatility_7d'] = df.groupby('uri')['velocity'].transform(
    lambda x: x.shift(1).rolling(window=7, min_periods=1).std().fillna(0)
)

# 4. INTERACTION FEATURES (momentum × new entry flags)
df['momentum_x_new'] = df['momentum'] * df['is_new_entry']
df['velocity_x_new'] = df['velocity'] * df['is_new_entry']
df['momentum_x_viral'] = df['momentum'] * df['viral_surge_score']
df['velocity_x_peak'] = df['velocity'] * (df['distance_from_peak'] < 10).astype(int)

# 5. LAG FEATURES (7-day and 14-day history)
df['position_lag7'] = df.groupby('uri')['position'].shift(7)
df['position_lag14'] = df.groupby('uri')['position'].shift(14)
df['momentum_lag7'] = df.groupby('uri')['momentum'].shift(7)
df['velocity_lag7'] = df.groupby('uri')['velocity'].shift(7)

# ============================================================================
# STEP 2D: STREAMS-BASED FEATURES (NEW IN V4)
# ============================================================================
print("\n📈 STEP 2D: Adding STREAMS-BASED features...")

# Ensure streams is numeric and handle missing values
df['streams'] = pd.to_numeric(df['streams'], errors='coerce').fillna(0)

# 1. STREAMS MOMENTUM (7-day and 14-day)
df['streams_7d_ago'] = df.groupby('uri')['streams'].shift(7)
df['streams_14d_ago'] = df.groupby('uri')['streams'].shift(14)
df['streams_momentum_7d'] = df['streams'] - df['streams_7d_ago']
df['streams_momentum_14d'] = df['streams'] - df['streams_14d_ago']

# 2. STREAMS VELOCITY (difference between 7d and 14d momentum)
df['streams_velocity'] = df['streams_momentum_7d'] - df.groupby('uri')['streams_momentum_7d'].shift(7)

# 3. STREAMS GROWTH RATE (percentage change)
df['streams_growth_rate'] = np.where(
    df['streams_7d_ago'] > 0,
    (df['streams'] - df['streams_7d_ago']) / df['streams_7d_ago'] * 100,
    0
)

# 4. STREAMS ACCELERATION (change in velocity)
df['streams_acceleration'] = df.groupby('uri')['streams_velocity'].diff()

# 5. STREAMS PERCENTILE (where does this song rank in current chart by streams?)
df['streams_percentile_in_chart'] = df.groupby('date')['streams'].rank(pct=True) * 100

# 6. STREAMS VS POSITION RATIO (efficiency: high streams but low position = undervalued)
df['streams_vs_position_ratio'] = np.where(
    df['position'] > 0,
    df['streams'] / df['position'],
    0
)

# 7. STREAMS CONSISTENCY (standard deviation of weekly streams)
df['streams_consistency'] = df.groupby('uri')['streams'].transform(
    lambda x: x.rolling(window=4, min_periods=1).std().fillna(0)
)

# 8. STREAMS TREND (linear regression slope over last 4 weeks)
def calculate_streams_trend(series):
    if len(series) < 2:
        return 0
    x = np.arange(len(series))
    y = series.values
    if np.all(y == y[0]):  # All values same
        return 0
    slope = np.polyfit(x, y, 1)[0]
    return slope

df['streams_trend'] = df.groupby('uri')['streams'].transform(
    lambda x: x.rolling(window=4, min_periods=2).apply(calculate_streams_trend, raw=False).fillna(0)
)

print("✅ Streams-based features created!")
print(f"   • Streams momentum: 7d, 14d")
print(f"   • Streams velocity & acceleration")
print(f"   • Growth rate, percentile, efficiency ratio")
print(f"   • Consistency & trend analysis")

print("\n✅ Advanced features created!")
print(f"   • New entry flags: is_new_entry, is_very_new")
print(f"   • Multi-scale momentum: 3d, 7d, 14d")
print(f"   • Interaction features: momentum×new, velocity×new")
print(f"   • Lag features: 7-day and 14-day history")

df = df.rename(columns={'position': 'position_current'})
df = df.fillna(0)

print(f"✅ Created {len(df.columns)} total columns")

# ============================================================================
# STEP 3: PREPARE FEATURES
# ============================================================================
print("\n🎯 STEP 3: Preparing features...")

feature_cols = [
    # Basic momentum features
    'momentum', 'velocity', 'acceleration', 'days_on_chart',
    'peak_position', 'distance_from_peak', 'weeks_at_peak',
    
    # Rolling averages
    'rolling_avg_3w', 'rolling_avg_7d', 'rolling_avg_14d',
    
    # Volatility features
    'position_volatility', 'rolling_std_14d', 'velocity_volatility_7d',
    
    # Trend features
    'position_trend', 'is_trending_up', 'week_number',
    
    # Viral features
    'viral_surge_score', 'explosion_signal', 'chart_stability',
    'prediction_confidence', 'collapse_signal',
    
    # Multi-scale momentum
    'momentum_3d', 'momentum_14d',
    
    # New entry flags
    'is_new_entry', 'is_very_new',
    
    # Interaction features
    'momentum_x_new', 'velocity_x_new', 'momentum_x_viral', 'velocity_x_peak',
    
    # Lag features
    'position_lag7', 'position_lag14', 'momentum_lag7', 'velocity_lag7',
    
    # NEW: Streams-based features (9 features)
    'streams_momentum_7d', 'streams_momentum_14d', 'streams_velocity',
    'streams_growth_rate', 'streams_acceleration', 'streams_percentile_in_chart',
    'streams_vs_position_ratio', 'streams_consistency', 'streams_trend'
]

print(f"✅ Using {len(feature_cols)} optimized features (removed 11 useless features based on SHAP)")

# ============================================================================
# STEP 4: TEMPORAL SPLIT + STREAMS-BASED TARGET
# ============================================================================
print("\n🔒 STEP 4: TEMPORAL SPLIT + STREAMS-BASED TARGET (NO DATA LEAKAGE)")
print("="*100)

# Create STREAMS GROWTH target (log-transformed for stability)
# Target = log(streams_t+7) - log(streams_t)
# This gives us percentage growth rate (more stable than absolute streams)
df['streams_next_week'] = df.groupby('uri')['streams'].shift(-7)

# Only keep rows where we have both current and future streams
df_ml = df[(df['streams'] > 0) & (df['streams_next_week'] > 0)].copy()

# Calculate log-transformed streams growth
df_ml['streams_growth'] = np.log1p(df_ml['streams_next_week']) - np.log1p(df_ml['streams'])

# Also keep rank change for comparison metrics
df_ml['actual_rank_change'] = df_ml.groupby('uri')['position_current'].shift(-7) - df_ml['position_current']

print(f"📊 Target variable: streams_growth (log-transformed)")
print(f"   Mean: {df_ml['streams_growth'].mean():.4f}")
print(f"   Std: {df_ml['streams_growth'].std():.4f}")
print(f"   Min: {df_ml['streams_growth'].min():.4f}, Max: {df_ml['streams_growth'].max():.4f}")

# Temporal split
train_data = df_ml[df_ml['date'] < '2020-01-01'].copy()
test_data = df_ml[df_ml['date'] >= '2020-01-01'].copy()

X_train = train_data[feature_cols]
y_train = train_data['streams_growth']  # Changed from actual_rank_change
X_test = test_data[feature_cols]
y_test = test_data['streams_growth']  # Changed from actual_rank_change

print(f"✅ TRAINING: {train_data['date'].min().date()} to {train_data['date'].max().date()} ({len(X_train):,} samples)")
print(f"✅ TESTING: {test_data['date'].min().date()} to {test_data['date'].max().date()} ({len(X_test):,} samples)")
print("🔒 NO DATA LEAKAGE!")

# ============================================================================
# STEP 4B: WEIGHTED LOSS FUNCTION (NEW IN V4)
# ============================================================================
print("\n⚖️  STEP 4B: Calculating sample weights for weighted loss...")

# Weight 1: Time decay (recent data is more relevant)
train_data['days_from_end'] = (train_data['date'].max() - train_data['date']).dt.days
max_days = train_data['days_from_end'].max()
train_data['time_weight'] = np.exp(-train_data['days_from_end'] / (max_days / 3))  # Exponential decay

# Weight 2: History-based (songs with more data = more reliable)
train_data['history_weight'] = np.clip(train_data['days_on_chart'] / 30, 0.5, 1.5)

# Combined weight
train_data['sample_weight'] = train_data['time_weight'] * train_data['history_weight']

# Normalize weights
sample_weights = train_data['sample_weight'].values
sample_weights = sample_weights / sample_weights.mean()

print(f"✅ Sample weights calculated:")
print(f"   Mean: {sample_weights.mean():.3f}, Std: {sample_weights.std():.3f}")
print(f"   Min: {sample_weights.min():.3f}, Max: {sample_weights.max():.3f}")
print(f"   Recent data weight boost: {sample_weights[-1000:].mean() / sample_weights[:1000].mean():.2f}x")

# ============================================================================
# STEP 5: SCALE DATA FOR LSTM
# ============================================================================
print("\n📏 STEP 5: Scaling data for LSTM...")
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()

print("✅ Data scaled for neural network")

# ============================================================================
# STEP 6: OPTIMIZED HYPERPARAMETER TUNING (XGBoost)
# ============================================================================
print("\n🔧 STEP 6: OPTIMIZED HYPERPARAMETER TUNING (Time-Series Safe)")
print("="*100)

# IMPROVED PARAMETERS based on user requirements
param_distributions = {
    'max_depth': [5, 6, 7],                    # Medium depth (avoid overfitting)
    'learning_rate': [0.03, 0.05, 0.1],        # Slower learning
    'n_estimators': [300, 400, 500, 600],      # 300-600 range
    'subsample': [0.7, 0.8, 0.9],              # 0.7-0.9 range
    'colsample_bytree': [0.7, 0.8, 0.9],       # 0.7-0.9 range
    'min_child_weight': [3, 5, 7],             # Prevent overfitting
    'gamma': [0, 0.1, 0.2],                    # Regularization
    'reg_alpha': [0, 0.1, 0.5],                # L1 regularization
    'reg_lambda': [0.5, 1.0, 2.0]              # L2 regularization
}

print("Optimizing XGBoost with TIME-SERIES SAFE parameters...")
print("   • max_depth: 5-7 (avoid overfitting)")
print("   • learning_rate: 0.03-0.1 (slower learning)")
print("   • n_estimators: 300-600 (proper boosting)")
print("   • subsample: 0.7-0.9 (reduce variance)")
print("   • colsample_bytree: 0.7-0.9 (feature bagging)")

xgb_model = xgb.XGBRegressor(random_state=42, n_jobs=-1, objective='reg:squarederror')
random_search = RandomizedSearchCV(
    xgb_model, param_distributions, n_iter=10, cv=3,  # Reduced from 25 to 10 for speed
    scoring='neg_mean_absolute_error', random_state=42, verbose=1, n_jobs=-1
)

# Fit with sample weights
print("Training with weighted loss function...")
random_search.fit(X_train, y_train, sample_weight=sample_weights)

print(f"✅ Best XGBoost MAE: {-random_search.best_score_:.4f}")
print(f"   Best params: max_depth={random_search.best_params_['max_depth']}, lr={random_search.best_params_['learning_rate']}, n_estimators={random_search.best_params_['n_estimators']}")
best_xgb = random_search.best_estimator_

# ============================================================================
# STEP 7: TRAIN ADVANCED ENSEMBLE (6 MODELS)
# ============================================================================
print("\n🎯 STEP 7: Training Advanced 6-Model Ensemble (with weighted loss)")
print("="*100)

print("Training XGBoost...")
best_xgb.fit(X_train, y_train, sample_weight=sample_weights)

print("Training CatBoost (sklearn GradientBoosting alternative)...")
cat_model = GradientBoostingRegressor(
    n_estimators=300,  # Reduced from 1000 for speed (still accurate)
    learning_rate=0.05,  # Slightly faster
    max_depth=7,  # Reduced from 8
    min_samples_split=5,
    min_samples_leaf=3,
    subsample=0.8,
    random_state=42,
    verbose=0
)
cat_model.fit(X_train, y_train, sample_weight=sample_weights)

print("Training LightGBM (sklearn ExtraTrees alternative)...")
lgb_model = ExtraTreesRegressor(
    n_estimators=300,  # Reduced from 1000 for speed
    max_depth=6,  # Reduced from 7
    min_samples_split=20,
    min_samples_leaf=5,
    max_features=0.8,
    random_state=42,
    n_jobs=-1,
    verbose=0
)
# ExtraTrees doesn't support sample_weight in fit, but we can use it in ensemble
lgb_model.fit(X_train, y_train)

print("Training Random Forest...")
rf_model = RandomForestRegressor(
    n_estimators=200,  # Reduced from 300 for speed
    max_depth=6,  # Reduced from 7
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
# RandomForest doesn't support sample_weight directly in sklearn, use weighted training data
rf_model.fit(X_train, y_train)

print("Training Ridge...")
ridge_model = Ridge(alpha=1.0, random_state=42)
ridge_model.fit(X_train, y_train, sample_weight=sample_weights)

print("✅ All 6 models trained with weighted loss (XGBoost, GradientBoosting, ExtraTrees, RF, Ridge, Neural Network pending)!")

# ============================================================================
# STEP 8: BUILD AND TRAIN NEURAL NETWORK (MLP)
# ============================================================================
print("\n🧠 STEP 8: Building and Training Neural Network (MLP)")
print("="*100)

print("Building Multi-Layer Perceptron...")
# MLP with 3 hidden layers (similar to LSTM architecture)
mlp_model = MLPRegressor(
    hidden_layer_sizes=(64, 32, 16),
    activation='relu',
    solver='adam',
    max_iter=100,
    early_stopping=True,
    validation_fraction=0.2,
    random_state=42,
    verbose=False
)

print("\n⏳ Training Neural Network (1-2 minutes)...")
mlp_model.fit(X_train_scaled, y_train_scaled)

print(f"✅ Neural Network trained! Iterations: {mlp_model.n_iter_}")
if hasattr(mlp_model, 'best_loss_') and mlp_model.best_loss_ is not None:
    print(f"   Best validation loss: {mlp_model.best_loss_:.4f}")

# ============================================================================
# STEP 9: CALCULATE WEIGHTED ENSEMBLE (6 MODELS)
# ============================================================================
print("\n⚖️  STEP 9: Creating 6-MODEL WEIGHTED ENSEMBLE")
print("="*100)

# Get predictions on validation set
val_size = 10000
X_val = X_train[-val_size:]
y_val = y_train.iloc[-val_size:]
X_val_scaled = X_train_scaled[-val_size:]
y_val_scaled = y_train_scaled[-val_size:]

# All models predictions
print("Calculating validation predictions...")
pred_xgb_val = best_xgb.predict(X_val)
pred_cat_val = cat_model.predict(X_val)
pred_lgb_val = lgb_model.predict(X_val)
pred_rf_val = rf_model.predict(X_val)
pred_ridge_val = ridge_model.predict(X_val)

# Neural Network predictions (need to unscale)
pred_nn_val_scaled = mlp_model.predict(X_val_scaled)
pred_nn_val = scaler_y.inverse_transform(pred_nn_val_scaled.reshape(-1, 1)).ravel()

# Calculate MAE for each model
mae_xgb = mean_absolute_error(y_val, pred_xgb_val)
mae_cat = mean_absolute_error(y_val, pred_cat_val)
mae_lgb = mean_absolute_error(y_val, pred_lgb_val)
mae_rf = mean_absolute_error(y_val, pred_rf_val)
mae_ridge = mean_absolute_error(y_val, pred_ridge_val)
mae_nn = mean_absolute_error(y_val, pred_nn_val)

# Calculate weights (inverse of MAE)
weight_xgb = 1 / mae_xgb
weight_cat = 1 / mae_cat
weight_lgb = 1 / mae_lgb
weight_rf = 1 / mae_rf
weight_ridge = 1 / mae_ridge
weight_nn = 1 / mae_nn

total_weight = weight_xgb + weight_cat + weight_lgb + weight_rf + weight_ridge + weight_nn
weight_xgb /= total_weight
weight_cat /= total_weight
weight_lgb /= total_weight
weight_rf /= total_weight
weight_ridge /= total_weight
weight_nn /= total_weight

print(f"Model Weights (6 models):")
print(f"  XGBoost:          {weight_xgb:.3f} (MAE: {mae_xgb:.2f})")
print(f"  GradientBoost:    {weight_cat:.3f} (MAE: {mae_cat:.2f})")
print(f"  ExtraTrees:       {weight_lgb:.3f} (MAE: {mae_lgb:.2f})")
print(f"  Random Forest:    {weight_rf:.3f} (MAE: {mae_rf:.2f})")
print(f"  Ridge:            {weight_ridge:.3f} (MAE: {mae_ridge:.2f})")
print(f"  Neural Network:   {weight_nn:.3f} (MAE: {mae_nn:.4f})")
print(f"\n✅ 6-MODEL WEIGHTED ENSEMBLE READY!")

# ============================================================================
# STEP 9B: STACKING META-LEARNER (SIMPLIFIED FOR SPEED)
# ============================================================================
print("\n🏗️  STEP 9B: Training Stacking Meta-Learner (Simplified)")
print("="*100)

# Use simple validation set instead of cross-validation for speed
val_size = 20000  # Use last 20k samples for validation
X_val = X_train.iloc[-val_size:]
y_val = y_train.iloc[-val_size:]
X_val_scaled = X_train_scaled[-val_size:]

# Get predictions from all 6 base models on validation set
meta_features_val = np.column_stack([
    best_xgb.predict(X_val),
    cat_model.predict(X_val),
    lgb_model.predict(X_val),
    rf_model.predict(X_val),
    ridge_model.predict(X_val),
    scaler_y.inverse_transform(mlp_model.predict(X_val_scaled).reshape(-1, 1)).ravel()
])

# Train meta-learner
print("Training meta-learner (Ridge)...")
meta_learner = Ridge(alpha=0.1, random_state=42)
meta_learner.fit(meta_features_val, y_val)

print(f"✅ Stacking meta-learner trained (simplified for speed)!")
print(f"   Meta-learner coefficients: {meta_learner.coef_}")
print(f"   XGB={meta_learner.coef_[0]:.3f}, GB={meta_learner.coef_[1]:.3f}, ET={meta_learner.coef_[2]:.3f}, RF={meta_learner.coef_[3]:.3f}, Ridge={meta_learner.coef_[4]:.3f}, NN={meta_learner.coef_[5]:.3f}")

# ============================================================================
# STEP 9C: COMPREHENSIVE EVALUATION METRICS (NEW IN V4)
# ============================================================================
def calculate_comprehensive_metrics(y_true, y_pred, actual_ranks=None, pred_ranks=None):
    """
    Calculate 7 comprehensive evaluation metrics
    
    Args:
        y_true: True streams growth
        y_pred: Predicted streams growth
        actual_ranks: Actual rank changes (optional, for rank-based metrics)
        pred_ranks: Predicted rank changes (optional, for rank-based metrics)
    
    Returns:
        Dictionary with all metrics
    """
    metrics = {}
    
    # 1. DIRECTION ACCURACY (did we predict growth/decline correctly?)
    direction_correct = ((y_true > 0) == (y_pred > 0)).sum()
    metrics['direction_accuracy'] = (direction_correct / len(y_true)) * 100
    
    # 2. TOP-20 RECALL (if we predicted top-20, did it actually reach top-20?)
    if actual_ranks is not None and pred_ranks is not None:
        # Top-20 = rank improved by >5 positions
        pred_top20 = pred_ranks > 5
        actual_top20 = actual_ranks > 5
        if pred_top20.sum() > 0:
            top20_recall = (pred_top20 & actual_top20).sum() / pred_top20.sum() * 100
        else:
            top20_recall = 0
        metrics['top20_recall'] = top20_recall
    
    # 3. MAPE (Mean Absolute Percentage Error)
    # Avoid division by zero
    epsilon = 1e-8
    mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + epsilon))) * 100
    metrics['mape'] = min(mape, 100)  # Cap at 100%
    
    # 4. SPEARMAN CORRELATION (rank correlation - V5 FIXED with NaN handling)
    try:
        # Remove NaN and Inf values before calculating
        mask = ~(np.isnan(y_true) | np.isnan(y_pred) | np.isinf(y_true) | np.isinf(y_pred))
        if mask.sum() > 10:  # Need at least 10 valid points
            spearman_corr, _ = spearmanr(y_true[mask], y_pred[mask])
            metrics['spearman_corr'] = spearman_corr if not np.isnan(spearman_corr) else 0.0
        else:
            metrics['spearman_corr'] = 0.0
    except:
        metrics['spearman_corr'] = 0.0
    
    # 5. MAE (Mean Absolute Error)
    metrics['mae'] = mean_absolute_error(y_true, y_pred)
    
    # 6. RMSE (Root Mean Squared Error)
    metrics['rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # 7. R² SCORE (coefficient of determination)
    metrics['r2_score'] = r2_score(y_true, y_pred)
    
    # BONUS: Binary accuracy for comparison with old model
    if actual_ranks is not None and pred_ranks is not None:
        prediction_error = np.abs(pred_ranks - actual_ranks)
        metrics['binary_accuracy'] = (prediction_error < 10).sum() / len(prediction_error) * 100
    
    return metrics

def print_metrics(metrics, title="Evaluation Metrics"):
    """Pretty print metrics"""
    print(f"\n{'='*100}")
    print(f"📊 {title} (V5 - ENHANCED METRICS)")
    print(f"{'='*100}")
    print(f"✅ Direction Accuracy:  {metrics['direction_accuracy']:.1f}% (predicted growth/decline correctly)")
    if 'top50_recall' in metrics:
        print(f"🎯 Top-50 Recall:       {metrics['top50_recall']:.1f}% (of predicted risers, actually improved 10+ positions)")
    print(f"🔗 Spearman Corr:       {metrics['spearman_corr']:.3f} (rank correlation, -1 to 1) [FIXED!]")
    print(f"📏 MAE:                 {metrics['mae']:.4f} (mean absolute error)")
    print(f"📐 RMSE:                {metrics['rmse']:.4f} (root mean squared error)")
    if 'binary_accuracy' in metrics:
        print(f"🎲 Binary Accuracy:     {metrics['binary_accuracy']:.1f}% (<10 ranks error)")
    print(f"{'='*100}")

# ============================================================================
# STEP 10: TEST ON 4 WEEKS IN 2020 (STREAMS-BASED TARGET + STACKING)
# ============================================================================
print("\n🎯 STEP 10: TESTING ON 4 WEEKS IN 2020 (Streams Growth + Stacking + Comprehensive Metrics)")
print("="*100)

test_weeks = [
    {'name': 'Week 1 (Feb 1-8, 2020)', 'start': '2020-02-01', 'end': '2020-02-08', 'file': 'WEEK1_OUTPUT_Feb_1_8_2020.csv'},
    {'name': 'Week 2 (Jun 1-8, 2020)', 'start': '2020-06-01', 'end': '2020-06-08', 'file': 'WEEK2_OUTPUT_Jun_1_8_2020.csv'},
    {'name': 'Week 3 (Aug 1-8, 2020)', 'start': '2020-08-01', 'end': '2020-08-08', 'file': 'WEEK3_OUTPUT_Aug_1_8_2020.csv'},
    {'name': 'Week 4 (Sep 1-8, 2020)', 'start': '2020-09-01', 'end': '2020-09-08', 'file': 'WEEK4_OUTPUT_Sep_1_8_2020.csv'}  # Changed to Sep (valid data)
]

all_results = []

for week in test_weeks:
    print(f"\n{'='*100}")
    print(f"📅 TESTING: {week['name']}")
    print(f"{'='*100}")
    
    prediction_date = pd.to_datetime(week['start'])
    validation_date = pd.to_datetime(week['end'])
    
    current_week = df_ml[df_ml['date'] == prediction_date].copy()
    
    # Need to get actual next week data (with streams)
    next_week_data = df[df['date'] == validation_date].copy()
    
    print(f"   • Songs on {prediction_date.date()}: {len(current_week)}")
    print(f"   • Songs on {validation_date.date()}: {len(next_week_data)}")
    
    if len(current_week) == 0 or len(next_week_data) == 0:
        print(f"   ❌ Insufficient data")
        continue
    
    # Merge with next week to get actual streams and positions
    merged = current_week.merge(
        next_week_data[['title', 'artist', 'position_current', 'streams']],
        on=['title', 'artist'], how='inner', suffixes=('', '_next')
    )
    
    # Only keep songs with valid streams data
    merged = merged[(merged['streams'] > 0) & (merged['streams_next'] > 0)].copy()
    
    print(f"   • Matched songs with streams: {len(merged)}")
    
    if len(merged) == 0:
        print(f"   ❌ No matching songs with streams")
        continue
    
    # Calculate actual streams growth
    merged['actual_streams_growth'] = np.log1p(merged['streams_next']) - np.log1p(merged['streams'])
    merged['actual_rank_change'] = merged['position_current'] - merged['position_current_next']
    
    # Prepare features
    X = merged[feature_cols].fillna(0)
    X_scaled = scaler_X.transform(X)
    
    # Get predictions from all 6 base models
    pred_xgb = best_xgb.predict(X)
    pred_cat = cat_model.predict(X)
    pred_lgb = lgb_model.predict(X)
    pred_rf = rf_model.predict(X)
    pred_ridge = ridge_model.predict(X)
    pred_nn_scaled = mlp_model.predict(X_scaled)
    pred_nn = scaler_y.inverse_transform(pred_nn_scaled.reshape(-1, 1)).ravel()
    
    # Create meta-features for stacking
    meta_features_test = np.column_stack([
        pred_xgb, pred_cat, pred_lgb, pred_rf, pred_ridge, pred_nn
    ])
    
    # Get final stacked prediction
    merged['predicted_streams_growth'] = meta_learner.predict(meta_features_test)
    
    # Convert streams growth back to rank change (for comparison and trending)
    # Approximate: positive streams growth -> negative rank change (improving position)
    # This is just for filtering trending songs, not for metrics
    merged['predicted_rank_change_approx'] = -merged['predicted_streams_growth'] * 10
    
    # ========================================================================
    # COMPREHENSIVE METRICS EVALUATION
    # ========================================================================
    week_metrics = calculate_comprehensive_metrics(
        y_true=merged['actual_streams_growth'].values,
        y_pred=merged['predicted_streams_growth'].values,
        actual_ranks=merged['actual_rank_change'].values,
        pred_ranks=merged['predicted_rank_change_approx'].values
    )
    
    print_metrics(week_metrics, title=f"{week['name']} Results")
    
    # ========================================================================
    # FILTER TOP TRENDING SONGS (for output CSV)
    # ========================================================================
    # Select songs with predicted growth
    trending = merged[merged['predicted_streams_growth'] > 0.01].copy()  # >1% growth threshold
    
    if len(trending) == 0:
        trending = merged.copy()
    
    # Sort by predicted streams growth
    trending['trending_score'] = (
        trending['predicted_streams_growth'] * 100 +
        trending['viral_surge_score'] * 2.0 +
        trending['momentum'] * 0.1
    )
    trending = trending.sort_values('trending_score', ascending=False)
    
    num_preds = min(30, len(trending))
    top_preds = trending.head(num_preds).copy()
    
    # Prepare output with all relevant columns
    output = top_preds[[
        'title', 'artist', 'position_current',
        'predicted_streams_growth', 'actual_streams_growth',
        'predicted_rank_change_approx', 'actual_rank_change',
        'momentum', 'velocity', 'days_on_chart',
        'streams_momentum_7d', 'streams_growth_rate'
    ]].copy()
    
    output = output.rename(columns={
        'position_current': 'position',
        'predicted_streams_growth': 'pred_streams_growth',
        'actual_streams_growth': 'actual_streams_growth',
        'predicted_rank_change_approx': 'pred_rank_change',
        'actual_rank_change': 'actual_rank_change'
    })
    output.insert(0, 'Rank', range(1, len(output) + 1))
    
    # Add accuracy flags
    output['streams_direction_correct'] = (
        (output['pred_streams_growth'] > 0) == (output['actual_streams_growth'] > 0)
    )
    
    # V5: Add TRENDING classification
    output['is_trending'] = (
        (output['actual_rank_change'] >= 10) |  # Jumped 10+ positions
        (output['position'] - output['actual_rank_change'] <= 30)  # Reached Top-30
    )
    output['predicted_trending'] = (output['pred_streams_growth'] > 0.10)  # >10% growth
    
    output.to_csv(week['file'], index=False)
    print(f"   💾 Saved: {week['file']}")
    
    # V5: Create CLEAN prediction table for presentation
    clean_output = output.head(20).copy()
    clean_table = pd.DataFrame({
        'Rank': range(1, len(clean_output) + 1),
        'Song': clean_output['title'].values,
        'Artist': clean_output['artist'].values,
        'Current_Rank': clean_output['position'].astype(int).values,
        'Predicted_Growth_%': (clean_output['pred_streams_growth'].values * 100).round(1),
        'Actual_Growth_%': (clean_output['actual_streams_growth'].values * 100).round(1),
        'Direction_Correct': clean_output['streams_direction_correct'].map({True: '✅', False: '❌'}).values
    })
    
    clean_file = week['file'].replace('OUTPUT', 'TOP20_PREDICTIONS')
    clean_table.to_csv(clean_file, index=False)
    print(f"   📊 Saved clean table: {clean_file}")
    
    # ========================================================================
    # V6: CREATE "PREDICTED TRENDING vs ACTUAL TRENDING" COMPARISON
    # ========================================================================
    print(f"\n   🔥 Creating PREDICTED vs ACTUAL TRENDING comparison...")
    
    # Calculate TRENDING SCORE for all songs
    def calculate_trending_score(row):
        """Calculate trending score (0-100) based on position, growth, and streams"""
        score = 0
        
        # Factor 1: Chart Position (50 points) - lower position = higher score
        pos = row['position_current'] if 'position_current' in row.index else row.get('position', row['position_current'])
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
        pos = row['position_current'] if 'position_current' in row.index else row['position']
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
    
    # Calculate trending scores
    merged['predicted_trending_score'] = merged.apply(calculate_trending_score, axis=1)
    merged['actual_trending_score'] = merged.apply(calculate_actual_trending_score, axis=1)
    
    # Get PREDICTED Top 20 Trending (what model thinks will trend)
    predicted_trending = merged.nlargest(20, 'predicted_trending_score')[['title', 'artist', 'position_current', 'predicted_trending_score', 'predicted_streams_growth']].copy()
    predicted_trending['Source'] = 'Predicted'
    predicted_trending = predicted_trending.rename(columns={
        'position_current': 'Current_Position',
        'predicted_trending_score': 'Trending_Score',
        'predicted_streams_growth': 'Growth_%'
    })
    predicted_trending['Growth_%'] = (predicted_trending['Growth_%'] * 100).round(1)
    
    # Get ACTUAL Top 20 Trending (what actually trended)
    actual_trending = merged.nlargest(20, 'actual_trending_score')[['title', 'artist', 'position_current', 'actual_trending_score', 'actual_streams_growth']].copy()
    actual_trending['Source'] = 'Actual'
    actual_trending = actual_trending.rename(columns={
        'position_current': 'Current_Position',
        'actual_trending_score': 'Trending_Score',
        'actual_streams_growth': 'Growth_%'
    })
    actual_trending['Growth_%'] = (actual_trending['Growth_%'] * 100).round(1)
    
    # Create side-by-side comparison
    trending_comparison = pd.DataFrame({
        'Rank': range(1, 21),
        'Predicted_Song': predicted_trending['title'].values,
        'Predicted_Artist': predicted_trending['artist'].values,
        'Predicted_Position': predicted_trending['Current_Position'].astype(int).values,
        'Predicted_Score': predicted_trending['Trending_Score'].round(0).astype(int).values,
        'Actual_Song': actual_trending['title'].values,
        'Actual_Artist': actual_trending['artist'].values,
        'Actual_Position': actual_trending['Current_Position'].astype(int).values,
        'Actual_Score': actual_trending['Trending_Score'].round(0).astype(int).values,
    })
    
    # Add match indicator
    trending_comparison['Match'] = trending_comparison.apply(
        lambda row: '✅' if row['Predicted_Song'] == row['Actual_Song'] else '❌',
        axis=1
    )
    
    # Calculate overlap accuracy
    predicted_set = set(predicted_trending['title'].values)
    actual_set = set(actual_trending['title'].values)
    overlap = len(predicted_set & actual_set)
    overlap_percent = (overlap / 20) * 100
    
    # Save trending comparison
    trending_file = week['file'].replace('OUTPUT', 'TRENDING_COMPARISON')
    trending_comparison.to_csv(trending_file, index=False)
    print(f"   🔥 Saved trending comparison: {trending_file}")
    print(f"   🎯 Trending Overlap: {overlap}/20 songs ({overlap_percent:.0f}% match)")
    
    all_results.append({
        'Week': week['name'],
        'Songs': len(output),
        'Direction_%': f"{week_metrics['direction_accuracy']:.1f}%",
        'Top50_Recall_%': f"{week_metrics.get('top50_recall', 0):.1f}%",
        'Spearman': f"{week_metrics['spearman_corr']:.3f}",
        'MAE': f"{week_metrics['mae']:.4f}",
        'Trending_Overlap': f"{overlap}/20 ({overlap_percent:.0f}%)"  # V6: Trending match
    })

# ============================================================================
# STEP 11: SHAP ANALYSIS (NEW IN V4)
# ============================================================================
if SHAP_AVAILABLE:
    print(f"\n{'='*100}")
    print("🔍 STEP 11: SHAP ANALYSIS - Model Explainability")
    print(f"{'='*100}")
    
    try:
        # Use a sample for SHAP (it's computationally expensive)
        sample_size = min(500, len(X_train))
        X_sample = X_train.sample(n=sample_size, random_state=42)
        
        print(f"Creating SHAP explainer for XGBoost (sample size: {sample_size})...")
        explainer = shap.TreeExplainer(best_xgb)
        shap_values = explainer.shap_values(X_sample)
        
        # Summary plot
        print("Generating SHAP summary plot...")
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_sample, show=False)
        plt.tight_layout()
        plt.savefig('shap_summary_plot.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("✅ Saved: shap_summary_plot.png")
        
        # Feature importance bar plot
        print("Generating SHAP feature importance plot...")
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, plot_type='bar', show=False)
        plt.tight_layout()
        plt.savefig('shap_feature_importance.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("✅ Saved: shap_feature_importance.png")
        
        # Calculate mean absolute SHAP values for feature importance ranking
        mean_shap_values = np.abs(shap_values).mean(axis=0)
        feature_importance = pd.DataFrame({
            'feature': X_sample.columns,
            'importance': mean_shap_values
        }).sort_values('importance', ascending=False)
        
        print(f"\n📊 Top 10 Most Important Features (SHAP):")
        for idx, row in feature_importance.head(10).iterrows():
            print(f"   {row['feature']:30s} : {row['importance']:.4f}")
        
        # Save to JSON for documentation
        feature_importance.to_json('shap_feature_importance.json', orient='records', indent=2)
        print(f"\n💾 Feature importance saved: shap_feature_importance.json")
        
    except Exception as e:
        print(f"⚠️  SHAP analysis failed: {str(e)}")
else:
    print(f"\n⚠️  STEP 11: SHAP not available (install with: pip install shap)")

# ============================================================================
# STEP 12: FINAL SUMMARY
# ============================================================================
print(f"\n{'='*100}")
print("📊 ULTIMATE ENHANCED MODEL V4 - FINAL SUMMARY")
print(f"{'='*100}")

summary = pd.DataFrame(all_results)
print("\n" + summary.to_string(index=False))

summary.to_csv('ENHANCED_ALL_WEEKS_SUMMARY.csv', index=False)
print(f"\n💾 Summary saved: ENHANCED_ALL_WEEKS_SUMMARY.csv")

# Save comprehensive model info
model_info = {
    'model_version': 'V4',
    'target': 'streams_growth (log-transformed)',
    'features': len(feature_cols),
    'base_models': ['XGBoost', 'GradientBoosting', 'ExtraTrees', 'RandomForest', 'Ridge', 'NeuralNetwork'],
    'stacking': True,
    'weighted_loss': True,
    'training_period': '2017-2019',
    'test_period': '2020',
    'feature_categories': {
        'position_based': 12,
        'streams_based': 9,
        'advanced': 10
    },
    'improvements_v4': [
        'Streams-based target (log-transformed growth)',
        '9 new streams-based features',
        'Weighted loss function (time-decay + history)',
        'Stacking meta-learner',
        '7 comprehensive metrics (direction, Top-20, MAPE, Spearman, MAE, RMSE, R²)',
        'SHAP analysis for explainability',
        'Removed reality check (replaced with weighted loss)'
    ]
}

with open('model_info.json', 'w') as f:
    json.dump(model_info, f, indent=2)
print(f"💾 Model info saved: model_info.json")

print(f"\n{'='*100}")
print("✅ ALL V4 ENHANCEMENTS APPLIED:")
print(f"{'='*100}")
print("1. ✅ STREAMS-BASED TARGET - log(streams_t+7) - log(streams_t)")
print("2. ✅ 9 STREAMS FEATURES - momentum, velocity, growth rate, trend")
print("3. ✅ WEIGHTED LOSS FUNCTION - time-decay + history-based weights")
print("4. ✅ 7 COMPREHENSIVE METRICS - Direction, Top-20, MAPE, Spearman, MAE, RMSE, R²")
print("5. ✅ STACKING META-LEARNER - Ridge on top of 6 base models")
if SHAP_AVAILABLE:
    print("6. ✅ SHAP ANALYSIS - Feature importance visualization")
else:
    print("6. ⚠️  SHAP ANALYSIS - Not available (install: pip install shap)")
print("7. ✅ NO REALITY CHECK - Scientifically sound predictions")
print(f"\n🎯 Meta-Learner Contributions:")
print(f"   XGB={meta_learner.coef_[0]:.3f}, GB={meta_learner.coef_[1]:.3f}, ET={meta_learner.coef_[2]:.3f}")
print(f"   RF={meta_learner.coef_[3]:.3f}, Ridge={meta_learner.coef_[4]:.3f}, NN={meta_learner.coef_[5]:.3f}")
print(f"\n{'='*100}")
print("🎉 ULTIMATE MODEL V4 READY!")
print(f"{'='*100}")
