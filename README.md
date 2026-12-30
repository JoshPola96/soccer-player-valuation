# Soccer Player Valuation Analysis

> **Scope** · Coursework from my Data Science & ML internship at Irohub Infotech (2024–25), published here afterwards.

> [!NOTE]
> **Built 2025, corrected and re-run in December 2026** with the library versions on Kaggle.
> The notebook downloads its own data with `kagglehub`, so no path needs changing. [Run it on Kaggle](https://www.kaggle.com/code/joshpeter96/soccer-player-valuation-k-means-and-xgboost) without any setup.

## Overview
This project analyzes and predicts soccer player market values using performance statistics, clustering techniques, and machine learning. The system processes player appearances, club data, and valuation history to provide insights into player segmentation and market value prediction.

## Key Features
- **Data Integration**: Combines player stats, club info, and valuation history
- **Player Segmentation**: K-means clustering identifies 5 distinct player profiles
- **Market Value Prediction**: XGBoost, tuned over 324 settings, explains 62% of the variance in market value on the test split (R² = 0.62, mean error about €2.7 million, on the dataset as of September 2026)
- **Performance Analysis**: Visualizations of key metrics across clusters
- **Custom Predictions**: A function that estimates the value of any player profile you type in

## Technical Implementation
### Data Processing
```python
# Merged multiple datasets (players, appearances, games)
full_players_info = players.merge(appearences, on='player_id')
full_players_info = full_players_info.merge(games[['game_id','season']], on='game_id')

# Calculated age from birth dates
full_players_info['age'] = (today - full_players_info['date_of_birth']).dt.days / 365.25
```

### Clustering Analysis
```mermaid
graph TD
    A[Raw Data] --> B[Feature Selection]
    B --> C[Data Scaling]
    C --> D[Elbow Method]
    D --> E[K-Means Clustering]
    E --> F[Cluster Analysis]
```

### Machine Learning
- XGBoost with early stopping on a validation split
- GridSearchCV for hyperparameter tuning
- Feature importance analysis
- Custom prediction function
