# SUA Outsmarting Outbreaks Challenge

## 🏆 Competition Overview
- **Competition Name**: [SUA Outsmarting Outbreaks Challenge](https://zindi.africa/competitions/outsmarting-outbreaks-challenge)
- **Host**: Zindi Africa
- **Organizer**: Sokoine University of Agriculture (SUA) in partnership with IRCAI and AWS
- **Final Rank**: 66th out of 395 teams (Top 17%)
- **Final Score (MAE)**: 7.622641509

## Business Problem
In Tanzania, climate-sensitive waterborne diseases such as typhoid, amoebiasis, diarrhoea, schistosomiasis, and intestinal worms pose significant health risks, particularly for vulnerable populations like women and children. These diseases are exacerbated by poor water quality, inadequate sanitation, and changing climate patterns. The challenge aimed to develop a machine learning model that can predict outbreaks of these diseases using integrated datasets to enable timely interventions and optimize resource allocation.

**Evaluation Metric**: The model's performance was evaluated using Mean Absolute Error (MAE).

## 📁 Repository Structure
```
├── SUA.ipynb # Main solution code
├── Train.csv # Training data (2019-2022)
├── Test.csv # Test data (2023)
├── toilets.csv # Toilet quality data
├── waste_management.csv # Waste management data
├── water_sources.csv # Water sources data
└── README.md # This file
```


## 🧠 Solution Approach
This solution employs a sophisticated geospatial-temporal approach combined with LightGBM to predict disease outbreaks across Tanzanian health facilities.

### 1. Data Preprocessing & Feature Engineering
- **Data Integration**: Combined multiple datasets including hospital records, toilet quality, waste management, and water sources data
- **Geospatial Matching**: Implemented a custom nearest-neighbor algorithm using cKDTree to find the closest relevant facilities (toilets, waste sites, water sources) for each hospital based on both location and time
- **Temporal Alignment**: Ensured data alignment by matching records from the same year and month, with fallback to temporally closest available data
- **Aggregation**: Grouped hospital data by key columns (ID, Location, Disease, Month, Year, etc.) and took the maximum Total value to handle duplicates

### 2. Feature Engineering Strategy
- **Spatio-temporal Features**: Created composite location identifiers by combining latitude and longitude coordinates
- **Cross-dataset Linking**: Established relationships between hospitals and nearby infrastructure using advanced geospatial queries
- **Categorical Encoding**: Converted object-type columns to category dtype for efficient handling by LightGBM

### 3. Model Architecture: LightGBM Regressor
The core model is a LightGBM Regressor optimized for the MAE objective:

```
model = LGBMRegressor(
    objective='mae',
    n_estimators=100000,
    learning_rate=0.01,
    random_state=42,
    boost_from_average=True
)
```

### 4. Feature Selection

Strategic removal of redundant columns including:
- Direct identifiers and linking columns (toilet_Month_Year_lat_lon, waste_Month_Year_lat_lon, etc.)
- Temporal columns that could cause data leakage
- Duplicate location information

## 📈 Key Techniques and Insights

- **Geospatial Intelligence:** The custom nearest-neighbor matching algorithm was crucial for creating meaningful features that capture environmental context around each health facility
- **Temporal Consistency:** The time-aware matching ensured that predictions were based on contemporaneous environmental conditions
- **Efficient Categorical Handling:** LightGBM's native support for categorical variables allowed for optimal performance without extensive encoding
- **Early Stopping:** The model was trained with a large number of estimators but utilized early stopping on validation data to prevent overfitting
- **Post-processing:** Predictions were clipped at 0 and rounded to ensure realistic outbreak counts

## 🏅 Final Result

This solution achieved a **Mean Absolute Error of 7.622641509** on the final leaderboard, securing **66th place among 395 participants**.

> **Note:** This solution was developed specifically for the SUA Outsmarting Outbreaks Challenge dataset and leverages unique geospatial-temporal characteristics of the problem. The approach may require significant adaptation for other predictive tasks.