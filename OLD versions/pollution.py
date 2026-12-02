#!/usr/bin/env python
# coding: utf-8

# In[81]:


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# ### Getting the Headcount for the data values by State

# Top 5 states:

# In[82]:


df = pd.read_csv("pollution_2000_2023.csv")
state_counts = df["State"].value_counts()

top_5_states = state_counts.head(5)
print(top_5_states)


# Understanading the Shape:

# In[83]:


#creates a new clean copy of the dataset
df_clean = df.copy()

print(df_clean.shape)
print(df_clean.head())
print(df_clean.info())


# Top cities:

# In[84]:


city_counts = (
    df_clean.groupby(["State", "City"])
    .size()
    .sort_values(ascending=False)
)

print(city_counts.head(20))


# real code BEGINS HERE: 

# In[85]:


states = ["California", "Pennsylvania", "Texas", "Arizona", "New York"]

for state in states:
    state_data = df_clean[df_clean["State"] == state]

    print(f"\n{state}")
    print(state_data["City"].value_counts().head(10))


# In[86]:


cities = [
    ("California", "Los Angeles"),
    ("Pennsylvania", "Philadelphia"),
    ("Texas", "Houston"),
    ("Arizona", "Phoenix"),
    ("New York", "New York")
] #updated top 5 cities within top 5 states


# In[87]:


for state, city in cities:
    subset = df_clean[
        (df_clean["State"] == state) &
        (df_clean["City"] == city)
    ]

    print(f"\n{city}, {state}")
    print("Observations:", len(subset))
    print("Start date:", subset["Date"].min())
    print("End date:", subset["Date"].max())


# ### Actual Preprocessing

# In[88]:


#clean the data and ensure date is correct
df_clean["Date"] = pd.to_datetime(
    df_clean["Date"],
    errors="coerce"
)
print("Invalid dates:", df_clean["Date"].isna().sum())

#remove address and county
df_clean = df_clean.drop(columns=["Address"])
df_clean = df_clean.drop(columns=["County"])


#set timeperiod: 2000 to 2023
start_date = "2000-01-01"
end_date = "2023-06-30"

#clean
df_selected = df_clean[
    (df_clean["Date"] >= start_date) &
    (df_clean["Date"] <= end_date) &
    (
        df_clean[["State", "City"]]
        .apply(tuple, axis=1)
        .isin(cities)
    )
].copy()


# In[89]:


print("Filtered dataset:", df_selected.shape)
print(df_selected.groupby(["State", "City"]).size())


# In[90]:


#checking for missing/incorrect/duplicate values one more time
missing_values = df_selected.isnull().sum()
print(missing_values[missing_values > 0])

missing_percent = (
    df_selected.isnull().mean() * 100
).sort_values(ascending=False)
print(missing_percent)

print("Duplicate rows:", df_selected.duplicated().sum())


# In[91]:


pollutant_columns = [
    "O3 Mean",
    "CO Mean",
    "SO2 Mean",
    "NO2 Mean",
    "O3 AQI",
    "CO AQI",
    "SO2 AQI",
    "NO2 AQI"
]

for col in pollutant_columns:
    df_selected[col] = pd.to_numeric(
        df_selected[col],
        errors="coerce"
    )
print(df_selected[pollutant_columns].describe())


# ### Preforming EDA 

# In[92]:


df_selected["Date"] = pd.to_datetime(df_selected["Date"])

df_selected["Year"] = df_selected["Date"].dt.year


# In[93]:


yearly_pollution = df_selected.groupby(
    ["Year", "City"]
)[["O3 Mean", "CO Mean", "SO2 Mean", "NO2 Mean"]].mean().reset_index()


# In[94]:


print(yearly_pollution.head())
print(yearly_pollution.shape)


# In[95]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

# Create a working copy
eda_df = df_selected.copy()

# Convert Date to datetime
eda_df["Date"] = pd.to_datetime(eda_df["Date"])
df_selected["Date"] = pd.to_datetime(df_selected["Date"])

# Extract date features
eda_df["Year"] = eda_df["Date"].dt.year
eda_df["Month"] = eda_df["Date"].dt.month

# Add the same features to the modeling dataset
df_selected["Year"] = df_selected["Date"].dt.year
df_selected["Month"] = df_selected["Date"].dt.month

# Create seasons
season_map = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Fall", 10: "Fall", 11: "Fall"
}

eda_df["Season"] = eda_df["Month"].map(season_map)

# Define pollutant columns
pollutants = ["O3 Mean", "CO Mean", "SO2 Mean", "NO2 Mean"]

aqi_columns = ["O3 AQI", "CO AQI", "SO2 AQI", "NO2 AQI"]


# ### Line Graphs of MEAN Polution Trends over Year BY City

# In[96]:


yearly_pollution = (
    eda_df.groupby(["Year", "City"])[pollutants]
    .mean()
    .reset_index()
)

fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# Flatten axes so we can loop through them
axes = axes.flatten()

for i, pollutant in enumerate(pollutants):

    sns.lineplot(
        data=yearly_pollution,
        x="Year",
        y=pollutant,
        hue="City",
        marker="o",
        ax=axes[i]
    )

    axes[i].set_title(f"{pollutant} Trends Across Cities")
    axes[i].set_xlabel("Year")
    axes[i].set_ylabel("Average Concentration")

    # Show legend
    axes[i].legend(title="City")

# Adjust spacing
plt.tight_layout()

plt.show()


# ### Correlation between pollutants ad AQI: this can allow us to find which of the pollutants actually impact the Air Quality Index the most

# In[97]:


correlation_columns = pollutants + aqi_columns

correlation = eda_df[correlation_columns].corr()

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1,
    annot_kws={"size": 8}
)

plt.title("Correlation Between Pollutants and AQI", fontsize=11)
plt.tight_layout()
plt.show()


# We can see that CO contributes the most to its corresponding CO AQI incomparison to the other pollutants, but all are still very important and correlate with the AQI

# ### Comparing EACH city's pollutant mean

# In[98]:


fig, axes = plt.subplots(2, 2, figsize=(16, 10))
axes = axes.flatten()

for i, pollutant in enumerate(pollutants):

    sns.boxplot(
        data=eda_df,
        x="City",
        y=pollutant,
        ax=axes[i]
    )

    axes[i].set_title(f"{pollutant} Across Cities")
    axes[i].tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.show()


# -----------------------------------------------------------
# # Baseline Model: Multi-Layer Perceptron (MLP) Regressor
# ### What is MLP?
# Multi-Layer Perceptron (MLP) is a type of Artificial Neural Network (ANN) used to predict continuous numerical values rather than discrete classes
# The model learns weights connecting neurons together and adjusts those weights during training to minimize prediction error.

# ### 1) Create Working Copy for Modeling
# Create a separate copy of the cleaned dataset for modeling. 
# >
# This preserves the original dataset used in the EDA section and allows additional feature engineering to be performed without modifying our previous results.

# In[99]:


# ============================================================
# MLP BASELINE MODEL
# ============================================================
# Create copy
df_model = df_selected.copy()

print(df_model.shape)
df_model.head()


# ### 2) Sort By City and Date
# Sort observations by city and date before creating time-series features.
# >
# Because the goal of this project is to predict next-day AQI, observations must be in chronological order within each city. This ensures that lag features represent information from previous days rather than random observations.

# In[100]:


# Sort dataset values by city and date
df_model = df_model.sort_values(["City", "Date"]).reset_index(drop = True)

df_model[["City", "Date"]].head()


# ### 3) Create Next-Day AQI Targets
# Create prediction targets for the next day's AQI. For each city, the AQI value for the current day is shifted upward and stored in a new column for the next day AQI.
# >
# Example: Day 1 O3 AQI -> used to predict Day 2 O3 AQI
# > 
# This converts the problem from same-day AQI estimation into next-day AQI forecasting, aligning with the project goal.

# In[101]:


aqi_cols = [
    "O3 AQI",
    "CO AQI",
    "SO2 AQI",
    "NO2 AQI"]

for col in aqi_cols:
    df_model[f"Next_{col}"] = (df_model.groupby("City")[col].shift(-1))

# Check added targets for AQIs
# df_model[["City", "Date", "O3 AQI", "Next_O3 AQI"]].head(10)
# df_model[["City", "Date", "CO AQI", "Next_CO AQI"]].head(10)
# df_model[["City", "Date", "SO2 AQI", "Next_SO2 AQI"]].head(10)
df_model[["City", "Date", "NO2 AQI", "Next_NO2 AQI"]].head(10)


# ### 4) Create 7-Day Lag Features
# Create 7-day lag features for each pollutant. A lag feature represents a value from a previous time step or point in time.
# >
# Example:
# - O3 Mean_lag1 = yesterday's O3 concentration
# - O3 Mean_lag2 = O3 concentration from two days ago
# >
# Using lag features allows the model to learn temporal patterns and trends from the dataset's historical pollution measurements.
# >
# This follows the project proposal, which specifies using previous days of pollutant data to predict future AQI.

# In[102]:


pollutants = ["O3 Mean", "CO Mean", "SO2 Mean", "NO2 Mean"]

for pollutant in pollutants:
    for lag in range(1, 8):
        df_model[f"{pollutant}_lag{lag}"] = (df_model.groupby("City")[pollutant].shift(lag))


# ### 5) Remove Rows With Missing Lag Data
# Remove rows containing missing values created during feature engineering.
# >
# The first seven observations in each city do not have complete lag information because there are not enough previous days available. Additionally, the final observation in each city does not have a known next-day AQI target. These rows cannot be used for supervised learning and are therefore removed.

# In[103]:


# Drop the rows with NA fields ???
df_model = df_model.dropna()

# Expected Loss
# 5 cities × (7 lag rows + 1 target row)= 40 row loss expectation
print(df_model.shape)


# ### 6) Define Target Columns
# Define the prediction targets for next day predictions.
# >
# The MLP model will perform multi-output regression by simultaneously predicting the next-day AQI values for the four AQI values:
# - O3
# - CO
# - SO2
# - NO2
# >
# Predicting all four AQIs provides a more complete representation of future air quality conditions.

# In[104]:


# Create new target columns for next day predictions
target_cols = [
    "Next_O3 AQI",
    "Next_CO AQI",
    "Next_SO2 AQI",
    "Next_NO2 AQI"]


# ### 7) Build Feature List
# Build the input feature set used by the MLP model.
# Features include:
# - Seven days of historical pollutant measurements
# - Current-day pollutant (O3, CO, SO2, NO2) measurements
# - Year
# - Month
# >
# Current-day pollutant values provide the model with the most recent environmental conditions, while lag features capture longer-term pollution trends/patterns. Year and Month provide seasonal information, allowing the model to learn recurring environmental behavior over time.

# In[105]:


feature_cols = []
# Add 7-day lag features
for pollutant in pollutants:
    for lag in range(1, 8):
        feature_cols.append(
            f"{pollutant}_lag{lag}")

# Add current-day pollutant measurements
feature_cols += [
    "O3 Mean",
    "CO Mean",
    "SO2 Mean",
    "NO2 Mean"
]

# Add current-day AQI values
feature_cols += [
    "O3 AQI",
    "CO AQI",
    "SO2 AQI",
    "NO2 AQI"
]

# Add time features
feature_cols += [
    "Year",
    "Month"]

print("Total Features:", len(feature_cols))
# 4 pollutants × 7 lags = 28
# + 4 current-day pollutant values
# + 4 current-day AQI values
# + Year
# + Month
# = 38 features


# ### 8) Train/Test Split By City
# We want to train on four cities and test on a fifth city. For this, we will select use New York as the unseen city.
# 
# Split the dataset by city rather than randomly.
# >
# The project goal is to evaluate how well a model trained on several cities can generalize to a previously unseen city.
# Training Cities:
# - Los Angeles
# - Philadelphia
# - Houston
# - Phoenix
# >
# Testing City:
# - New York
# >
# This creates a more realistic evaluation of model generalization across different geographic locations.

# In[106]:


test_city = "New York"

train_df = df_model[df_model["City"] != test_city]
test_df = df_model[df_model["City"] == test_city]

# Check
print("Training Cities:")
print(train_df["City"].unique())

print("\nTesting City:")
print(test_df["City"].unique())


# ### 9) Create X and Y
# Create feature matrices (X) and target matrices (Y).
# >
# - X contains the predictor variables used by the model: lagged pollutant values, current pollutant values, and date-related features.
# - Y contains the corresponding prediction targets: next-day AQI values.
# >
# During training, the model learns the relationship: 
# - X (historical pollution information) -> Y (next-day AQI)

# In[107]:


X_train = train_df[feature_cols]
X_test = test_df[feature_cols]

y_train = train_df[target_cols]
y_test = test_df[target_cols]

# Check
print(X_train.shape)
print(X_test.shape)

print(y_train.shape)
print(y_test.shape)


# ### 10) Scale Features
# Standardize feature values before training.
# >
# Neural networks are sensitive to differences in scale between input variables. StandardScaler transforms each feature so that it has:
# - Mean = 0
# - Standard Deviation = 1
# >
# This improves optimization efficiency and helps the neural network converge more reliably during training. The scaler is fit only on the training data and then applied to both the training and testing sets to prevent data leakage.

# In[108]:


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ### 11) Create MLP Model
# Initialize the Multi-Layer Perceptron (MLP) regressor.
# >
# Architecture:
# - Input Layer -> Hidden Layer (64 neurons) -> Hidden Layer (32 neurons) -> Output Layer (4 AQI predictions)
# >
# ReLU activation introduces nonlinearity and allows the network to model complex relationships between pollutant levels and future AQI values. Early stopping is enabled to reduce overfitting and automatically stop training when validation performance no longer improves.

# In[109]:


from sklearn.neural_network import MLPRegressor

# mlp = MLPRegressor(
#     hidden_layer_sizes=(64, 32),
#     activation="relu",
#     solver="adam",
#     max_iter=500,
#     random_state=42)

mlp = MLPRegressor(
    # hidden_layer_sizes=(64,32),
    hidden_layer_sizes=(128,64),
    # hidden_layer_sizes=(128,64,32),
    activation="relu",
    solver="adam",
    max_iter=2000,
    early_stopping=True,
    validation_fraction=0.1,
    random_state=42)


# ### 12) Train Model
# Train the neural network on the scaled training data.
# >
# During training, the MLP repeatedly adjusts connection weights between neurons in order to minimize prediction error between predicted AQI values and actual AQI values.
# >
# The final trained model predicts:
# - Next_O3 AQI
# - Next_CO AQI
# - Next_SO2 AQI
# - Next_NO2 AQI

# In[110]:


mlp.fit(X_train_scaled, y_train)


# ### 13) Predict
# Generate next-day AQI predictions for the unseen New York testing dataset.
# >
# These predictions will be compared against the actual AQI values to evaluate model performance.

# In[111]:


y_pred = mlp.predict(X_test_scaled)


# ### 14) Evaluate Model
# Evaluate model performance using three metrics:
# - MAE (Mean Absolute Error): Average prediction error measured in AQI units.
# - RMSE (Root Mean Squared Error): Similar to MAE, but places a larger penalty on larger prediction errors.
# - R² (Coefficient of Determination): Measures how much variation in AQI values is explained by the model.
# >
# Higher R² values indicate stronger predictive ability.

# In[112]:


from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score)

mae_mlp = mean_absolute_error(y_test, y_pred)
rmse_mlp = np.sqrt(mean_squared_error(y_test, y_pred))

r2_mlp = r2_score(y_test, y_pred)

# Print Results
print("MLP Results")
print("-" * 40)

print("MAE :", round(mae_mlp, 3))
print("RMSE:", round(rmse_mlp, 3))
print("R²  :", round(r2_mlp, 3))


# ### 15) Actual vs Predicted Visualization
# Visualize model performance using a scatter plot.
# >
# Each point represents one prediction.
# - X-axis: Actual next-day O3 AQI values
# - Y-axis: Predicted next-day O3 AQI values
# >
# The red diagonal line represents perfect predictions. Points located closer to the line indicate more accurate model performance.
# >
# This visualization allows us to identify patterns such as:
# - systematic underprediction
# - systematic overprediction
# - prediction variance
# - performance on extreme AQI events

# In[113]:


plt.figure(figsize=(10,6))

plt.scatter(y_test["Next_O3 AQI"], y_pred[:,0], alpha=0.5)

plt.xlabel("Actual Next-Day O3 AQI")
plt.ylabel("Predicted Next-Day O3 AQI")

plt.title("MLP: Actual vs Predicted O3 AQI")

plt.plot(
    [
        y_test["Next_O3 AQI"].min(),
        y_test["Next_O3 AQI"].max()
    ],
    [
        y_test["Next_O3 AQI"].min(),
        y_test["Next_O3 AQI"].max()
    ],
    color="red")

plt.show()


# ### 16) AQI Distribution Diagnostic
# Compare AQI distributions between the training and testing datasets.
# >
# This diagnostic check helps determine whether the unseen test city exhibits substantially different air-quality characteristics than the training cities.
# >
# Large differences between distributions may indicate a more challenging generalization problem and can partially explain reduced model performance.

# In[114]:


print("\nTraining set AQI statistics:")
print(train_df[target_cols].describe())

print("\nTesting set AQI statistics:")
print(test_df[target_cols].describe())

