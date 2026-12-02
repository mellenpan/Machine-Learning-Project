#!/usr/bin/env python
# coding: utf-8

# In[118]:


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# ### Getting the Headcount for the data values by State

# Top 5 states:

# In[119]:


df = pd.read_csv("pollution_2000_2023.csv")
state_counts = df["State"].value_counts()

top_5_states = state_counts.head(5)
print(top_5_states)


# Understanading the Shape:

# In[120]:


#creates a new clean copy of the dataset
df_clean = df.copy()

print(df_clean.shape)
print(df_clean.head())
print(df_clean.info())


# Top cities:

# In[121]:


city_counts = (
    df_clean.groupby(["State", "City"])
    .size()
    .sort_values(ascending=False)
)

print(city_counts.head(20))


# real code BEGINS HERE: 

# In[122]:


states = ["California", "Pennsylvania", "Texas", "Arizona", "New York"]

for state in states:
    state_data = df_clean[df_clean["State"] == state]

    print(f"\n{state}")
    print(state_data["City"].value_counts().head(10))


# In[123]:


cities = [
    ("California", "Los Angeles"),
    ("Pennsylvania", "Philadelphia"),
    ("Texas", "Houston"),
    ("Arizona", "Phoenix"),
    ("New York", "New York")
] #updated top 5 cities within top 5 states


# In[124]:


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

# In[125]:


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


# In[126]:


print("Filtered dataset:", df_selected.shape)
print(df_selected.groupby(["State", "City"]).size())


# In[127]:


#checking for missing/incorrect/duplicate values one more time
missing_values = df_selected.isnull().sum()
print(missing_values[missing_values > 0])

missing_percent = (
    df_selected.isnull().mean() * 100
).sort_values(ascending=False)
print(missing_percent)

print("Duplicate rows:", df_selected.duplicated().sum())


# In[128]:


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

# In[129]:


df_selected["Date"] = pd.to_datetime(df_selected["Date"])

df_selected["Year"] = df_selected["Date"].dt.year


# In[130]:


yearly_pollution = df_selected.groupby(
    ["Year", "City"]
)[["O3 Mean", "CO Mean", "SO2 Mean", "NO2 Mean"]].mean().reset_index()


# In[131]:


print(yearly_pollution.head())
print(yearly_pollution.shape)


# In[132]:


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

# In[133]:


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

# In[134]:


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

# In[135]:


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

# In[136]:


# ============================================================
# MLP BASELINE MODEL
# ============================================================

df_model = df_selected.copy()

print(df_model.shape)
df_model.head()


# ### 2) Sort By City and Date
# We want to implement a time series regression model that can predict the exact AQI, for the next day. In order to implement our time-series models, observations must be in chronological order.

# In[137]:


df_model = df_model.sort_values(["City", "Date"]).reset_index(drop = True)

df_model[["City", "Date"]].head()


# ### 3) Create Next-Day AQI Targets

# In[138]:


aqi_cols = [
    "O3 AQI",
    "CO AQI",
    "SO2 AQI",
    "NO2 AQI"]

for col in aqi_cols:
    df_model[f"Next_{col}"] = (df_model.groupby("City")[col].shift(-1))

# Check
df_model[["City", "Date", "O3 AQI", "Next_O3 AQI"]].head(10)


# ### 4) Create 7-Day Lag Features
# We want to use the previous 7 days of chemical data, so we must initialize 7-day lag features. (explain what a lag feature is ???)

# In[139]:


pollutants = ["O3 Mean", "CO Mean", "SO2 Mean", "NO2 Mean"]

for pollutant in pollutants:
    for lag in range(1, 8):
        df_model[f"{pollutant}_lag{lag}"] = (df_model.groupby("City")[pollutant].shift(lag))


# ### 5) Remove Rows With Missing Lag Data
# The first 7 rows of each city will have missing lag values. The last row of each city will have missing next-day AQI, so remove them.

# In[140]:


df_model = df_model.dropna()

# Expected Loss
# 5 cities × (7 lag rows + 1 target row)= 40 row loss expectation
print(df_model.shape)


# ### 6) Define Target Columns
# Target columns for next day predictions.

# In[141]:


target_cols = [
    "Next_O3 AQI",
    "Next_CO AQI",
    "Next_SO2 AQI",
    "Next_NO2 AQI"]


# ### 7) Build Feature List
# Feature List using:
# - 7 lag days
# - 4 pollutants
# - Year
# - Month

# In[142]:


# feature_cols = []

# for pollutant in pollutants:
#     for lag in range(1, 8):
#         feature_cols.append(f"{pollutant}_lag{lag}")

# feature_cols += ["Year", "Month"]

feature_cols = []
# Add 7-day lag features
for pollutant in pollutants:
    for lag in range(1, 8):
        feature_cols.append(
            f"{pollutant}_lag{lag}"
        )

# Add current-day pollutant measurements
feature_cols += [
    "O3 Mean",
    "CO Mean",
    "SO2 Mean",
    "NO2 Mean"
]

# Add time features
feature_cols += [
    "Year",
    "Month"
]

print("Total Features:", len(feature_cols))
# 4 pollutants × 7 lags = 28
# + 4 current-day pollutant values
# + Year
# + Month
# = 34 features


# ### 8) Train/Test Split By City
# We want to train on four cities and test on a fifth city. For this, we will select use New York as the unseen city.

# In[143]:


test_city = "New York"

train_df = df_model[df_model["City"] != test_city]
test_df = df_model[df_model["City"] == test_city]

# Check
print("Training Cities:")
print(train_df["City"].unique())

print("\nTesting City:")
print(test_df["City"].unique())


# ### 9) Create X and Y
# ??? What is X and Y?

# In[144]:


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
# MLP model requires features to be scaled (because ???)

# In[145]:


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ### 11) Create MLP Model

# In[146]:


from sklearn.neural_network import MLPRegressor

# mlp = MLPRegressor(
#     hidden_layer_sizes=(64, 32),
#     activation="relu",
#     solver="adam",
#     max_iter=500,
#     random_state=42)

mlp = MLPRegressor(
    hidden_layer_sizes=(64,32),
    activation="relu",
    solver="adam",
    max_iter=2000,
    early_stopping=True,
    validation_fraction=0.1,
    random_state=42)


# ### 12) Train Model
# The following trains one model that predicts:
# - Next_O3 AQI
# - Next_CO AQI
# - Next_SO2 AQI
# - Next_NO2 AQI

# In[147]:


mlp.fit(X_train_scaled, y_train)


# ### 13) Predict

# In[148]:


y_pred = mlp.predict(X_test_scaled)


# 14) Evaluate Model

# In[149]:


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
# Starting with O3 AQI

# In[150]:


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


# In[151]:


print("\nTraining set AQI statistics:")
print(train_df[target_cols].describe())

print("\nTesting set AQI statistics:")
print(test_df[target_cols].describe())

