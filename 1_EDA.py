#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# ### Getting the Headcount for the data values by State

# Top 5 states:

# In[2]:


df = pd.read_csv("pollution_2000_2023.csv")
state_counts = df["State"].value_counts()

top_5_states = state_counts.head(5)
print(top_5_states)


# Understanading the Shape:

# In[3]:


#creates a new clean copy of the dataset
df_clean = df.copy()

print(df_clean.shape)
print(df_clean.head())
print(df_clean.info())


# Top cities:

# In[4]:


city_counts = (
    df_clean.groupby(["State", "City"])
    .size()
    .sort_values(ascending=False)
)

print(city_counts.head(20))


# real code BEGINS HERE: 

# In[5]:


states = ["California", "Pennsylvania", "Texas", "Arizona", "New York"]

for state in states:
    state_data = df_clean[df_clean["State"] == state]

    print(f"\n{state}")
    print(state_data["City"].value_counts().head(10))


# In[6]:


cities = [
    ("California", "Los Angeles"),
    ("Pennsylvania", "Philadelphia"),
    ("Texas", "Houston"),
    ("Arizona", "Phoenix"),
    ("New York", "New York")
] #updated top 5 cities within top 5 states


# In[7]:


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

# In[8]:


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


# In[9]:


print("Filtered dataset:", df_selected.shape)
print(df_selected.groupby(["State", "City"]).size())


# In[10]:


#checking for missing/incorrect/duplicate values one more time
missing_values = df_selected.isnull().sum()
print(missing_values[missing_values > 0])

missing_percent = (
    df_selected.isnull().mean() * 100
).sort_values(ascending=False)
print(missing_percent)

print("Duplicate rows:", df_selected.duplicated().sum())


# In[11]:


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

# In[12]:


df_selected["Date"] = pd.to_datetime(df_selected["Date"])

df_selected["Year"] = df_selected["Date"].dt.year


# In[13]:


yearly_pollution = df_selected.groupby(
    ["Year", "City"]
)[["O3 Mean", "CO Mean", "SO2 Mean", "NO2 Mean"]].mean().reset_index()


# In[14]:


print(yearly_pollution.head())
print(yearly_pollution.shape)


# In[15]:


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

# In[16]:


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

# In[17]:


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

# In[18]:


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


# ### Save the Final Dataset

# In[19]:


# Save prepared dataset for modeling
df_model.to_csv(
    "EDA_pollution_data.csv",
    index=False)

print("Dataset saved successfully.")

