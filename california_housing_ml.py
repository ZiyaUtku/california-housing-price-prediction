"""
California Housing Price Prediction - ML Final Assignment
Turkiye Yapay Zeka Akademisi

Purpose:
    Predicting the median house value of California districts.
    I am interested in investment, so I chose a real estate dataset.
    Estimating what a property is worth is the first step before
    investing in a market.

Problem type: Regression (the target is a price in dollars)

Libraries:
    pandas, numpy - data operations
    matplotlib, seaborn - plots
    scikit-learn - preprocessing, models, cross validation, tuning, metrics

Plan/program:
    1. Import libraries
    2. Load the dataset
    3. Define the target and problem type
    4. Explore the data
    5. Missing values
    6. Encoding
    7. Outliers
    8. Feature engineering
    9. Feature selection
    10. Train / validation / test split
    11. Scaling
    12. Train the models
    13. Compare on validation
    14. Hyperparameter tuning
    15. Test the best model
    16. Comments
    17. Bonus: feature importance

How to run:
    pip install -r requirements.txt
    python california_housing_ml.py

    The script reads housing.csv from the same folder and saves the plots
    into the figures folder.
"""

# 1. Import libraries
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # save the plots as files instead of opening windows
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_val_score,
    GridSearchCV,
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

os.makedirs("figures", exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)


# 2. Load the dataset
df = pd.read_csv("housing.csv")

print("\n--- 2. DATASET ---")
print("California Housing (1990 census).")
print("Every row is a district. The columns give the location, the age and")
print("size of the houses, the population and the income of the people.")
print("The problem is to estimate the median house value of the district.")
print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")


# 3. Target variable and problem type
target = "median_house_value"

print("\n--- 3. TARGET ---")
print(f"Target: {target} (median house value in USD)")
print(f"Min: {df[target].min():,.0f}   Max: {df[target].max():,.0f}")
print("This is a REGRESSION problem because the target is a continuous")
print("number, not a class. So I will use MAE, MSE, RMSE and R2.")


# 4. Explore the data
print("\n--- 4. DATA EXPLORATION ---")

print("First 5 rows:")
print(df.head())

print(f"\nShape: {df.shape[0]} rows, {df.shape[1]} columns")

print("\nData types:")
print(df.dtypes)

print("\nInfo:")
df.info()

print("\nStatistics:")
print(df.describe().T)

print("\nCategorical column:")
print(df["ocean_proximity"].value_counts())

# Target distribution
plt.figure(figsize=(9, 5))
plt.hist(df[target], bins=60, color="steelblue", edgecolor="black")
plt.xlabel("Median house value (USD)")
plt.ylabel("Count")
plt.title("Target distribution")
plt.tight_layout()
plt.savefig("figures/01_target_distribution.png", dpi=120)
plt.close()

# Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix")
plt.tight_layout()
plt.savefig("figures/02_correlation_raw.png", dpi=120)
plt.close()

# Map of California. I plotted this because I wanted to see if the location
# matters, and the expensive districts are clearly next to the coast.
plt.figure(figsize=(8, 7))
plt.scatter(df["longitude"], df["latitude"], c=df[target], cmap="viridis", s=6, alpha=0.5)
plt.colorbar(label="Median house value (USD)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("House values on the map")
plt.tight_layout()
plt.savefig("figures/03_geographic_values.png", dpi=120)
plt.close()


# 5. Missing values
print("\n--- 5. MISSING VALUES ---")
print(df.isna().sum())

# Only total_bedrooms has missing values (207 rows, about 1%).
# I fill them with the median instead of dropping the rows, because 207 rows
# is a lot to lose and the column is skewed so the median is safer than the
# mean. The median is calculated on the train set only (step 11), otherwise
# the test data would leak into the training.


# 6. Encoding
print("\n--- 6. ENCODING ---")
print("ocean_proximity categories:", df["ocean_proximity"].unique())

# I used one-hot encoding because the categories have no order. With label
# encoding the model would think INLAND < ISLAND < NEAR BAY, which is wrong.
# drop_first=True removes one column so the dummies are not redundant.
df = pd.get_dummies(df, columns=["ocean_proximity"], drop_first=True, dtype=int)

print("Columns after encoding:")
print(list(df.columns))


# 7. Outliers
print("\n--- 7. OUTLIERS ---")

numeric_columns = [
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]

# IQR method, same as in the data preprocessing class
for column in numeric_columns:
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = ((df[column] < lower) | (df[column] > upper)).sum()
    print(f"{column:20s} outliers: {outliers}")

# I decided to KEEP these outliers. total_rooms and population are totals for
# the whole district, so a big number just means a big district, not an error.
# In step 8 I turn them into ratios per household, which fixes the size
# problem without deleting rows.

# But there is one real problem in the target:
capped = df[target] >= 500001
print(f"\nDistricts with value exactly 500001: {capped.sum()}")

# The census cut every value above 500000 down to 500001, so these prices are
# not real. If I keep them the model learns that a very expensive district is
# worth the same as a normal expensive one. I remove them, and because of
# this my model only works under 500000.
df = df[~capped].copy()
df.reset_index(drop=True, inplace=True)
print(f"Rows after removing them: {len(df)}")


# 8. Feature engineering
print("\n--- 8. NEW FEATURES ---")

# total_rooms, total_bedrooms and population are district totals, so alone
# they mostly show how big the district is. I divide them to get values per
# household, which describes the houses themselves.
df["rooms_per_household"] = df["total_rooms"] / df["households"]
df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
df["population_per_household"] = df["population"] / df["households"]
df["income_per_population"] = df["median_income"] / df["population_per_household"]

new_features = [
    "rooms_per_household",       # average house size
    "bedrooms_per_room",         # layout, less bedrooms per room = better house
    "population_per_household",  # how crowded the houses are
    "income_per_population",     # income per person, not per household
]

print(df[new_features].describe().T)

print("\nCorrelation of the new features with the target:")
print(df[new_features + [target]].corr()[target].drop(target).sort_values(ascending=False))

# Some districts have very few households and give crazy ratios, so I clip
# them at 1% and 99% in step 11 (with the train values, not the whole data).


# 9. Feature selection
print("\n--- 9. FEATURE SELECTION ---")

# Method 1: correlation
correlations = df.corr(numeric_only=True)[target].drop(target).sort_values(ascending=False)
print("Correlation with the target:")
print(correlations)

plt.figure(figsize=(9, 7))
correlations.sort_values().plot(kind="barh", color="steelblue")
plt.xlabel("Correlation with the target")
plt.title("Feature correlation")
plt.tight_layout()
plt.savefig("figures/04_feature_correlation.png", dpi=120)
plt.close()

# Method 2: Lasso. Lasso makes the coefficients of the useless features
# exactly zero, so it does the selection by itself.
feature_columns = [c for c in df.columns if c != target]
X_all = df[feature_columns]
y_all = df[target]

temp_scaler = StandardScaler()
X_all_scaled = temp_scaler.fit_transform(X_all.fillna(X_all.median()))

lasso_selector = Lasso(alpha=0.1, random_state=42, max_iter=10000)
lasso_selector.fit(X_all_scaled, y_all)

lasso_coefficients = pd.Series(lasso_selector.coef_, index=feature_columns)
print("\nLasso coefficients:")
print(lasso_coefficients.sort_values(key=abs, ascending=False))

# longitude and latitude have a very low correlation, but on the map in step 4
# I can see that location is important. The correlation only finds straight
# line relations, and here the prices go up near the coast in the north AND in
# the south, so it cannot see it. I keep all the features and let the models
# decide.


# 10. Train / validation / test split
print("\n--- 10. SPLIT ---")

X = df[feature_columns]
y = df[target]

# First I take the test set out, then I split the rest into train and val.
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=42
)

X_train = X_train.copy()
X_val = X_val.copy()
X_test = X_test.copy()

print(f"Train: {X_train.shape[0]} rows")
print(f"Validation: {X_val.shape[0]} rows")
print(f"Test: {X_test.shape[0]} rows")

# I did not use stratify because stratify is for classification. My target is
# a continuous number so there are no classes to balance.
# I use validation to choose the model and I only touch the test set at step 15.


# 11. Clipping, filling and scaling (all fitted on the train set only)
print("\n--- 11. CLIPPING, FILLING, SCALING ---")

# Clip the new ratios with the train limits
for column in new_features:
    lower = X_train[column].quantile(0.01)
    upper = X_train[column].quantile(0.99)
    X_train[column] = X_train[column].clip(lower, upper)
    X_val[column] = X_val[column].clip(lower, upper)
    X_test[column] = X_test[column].clip(lower, upper)

# Fill the missing values with the train medians
train_medians = X_train.median()
X_train = X_train.fillna(train_medians)
X_val = X_val.fillna(train_medians)
X_test = X_test.fillna(train_medians)
print(f"Median used for total_bedrooms: {train_medians['total_bedrooms']:.1f}")
print(f"Missing values left: {X_train.isna().sum().sum()}")

# Scaling. Linear, Ridge and Lasso need it. Trees do not need it but it does
# not hurt them, so I scale everything to keep the comparison the same.
# fit_transform on train, only transform on val and test.
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_val_scaled = pd.DataFrame(scaler.transform(X_val), columns=X_val.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

print("Scaled train data:")
print(X_train_scaled.head(3))


# 12. Train the models
print("\n--- 12. MODELS ---")

models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0, random_state=42),
    "Lasso": Lasso(alpha=1.0, random_state=42, max_iter=10000),
    "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    print(f"trained: {name}")


# 13. Compare the models on the validation set
print("\n--- 13. VALIDATION RESULTS ---")

kfold = KFold(n_splits=5, shuffle=True, random_state=42)
results = []

for name, model in models.items():
    y_pred = model.predict(X_val_scaled)
    mse = mean_squared_error(y_val, y_pred)

    # cross validation on the train set to see if the result is stable
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=kfold, scoring="r2", n_jobs=-1)

    results.append({
        "Model": name,
        "MAE": round(mean_absolute_error(y_val, y_pred), 2),
        "RMSE": round(np.sqrt(mse), 2),
        "R2": round(r2_score(y_val, y_pred), 4),
        "CV R2": round(cv_scores.mean(), 4),
        "CV std": round(cv_scores.std(), 4),
    })

results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
print(results_df.to_string(index=False))

# I use MAE because it shows the average error in dollars and it is easy to
# understand, RMSE because it punishes the big mistakes more, and R2 because
# it shows how much of the price changes the model can explain.

plt.figure(figsize=(10, 5))
plt.barh(results_df["Model"], results_df["R2"], color="steelblue")
plt.xlabel("Validation R2")
plt.title("Model comparison")
plt.tight_layout()
plt.savefig("figures/05_model_comparison.png", dpi=120)
plt.close()

best_name = results_df.iloc[0]["Model"]
print(f"\nBest model on validation: {best_name}")


# 14. Hyperparameter tuning
print("\n--- 14. GRID SEARCH ---")

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 5],
    "max_features": ["sqrt", 1.0],
}

print("Searching... (this takes a few minutes)")

grid_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42, n_jobs=-1),
    param_grid=param_grid,
    cv=3,
    scoring="r2",
    n_jobs=-1,
)
grid_search.fit(X_train_scaled, y_train)

print(f"Best parameters: {grid_search.best_params_}")
print(f"Best CV R2: {grid_search.best_score_:.4f}")

best_model = grid_search.best_estimator_

r2_before = r2_score(y_val, models["Random Forest"].predict(X_val_scaled))
r2_after = r2_score(y_val, best_model.predict(X_val_scaled))
print(f"\nValidation R2 before tuning: {r2_before:.4f}")
print(f"Validation R2 after tuning: {r2_after:.4f}")

# The tuning almost did not change anything and the best parameters are
# nearly the default ones. So the problem is not the parameters, the model
# was already at its limit with this data.


# 15. Test the best model
print("\n--- 15. TEST RESULTS ---")

y_test_pred = best_model.predict(X_test_scaled)

mae = mean_absolute_error(y_test, y_test_pred)
mse = mean_squared_error(y_test, y_test_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_test_pred)

print(f"MAE:  {mae:,.2f} USD")
print(f"MSE:  {mse:,.2f}")
print(f"RMSE: {rmse:,.2f} USD")
print(f"R2:   {r2:.4f}")

print(f"\nThe average district in the test set costs {y_test.mean():,.0f} USD,")
print(f"and my model is wrong by about {mae:,.0f} USD on average.")
print(f"That is {mae / y_test.mean() * 100:.1f}% of the price.")

# Predicted vs real
plt.figure(figsize=(7, 7))
plt.scatter(y_test, y_test_pred, alpha=0.25, s=10, color="steelblue")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
plt.xlabel("Real value (USD)")
plt.ylabel("Predicted value (USD)")
plt.title(f"Predicted vs real (R2 = {r2:.3f})")
plt.tight_layout()
plt.savefig("figures/06_predicted_vs_actual.png", dpi=120)
plt.close()

# Errors
plt.figure(figsize=(9, 5))
plt.hist(y_test - y_test_pred, bins=60, color="steelblue", edgecolor="black")
plt.axvline(0, color="red", linestyle="--", lw=2)
plt.xlabel("Error (real - predicted)")
plt.ylabel("Count")
plt.title("Error distribution")
plt.tight_layout()
plt.savefig("figures/07_residuals.png", dpi=120)
plt.close()


# 17. Bonus: feature importance
print("\n--- 17. FEATURE IMPORTANCE ---")

importances = pd.Series(
    best_model.feature_importances_, index=X_train_scaled.columns
).sort_values(ascending=False)
print(importances)

# Permutation importance is more reliable, it shuffles a column and looks at
# how much worse the model gets on the test set.
print("\nPermutation importance (test set):")
perm = permutation_importance(
    best_model, X_test_scaled, y_test, n_repeats=5, random_state=42, n_jobs=-1
)
perm_importances = pd.Series(
    perm.importances_mean, index=X_test_scaled.columns
).sort_values(ascending=False)
print(perm_importances)

plt.figure(figsize=(10, 7))
importances.sort_values().plot(kind="barh", color="steelblue")
plt.xlabel("Importance")
plt.title("Feature importance")
plt.tight_layout()
plt.savefig("figures/08_feature_importance.png", dpi=120)
plt.close()


# 16. Comments about the results
print("\n--- 16. MY COMMENTS ---")
print("""
Which model was better:
    Random Forest was the best with R2 around 0.79, the linear models stayed
    around 0.66. I think the reason is the map I plotted in step 4. The prices
    go up near the coast in the north and in the south, so a straight line
    cannot describe it. Random Forest cuts the data into pieces so it can.
    Linear, Ridge and Lasso gave almost the same result, so the problem was
    not overfitting, it was that a line is not enough here.

Which variables are important:
    Income is the most important one. income_per_population, the feature I
    created, is much higher than the original median_income. Dividing the
    income by the household size worked better, because the same salary is
    not the same money if 6 people share it instead of 2.

    Longitude and latitude come after it. This is interesting because in
    step 9 their correlation was almost zero and I could have deleted them.
    So correlation is not enough by itself, it only sees straight lines.

    My new features are all above the original total columns, so making the
    ratios was useful.

Limitations:
    - The data is from 1990, so I cannot use this model for today's prices.
    - One row is a district, not a house, so it cannot price a single house.
    - I removed the districts over 500000, so the model does not work for
      expensive houses.
    - In the error plot most districts are fine but some are very wrong.
    - Things like schools, crime and taxes are not in the dataset and they
      also change the price.
""")

print("Finished. The plots are in the figures folder.")
