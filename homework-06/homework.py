import pandas as pd
import numpy as np
from pathlib import Path
import xgboost as xgb

# Get the directory where homework.py is located
homework_dir = Path(__file__).resolve().parent

# Find CSV files inside homework-06
csv_files = list(homework_dir.glob("*.csv"))

print("CSV files found:", csv_files)

df = pd.read_csv(csv_files[0])

print(df.head())
print(df.shape)
print(df.columns.tolist())
print(df.isnull().sum())

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# Fill missing values with zero
df = df.fillna(0)

# Exact train-test split from homework
df_full_train, df_test = train_test_split(
    df, test_size=0.2, random_state=1
)

# Split training data into training and validation
df_train, df_val = train_test_split(
    df_full_train, test_size=0.25, random_state=1
)

print("Train:", df_train.shape)
print("Validation:", df_val.shape)
print("Test:", df_test.shape)

# Separate target variable
y_train = df_train['fuel_efficiency_mpg'].values
y_val = df_val['fuel_efficiency_mpg'].values

# Remove target column from features
X_train = df_train.drop(columns=['fuel_efficiency_mpg'])
X_val = df_val.drop(columns=['fuel_efficiency_mpg'])

# Convert dataframes into dictionaries
train_dicts = X_train.to_dict(orient='records')
val_dicts = X_val.to_dict(orient='records')

# Convert dictionaries into matrices
dv = DictVectorizer(sparse=True)

X_train = dv.fit_transform(train_dicts)
X_val = dv.transform(val_dicts)

print("Training matrix:", X_train.shape)
print("Validation matrix:", X_val.shape)

dt = DecisionTreeRegressor(max_depth=1)
dt.fit(X_train, y_train)

# Identify the feature used for splitting
feature_index = dt.tree_.feature[0]

feature_name = dv.get_feature_names_out()[feature_index]

print("Splitting feature:", feature_name)

# Train Random Forest
rf = RandomForestRegressor(
    n_estimators=10,
    random_state=1,
    n_jobs=-1
)

rf.fit(X_train, y_train)

# Predict on validation data
y_pred = rf.predict(X_val)

# Calculate RMSE
rmse = np.sqrt(mean_squared_error(y_val, y_pred))

print("Validation RMSE:", round(rmse, 4))

# Question 3
scores = {}

for n in [10, 50, 100, 150]:

    rf = RandomForestRegressor(
        n_estimators=n,
        random_state=1,
        n_jobs=-1
    )

    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_val)

    rmse = np.sqrt(mean_squared_error(y_val, y_pred))

    scores[n] = round(rmse, 3)

    print(f"n_estimators={n}, RMSE={rmse:.3f}")

print("\nFinal scores:", scores)

best_n = min(scores, key=scores.get)

print("Best n_estimators:", best_n)

# Question 4

depth_scores = {}

for depth in [10, 15, 20, 25]:

    scores = []

    for n in [10, 50, 100, 150]:

        rf = RandomForestRegressor(
            n_estimators=n,
            max_depth=depth,
            random_state=1,
            n_jobs=-1
        )

        rf.fit(X_train, y_train)

        y_pred = rf.predict(X_val)

        rmse = np.sqrt(mean_squared_error(y_val, y_pred))

        scores.append(rmse)

        print(f"Depth={depth}, Trees={n}, RMSE={rmse:.3f}")

    mean_rmse = np.mean(scores)

    depth_scores[depth] = mean_rmse

    print(f"Mean RMSE for depth {depth}: {mean_rmse:.3f}\n")

best_depth = min(depth_scores, key=depth_scores.get)

print("Final mean RMSE scores:", depth_scores)
print("Best max_depth:", best_depth)

# Question 5

rf = RandomForestRegressor(
    n_estimators=150,
    max_depth=10,
    random_state=1,
    n_jobs=-1
)

rf.fit(X_train, y_train)

feature_importance = rf.feature_importances_

feature_names = dv.get_feature_names_out()

importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': feature_importance
})

importance_df = importance_df.sort_values(
    by='importance',
    ascending=False
)

print(importance_df.head(10))

# Question 6

features = dv.get_feature_names_out().tolist()

dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=features)
dval = xgb.DMatrix(X_val, label=y_val, feature_names=features)

watchlist = [(dtrain, 'train'), (dval, 'val')]

xgb_params = {
    'eta': 0.3,
    'max_depth': 6,
    'min_child_weight': 1,
    'objective': 'reg:squarederror',
    'nthread': 8,
    'seed': 1,
    'verbosity': 1
}

model_03 = xgb.train(
    xgb_params,
    dtrain,
    num_boost_round=100,
    evals=watchlist,
    verbose_eval=False
)

pred_03 = model_03.predict(dval)

rmse_03 = np.sqrt(mean_squared_error(y_val, pred_03))

print("RMSE eta=0.3:", rmse_03)

xgb_params = {
    'eta': 0.1,
    'max_depth': 6,
    'min_child_weight': 1,
    'objective': 'reg:squarederror',
    'nthread': 8,
    'seed': 1,
    'verbosity': 1
}

model_01 = xgb.train(
    xgb_params,
    dtrain,
    num_boost_round=100,
    evals=watchlist,
    verbose_eval=False
)

pred_01 = model_01.predict(dval)

rmse_01 = np.sqrt(mean_squared_error(y_val, pred_01))

print("RMSE eta=0.1:", rmse_01)

print("\nFinal comparison:")
print("eta=0.3:", rmse_03)
print("eta=0.1:", rmse_01)