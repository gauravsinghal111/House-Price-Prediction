import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

# 1. Load the data
housing = pd.read_csv("housing.csv")

# 2. Create a Stratified Shuffle Split
housing['income_category'] = pd.cut(
    housing['median_income'],
    bins = [0, 1.5, 3, 4.5, 6, np.inf],
    labels = [1, 2, 3, 4, 5]
)

split = StratifiedShuffleSplit(n_splits = 1, test_size = 0.2, random_state = 42)
for train_index, test_index in split.split(housing, housing['income_category']):
    strat_train_set = housing.loc[train_index].drop(['income_category'], axis = 1)
    strat_test_set = housing.loc[test_index].drop(['income_category'], axis = 1)

# Work on a copy of training data
housing = strat_train_set.copy()

# 3. Separate features and labels
housing_labels = housing['median_house_value'].copy()
housing = housing.drop(['median_house_value'], axis = 1)

# Separate numerical and categorical columns
cat_attributes = ['ocean_proximity']
num_attributes = housing.drop(['ocean_proximity'], axis = 1).columns.tolist()

# 5. Pipelines
# Numerical pipeline
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy = 'median')),
    ('scaler', StandardScaler())
])

# Categorical pipeline
cat_pipeline = Pipeline([
    ('one_hot_encoder', OneHotEncoder(handle_unknown = 'ignore'))
])

# Full pipeline
full_pipeline = ColumnTransformer([
    ('num', num_pipeline, num_attributes),
    ('cat', cat_pipeline, cat_attributes)
])

# 6. Transform the data
housing_prepared = full_pipeline.fit_transform(housing)

# housing_prepared is now a numpy array ready for training
print(housing_prepared.shape)

# Training the model

# Linear Regression model
lin_reg = LinearRegression()
lin_reg.fit(housing_prepared, housing_labels)
lin_preds = lin_reg.predict(housing_prepared)
# lin_rmse = root_mean_squared_error(housing_labels, lin_preds)
lin_rmses = -cross_val_score(lin_reg, housing_prepared, housing_labels, scoring = 'neg_root_mean_squared_error', cv = 10)
print(pd.Series(lin_rmses).describe())

# Decision Tree Regression model
dec_reg = DecisionTreeRegressor()
dec_reg.fit(housing_prepared, housing_labels)
dec_preds = dec_reg.predict(housing_prepared)
# dec_rmse = root_mean_squared_error(housing_labels, dec_preds)
dec_rmses = -cross_val_score(dec_reg, housing_prepared, housing_labels, scoring = 'neg_root_mean_squared_error', cv = 10)
print(pd.Series(dec_rmses).describe())

# Random Forrest Regression model
random_forrest_reg = RandomForestRegressor()
random_forrest_reg.fit(housing_prepared, housing_labels)
random_forrest_preds = random_forrest_reg.predict(housing_prepared)
# random_forrest_rmse = root_mean_squared_error(housing_labels, random_forrest_preds)
random_forrest_rmses = -cross_val_score(random_forrest_reg, housing_prepared, housing_labels, scoring = 'neg_root_mean_squared_error', cv = 10)
print(pd.Series(random_forrest_rmses).describe())