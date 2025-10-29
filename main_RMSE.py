if not os.path.exists(MODEL_FILE):
    # Training Phase
    housing = pd.read_csv("housing.csv")
    housing['income_cat'] = pd.cut(housing["median_income"], 
                                   bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf], 
                                   labels=[1, 2, 3, 4, 5])
    
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    
    # --- CHANGE 1: Keep BOTH train and test sets ---
    # You were throwing away the test_index with "_"
    for train_index, test_index in split.split(housing, housing['income_cat']):
        strat_train_set = housing.loc[train_index]
        strat_test_set = housing.loc[test_index] # <-- Keep the test set

    # Clean up the income_cat column from both sets
    for set_ in (strat_train_set, strat_test_set):
        set_.drop("income_cat", axis=1, inplace=True)
    
    # --- CHANGE 2: Prepare data from the TRAINING set ---
    # Your 'housing' variable should now be the train set
    housing = strat_train_set.drop("median_house_value", axis=1) 
    housing_labels = strat_train_set["median_house_value"].copy()
    
    # --- CHANGE 3: Prepare the TEST set for evaluation ---
    # These are the features and "actual values" you'll use to test
    X_test = strat_test_set.drop("median_house_value", axis=1)
    y_test = strat_test_set["median_house_value"].copy() # <-- The "actual" prices

    # --- Build and FIT pipeline (on TRAINING data only) ---
    num_attributes = housing.drop("ocean_proximity", axis=1).columns.tolist()
    cat_attributes = ["ocean_proximity"]
    
    pipeline = build_pipeline(num_attributes, cat_attributes)
    # Fit the pipeline ONLY on the training data
    housing_prepared = pipeline.fit_transform(housing) 

    # --- Train the model (on TRAINING data only) ---
    model = RandomForestRegressor(random_state = 42)
    model.fit(housing_prepared, housing_labels)

    # --- CHANGE 4: EVALUATE THE MODEL ---
    print("Model trained. Now evaluating on the test set...")
    
    # 1. Transform the TEST features (use .transform(), NOT .fit_transform())
    X_test_prepared = pipeline.transform(X_test)
    
    # 2. Make predictions on the TEST set
    final_predictions = model.predict(X_test_prepared)
    
    # 3. Calculate and print the RMSE
    # You already imported root_mean_squared_error
    rmse = root_mean_squared_error(y_test, final_predictions)
    print(f"Model RMSE on Test Set: ${rmse:,.2f}") # <-- This is your answer!

    # --- Save model and pipeline ---
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)

    print('Model and pipeline saved.') # Updated print message

else:
    # Inference phase
    # ... (This block stays exactly the same) ...
    # It's job is to PREDICT, not to evaluate.
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv('test_predict.csv')
    transformed_input = pipeline.transform(input_data)
    predictions = model.predict(transformed_input)
    input_data['median_house_value'] = predictions

    input_data.to_csv('output.csv', index = False)
    print('Inference complete. Results saved to output.csv')