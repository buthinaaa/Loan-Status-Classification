import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion

class DataFrameSelector:
    def __init__(self, attribute_names):
        self.attribute_names = attribute_names
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return X[self.attribute_names].values

def preprocess_data():
    """Preprocess the loan approval data and return train/test splits"""
    # Read and clean data
    df = pd.read_csv('loan_approval_dataset.csv')
    df.drop(columns=['loan_id'], inplace=True)
    df.drop_duplicates(inplace=True)

    # Encode categorical columns
    le = LabelEncoder()
    for col in [' education', ' self_employed', ' loan_status']:
        df[col] = le.fit_transform(df[col])

    # Prepare features and target
    X = df.drop(columns=[' loan_status'], axis=1)
    y = df[' loan_status']

    # Drop specified columns
    X.drop(columns=[' loan_amount', ' luxury_assets_value', ' bank_asset_value'], inplace=True)

    # Apply capping for outliers
    residential_upper = 24_950_000
    commercial_upper = 17_050_000

    X[' residential_assets_value'] = np.where(
        X[' residential_assets_value'] > residential_upper,
        residential_upper,
        X[' residential_assets_value']
    )

    X[' commercial_assets_value'] = np.where(
        X[' commercial_assets_value'] > commercial_upper,
        commercial_upper,
        X[' commercial_assets_value']
    )

    # Define column types
    num_cols = [' income_annum', ' cibil_score', ' residential_assets_value', ' commercial_assets_value']
    categ_cols = [' education', ' self_employed', ' loan_term', ' no_of_dependents']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=True, random_state=45
    )

    # Pipeline for numerical columns
    num_pipeline = Pipeline(steps=[
        ('selector', DataFrameSelector(num_cols)),
        ('scaler', MinMaxScaler())
    ])

    # Pipeline for categorical columns (already encoded, just select)
    categ_pipeline = Pipeline(steps=[
        ('selector', DataFrameSelector(categ_cols)),
    ])

    # Combine pipelines
    all_pipeline = FeatureUnion(transformer_list=[
        ('numerical', num_pipeline),
        ('categorical', categ_pipeline)
    ])

    # Apply preprocessing
    X_train_final = all_pipeline.fit_transform(X_train)
    X_test_final = all_pipeline.transform(X_test)

    return X_train_final, X_test_final, y_train, y_test
