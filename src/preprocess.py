import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

def load_and_preprocess(path="../data/Telco_customer_churn.xlsx"):

    # Load dataset
    df = pd.read_excel(path)

    # Clean column names
    df.columns = df.columns.str.replace(' ', '_')
    df.columns = df.columns.str.replace('-', '_')

    # Drop leakage/irrelevant columns
    drop_cols = [
        'CustomerID', 'Lat_Long', 'Zip_Code', 'State', 'City', 'Country',
        'Longitude', 'Latitude',
        'Churn_Label', 'Churn_Score', 'CLTV', 'Churn_Reason'
    ]
    df = df.drop(columns=drop_cols)

    # Target & Features
    y = df['Churn_Value']
    X = df.drop(columns=['Churn_Value'])

    # Convert Total_Charges to numeric
    X['Total_Charges'] = pd.to_numeric(X['Total_Charges'], errors='coerce')

    # Identify columns
    numeric_cols = ['Count', 'Tenure_Months', 'Monthly_Charges', 'Total_Charges']
    categorical_cols = [col for col in X.columns if col not in numeric_cols]

    # Preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
        ]
    )

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    return X_train, X_test, y_train, y_test, preprocessor