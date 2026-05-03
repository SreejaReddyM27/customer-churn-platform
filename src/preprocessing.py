import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_data(path):
    return pd.read_excel(path)

def preprocess(df):
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

    df['AvgMonthlySpend'] = df['TotalCharges'] / (df['tenure'] + 1)

    le = LabelEncoder()
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = le.fit_transform(df[col])

    X = df.drop(['Churn', 'customerID'], axis=1)
    y = df['Churn']

    return X, y
