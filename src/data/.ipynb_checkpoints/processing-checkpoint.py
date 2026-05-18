import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder

# Load data
def load_data_csv():
    data_path = "../../data/raw/hantavirus_clinical.csv"
    df = pd.read_csv(data_path)
    print(f"Loaded data shape: {df.shape}")
    return df

# Data imputation
def data_imputation(df):
    df = df.fillna(0)
    print('Imputed data')
    return df

def encode_df(df,encoder='OneHotEncoder'):
    # Encode
    # Dependent variable to 0,1
    df['outcome'] = df['outcome'].map({'Recovered': 1, 'Deceased': 0})
    categorical_columns = df.select_dtypes(include=['object']).columns
    
    if encoder == 'OneHotEncoder':
        encoder = OneHotEncoder(sparse_output=False)
        encoded = encoder.fit_transform(df[categorical_columns])
        df = pd.get_dummies(df, columns=categorical_columns, drop_first=True)
    elif encoder == 'le':
        le = LabelEncoder()
        for col in categorical_columns:
            df[col] = le.fit_transform(df[col])
            
    print(f'encoded {encoder}')
    return df


# Feature engineering
def prepare_features(df):
    df_clean = df.dropna()
    X = df_clean.drop('outcome', axis=1)
    y = df_clean['outcome']
    return X, y    

# split data
def split_data(X,y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    return X_train, X_test, y_train, y_test

# sampling fuction
def balanced_data(X_train,X_test,y_train,y_test, method='oversample'):
    if method == 'undersample':
        sampler = RandomUnderSampler(random_state=42)
    elif method == 'oversample':
        sampler = SMOTE(random_state=42)
    X_balanced, y_balanced = sampler.fit_resample(X_train,y_train)
    print(f'method: {method}')
    return X_balanced, X_test, y_balanced, y_test

def processed_data(method='oversample', encoder='OneHotEncoder'):
    df = load_data_csv()
    df = data_imputation(df)
    df = encode_df(df,encoder)
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train, X_test, y_train, y_test = balanced_data(X_train, X_test, y_train, y_test, method)
    return X_train, X_test, y_train, y_test
    return df