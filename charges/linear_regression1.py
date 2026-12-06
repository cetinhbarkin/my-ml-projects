# Linear Regression Model For charges.csv, targeting 'charges'

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder,LabelEncoder,OrdinalEncoder,TargetEncoder
from sklearn.model_selection import train_test_split
from pathlib import Path

def main(): # TODO: Improve The Models accuracy to at least 80&

    #Before the start: It is assumed that this charges.csv data is compatible enough with the real-world statistics to train a model with it.

    #Reach to the file path
    BASE_DIR = Path(__file__).resolve().parent
    CSV_PATH = BASE_DIR / "charges.csv"

    raw_df = pd.read_csv(CSV_PATH)



    # print(raw_df.info()) #There isn't any null value found

    #-> Possible columns that I can throw: Age, children,bmi

    train_df,val_test_df = train_test_split(raw_df,test_size=0.4,random_state=42)
    val_df,test_df = train_test_split(val_test_df,test_size=0.5,random_state=42)

    #--------- Numerical-Categorical Cols --------
    
    numerical_cols = raw_df.select_dtypes(include=np.number).columns.tolist()
    numerical_cols.remove("charges")
    categorical_cols = raw_df.select_dtypes(exclude=np.number).columns.tolist()


    # print(numerical_cols)
    # print(categorical_cols)

    #---------- Input-Target Columns -------------

    target_col = "charges"

    input_col = raw_df.drop(columns=[target_col]).columns.tolist()

    
    train_targets = train_df[target_col]
    val_targets = val_df[target_col]
    test_targets = test_df[target_col]


    # print(input_col)

    #------------- Encoding ---------
    encoder = OneHotEncoder(sparse_output=False)

    encoder.fit(train_df[categorical_cols])

    encoded_cols = encoder.get_feature_names_out(categorical_cols)

    for dataFrame in [train_df,val_df,test_df]:
        dataFrame[encoded_cols] = encoder.transform(dataFrame[categorical_cols])

    #------------- Scaling --------------

    scaler = MinMaxScaler()

    scaler.fit(train_df[numerical_cols])

    for dataFrame in [train_df,val_df,test_df]:
        dataFrame[numerical_cols] = scaler.transform(dataFrame[numerical_cols])

    #Creating the model.

    cols = np.concatenate((numerical_cols,encoded_cols))
    X_train = train_df[cols]
    X_val = val_df[cols]
    X_test = test_df[cols]

    # for column in X_train.columns.to_list():
    #     print(f"Correlation of {column} with charges: {X_train[column].corr(train_targets):.4f}")

    
    

    model = LinearRegression()

    model.fit(X_train,train_targets)

    print(f"Train R²: {model.score(X_train, train_targets):.4f}")
    print(f"Val R²  : {model.score(X_val, val_targets):.4f}")
    print(f"Test R² : {model.score(X_test, test_targets):.4f}")
    

if __name__ == "__main__":
    main()