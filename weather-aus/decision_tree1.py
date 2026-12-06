
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from pathlib import Path
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

def graph1(dataFrame : pd.DataFrame, x_col : str ,color : str, y : str | None = None) -> go.Figure:
    return px.histogram(dataFrame, x=x_col , title= "" , color= color,y= y)

def get_column_types(train_inputs : pd.DataFrame) -> tuple[list[str] , list[str]]:
    numericals = train_inputs.select_dtypes(np.number).columns.tolist()
    categoricals = train_inputs.select_dtypes(exclude=np.number).columns.tolist()
    return (numericals,categoricals)

def main():
    sns.set_style('darkgrid')
    matplotlib.rcParams['font.size'] = 14
    matplotlib.rcParams['figure.figsize'] = (10, 6)
    matplotlib.rcParams['figure.facecolor'] = '#00000000'

    raw_df = pd.read_csv(Path(__file__).parent / "weatherAUS.csv")
    
    raw_df = raw_df.dropna(subset=['RainTomorrow']) 

    year = pd.to_datetime(raw_df.Date).dt.year

    train_df = raw_df[year < 2015]
    val_df = raw_df[year == 2015]
    test_df = raw_df[year > 2015]

    #Input and Target Columns

    target_cols = "RainTomorrow"
    input_cols = raw_df.drop(columns=["Date", target_cols]).columns.tolist()


    train_inputs, train_targets = train_df[input_cols], train_df[target_cols]
    val_inputs, val_targets = val_df[input_cols], val_df[target_cols]
    test_inputs, test_targets = test_df[input_cols], test_df[target_cols]


    numerical_cols , categorical_cols = get_column_types(train_inputs= train_inputs)

    #-------Imputing Missing Numeric / Categorical Data--------

    #----Numeric Data

    imputer = SimpleImputer(strategy="mean")

    imputer.fit(train_inputs[numerical_cols])

    train_inputs[numerical_cols] = imputer.transform(train_inputs[numerical_cols])
    val_inputs[numerical_cols] = imputer.transform(val_inputs[numerical_cols])
    test_inputs[numerical_cols] = imputer.transform(test_inputs[numerical_cols])

    #----Categorical Data
    
    categorical_imputer = SimpleImputer(
    strategy="most_frequent"
    )

    train_inputs[categorical_cols] = (
        categorical_imputer.fit_transform(
            train_inputs[categorical_cols]
        )
    )

    val_inputs[categorical_cols] = (
        categorical_imputer.transform(
            val_inputs[categorical_cols]
        )
    )

    test_inputs[categorical_cols] = (
        categorical_imputer.transform(
            test_inputs[categorical_cols]
        )
    )
    #----------Numeric Scaling----------

    scaler = MinMaxScaler()

    scaler.fit(train_inputs[numerical_cols])

    train_inputs[numerical_cols] = scaler.transform(train_inputs[numerical_cols])
    val_inputs[numerical_cols] = scaler.transform(val_inputs[numerical_cols])
    test_inputs[numerical_cols] = scaler.transform(test_inputs[numerical_cols])

    
    #--------Categorical Encoder---------
    
    from sklearn.preprocessing import OneHotEncoder

    encoder = OneHotEncoder(handle_unknown='ignore',sparse_output=False)

    encoder.fit(train_inputs[categorical_cols])

    encoded_cols = list(encoder.get_feature_names_out(categorical_cols))



    def encode_categoricals(df, encoder, categorical_cols, encoded_cols):
        encoded_df = pd.DataFrame(
            encoder.transform(df[categorical_cols]),
            columns=encoded_cols,
            index=df.index,
        )
        return pd.concat([df, encoded_df], axis=1)

    train_inputs = encode_categoricals(train_inputs, encoder, categorical_cols, encoded_cols)
    val_inputs = encode_categoricals(val_inputs, encoder, categorical_cols, encoded_cols)
    test_inputs = encode_categoricals(test_inputs, encoder, categorical_cols, encoded_cols)

    #-------------Training A Decision Tree Model----------------

    model = DecisionTreeClassifier(
    max_depth = 9,
    ccp_alpha = 0.00008,
    min_samples_leaf = 100,
    random_state=42,
    )

    feature_cols = numerical_cols + encoded_cols

    model.fit(train_inputs[feature_cols],train_targets)

    test_preds = model.predict(test_inputs[feature_cols])

    print(f"Model Train Score: {model.score(train_inputs[feature_cols],train_targets) * 100:.4f}")
    print(f"Model Validation Score: {model.score(val_inputs[feature_cols],val_targets) * 100:.4f}")
    print(f"Model Test Score: {model.score(test_inputs[feature_cols],test_targets) * 100:.4f}")

    print(classification_report(test_targets,test_preds))

    # Creating dummy models' accuracies 

    def random_guess(inputs):
            rng = np.random.default_rng(42)
    
            return rng.choice(
                ["No", "Yes"],
                size=len(inputs),
                p=[0.5, 0.5]
            )
    
    def all_no(inputs):
        return np.full(len(inputs), "No")

    print(f"Random guess (test): {accuracy_score(test_targets, random_guess(test_inputs)) * 100:.2f}%")
    print(f"Always 'No' (test): {accuracy_score(test_targets, all_no(test_inputs)) * 100:.2f}%")
    

if __name__ == "__main__":
    main()