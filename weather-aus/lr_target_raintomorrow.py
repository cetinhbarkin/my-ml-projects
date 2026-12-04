#Preprocessing For The Data "usedcars.csv"
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression,LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import accuracy_score,confusion_matrix
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
import joblib




def graph1(dataFrame : pd.DataFrame, x_col : str ,color : str, y : str | None = None) -> px.Figure:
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

    raw_df = pd.read_csv(r"Weather AUS\weatherAUS.csv")
    
    # print(raw_df.info())

    raw_df = raw_df.dropna(subset=['RainToday','RainTomorrow']) #Dropping out arrays that has specific null variables.

    #A way to split data to train-test-val

    # train_val_df, test_df = train_test_split(raw_df,test_size=0.2,random_state=42)
    # train_df, val_df = train_test_split(train_val_df,test_size=0.25,random_state=42)
    
    #Another way - Split them by the time. - Past to future - 

    year = pd.to_datetime(raw_df.Date).dt.year  
    train_df, test_df, val_df = raw_df[year < 2015] , raw_df[year == 2015] , raw_df[year > 2015]

    # graph1(raw_df,x_col="Date" , color="RainTomorrow").show()

    # print('train_df.shape :', train_df.shape)
    # print('test_df.shape :', test_df.shape)
    # print('val_df.shape :', val_df.shape)

    #Input and Target Columns

    input_cols = raw_df.columns[1:-1] #Don't take Date because it is unnecessary and unrelevant with regessions and classifications,
                                        #Also don't take the target column - RainTomorrow - in this case beacause this is what we want the model to guess.

    target_cols = "RainTomorrow"

    train_inputs = train_df[input_cols].copy()
    val_inputs = val_df[input_cols].copy()
    test_inputs = test_df[input_cols].copy()

    train_targets = train_df[target_cols].copy()
    val_targets = val_df[target_cols].copy()
    test_targets = test_df[target_cols].copy()

    numerical_cols , categorical_cols = get_column_types(train_inputs= train_inputs)

    #-------Imputing Missing Numeric Data--------

    imputer = SimpleImputer(strategy="mean")

    imputer.fit(train_inputs[numerical_cols])

    train_inputs[numerical_cols] = imputer.transform(train_inputs[numerical_cols])
    val_inputs[numerical_cols] = imputer.transform(val_inputs[numerical_cols])
    test_inputs[numerical_cols] = imputer.transform(test_inputs[numerical_cols])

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


    # train_inputs[encoded_cols] = encoder.transform(train_inputs[categorical_cols])
    # val_inputs[encoded_cols] = encoder.transform(val_inputs[categorical_cols])
    # test_inputs[encoded_cols] = encoder.transform(test_inputs[categorical_cols])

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

    #--------Saving Processed Data to Disk

    import pyarrow

    # train_inputs.to_parquet('train_inputs.parquet')
    # val_inputs.to_parquet('val_inputs.parquet')
    # test_inputs.to_parquet('test_inputs.parquet')

    # pandas.DataFrame(train_targets).to_parquet('train_targets.parquet')
    # pandas.DataFrame(val_targets).to_parquet('val_targets.parquet')
    # pandas.DataFrame(test_targets).to_parquet('test_targets.parquet')


    # #We can read the data back using pandas.read_parquet.

    # train_inputs = pandas.read_parquet('train_inputs.parquet')
    # val_inputs = pandas.read_parquet('val_inputs.parquet')
    # test_inputs = pandas.read_parquet('test_inputs.parquet')

    # train_targets = pandas.read_parquet('train_targets.parquet')[target_col]
    # val_targets = pandas.read_parquet('val_targets.parquet')[target_col]
    # test_targets = pandas.read_parquet('test_targets.parquet')[target_col]


    # joblib.dump(
        # {
            # "imputer": imputer,
            # "scaler": scaler,
            # "encoder": encoder,
            # "numerical_cols": numerical_cols,
            # "categorical_cols": categorical_cols,
            # "input_cols": input_cols,
            # "target_cols": target_cols,
        # },
        # "preprocessors.joblib",
    # )

    # Later on, you can use them.

    # artifacts = joblib.load("preprocessors.joblib")
    # scaler = artifacts["scaler"]

    #-------------Training A Logictic Regression Model----------------

    #Model -> Inputs and Outputs -> Erorr and Los -> Optimiation.

    X_train = train_inputs[numerical_cols + encoded_cols]
    X_val = val_inputs[numerical_cols + encoded_cols]
    X_test = test_inputs[numerical_cols + encoded_cols]


    model = LogisticRegression(
        class_weight={"No": 1, "Yes": 1.25},
        tol= 0.00005
        )
    
    
    model.fit(X_train,train_targets)

    train_preds = model.predict(X_train) # Yes / No

    train_probs = model.predict_proba(X_train) # 0% to 100% , you can see if the model is certain about its predictions.

    # print(accuracy_score(train_targets,train_preds))

    def predict_and_plot(model, inputs, targets, name=''):
        preds = model.predict(inputs)

        accuracy = accuracy_score(targets, preds)
        print(f"{name} accuracy: {accuracy * 100:.2f}%")

        labels = model.classes_                      # ['No', 'Yes']
        cf_norm = confusion_matrix(targets, preds, labels=labels, normalize='true')
        cf_count = confusion_matrix(targets, preds, labels=labels)

        # "95.0%\n(12,345)" in each cell
        annot = np.array([
            [f"{p:.1%}\n({c:,})" for p, c in zip(p_row, c_row)]
            for p_row, c_row in zip(cf_norm, cf_count)
        ])

        plt.figure(figsize=(6, 5))
        sns.heatmap(cf_norm, annot=annot, fmt='', cmap='Blues',
                    vmin=0, vmax=1,
                    xticklabels=labels, yticklabels=labels)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title(f'{name} Confusion Matrix')
        plt.show()

        return preds

    predict_and_plot(model,X_val,val_targets, 'Training' ) # 85.41%

    predict_and_plot(model , X_test, test_targets, 'Test') #84.25%


    def random_guess(inputs):
        return np.random.choice(["No", "Yes"], len(inputs))

    def all_no(inputs):
        return np.full(len(inputs), "No")

    accuracy_score(test_targets,random_guess(X_test)) #Near 50%

    accuracy_score(test_targets,all_no(X_test)) #Near 77%

    #It seems like this model did better than the "dumb" and "random" model!

    #Making predictions on a single input

    new_input = {'Date': '2021-06-19',
                'Location': 'Katherine',
                'MinTemp': 10.2,
                'MaxTemp': 23.2,
                'Rainfall': 23.2,
                'Evaporation': 4.2,
                'Sunshine': 10.2,
                'WindGustDir': 'NNW',
                'WindGustSpeed': 52.0,
                'WindDir9am': 'NW',
                'WindDir3pm': 'NNE',
                'WindSpeed9am': 0.0,
                'WindSpeed3pm': 20.0,
                'Humidity9am': 89.0,
                'Humidity3pm': 58.0,
                'Pressure9am': 50.8,
                'Pressure3pm': 200.5,
                'Cloud9am': 8.0,
                'Cloud3pm': 5.0,
                'Temp9am': 25.7,
                'Temp3pm': 33.0,
                'RainToday': 'Yes'} #Changing these values may be helpful to find data leaks if there are any.

    #Do the same preprocessing steps like this is the database you're going to train your model with.

    def predict_input(single_input: dict, artifacts: dict, model):
        new_input_df = pd.DataFrame([single_input])

        imputer = artifacts["imputer"]
        scaler = artifacts["scaler"]
        encoder = artifacts["encoder"]
        numerical_cols = artifacts["numerical_cols"]
        categorical_cols = artifacts["categorical_cols"]
        encoded_cols = list(encoder.get_feature_names_out(categorical_cols))

        new_input_df[numerical_cols] = imputer.transform(new_input_df[numerical_cols])
        new_input_df[numerical_cols] = scaler.transform(new_input_df[numerical_cols])
        new_input_df = encode_categoricals(new_input_df, encoder, categorical_cols, encoded_cols)

        X_new = new_input_df[numerical_cols + encoded_cols]
        return model.predict(X_new)[0], float(model.predict_proba(X_new)[0][1])

    """
    print(
        predict_input(
            new_input,
            artifacts={
                "imputer": imputer,
                "scaler": scaler,
                "encoder": encoder,
                "numerical_cols": numerical_cols,
                "categorical_cols": categorical_cols,
                "input_cols": input_cols,
                "target_cols": target_cols,
                },
            model= model)
        )
    """

    

    # print(prediction, prob)

    #Saving and Loading Trained Models
if __name__ == "__main__":
    main()

#TODO: Might consider to do different type of imputing for the categorical data.

#TODO: Might need to adjust LogisticRegression Parameters with gridSearchCV,
# with essential parameters like C, class_weight, tol, max_iter and such.
#Usage Guide:

"""
from sklearn.model_selection import GridSearchCV

model = LogisticRegression(max_iter=2000)

param_grid = {
    "C": [0.01, 0.1, 1, 10, 100],
    "solver": ["lbfgs", "liblinear"],
    "class_weight": [None, "balanced"]
}

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy"
)

grid_search.fit(X_train, y_train)

print(grid_search.best_params_)
print(grid_search.best_score_)
"""
