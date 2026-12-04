# Importing the required libraries
import pandas as pd
import numpy as np
import pickle

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Importing the training and testing datasets
train_data = pd.read_csv('./data/train.csv')
test_data = pd.read_csv('./data/test.csv')

# Separating the training features and the target value
x = train_data.drop('Survived', axis=1)
y = train_data['Survived']

# Finding the values to fill the NaN in the respective column
mean_age = np.floor(x['Age'].mean())
embarked = x['Embarked'].mode()[0]

# Defining the functions to clean the data
def clean_data(df):
    data = df.copy()

    data = data.drop(['PassengerId','Name','Ticket','Cabin'], axis=1)
    data['Sex'] = data['Sex'].map({'male':0, 'female':1})
    data['Age'] = data['Age'].fillna(mean_age)
    data['Embarked'] = data['Embarked'].fillna(embarked)
    data['Embarked'] = data['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

    return data

# Loading the clean data into vairables
X = clean_data(x)
test = clean_data(test_data)

# Standardizing the features before training
scalar = StandardScaler()
X = scalar.fit_transform(X)
test = scalar.transform(test)

# Training the model and exporting the results into submission.csv 
if X is not None and test is not None:
    try:
        x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        # Initiating the XGBoost classifier model for training
        #model= XGBClassifier(n_estimators=200, learning_rate=0.02, booster='gbtree', max_depth=5, reg_lambda=2.0,
          #                 reg_alpha=0.5, subsample=0.8, colsample_bytree=0.8, eval_metric='logloss', random_state=42)

        model = RandomForestClassifier(n_estimators=200, criterion='gini', max_depth=6, random_state=42, bootstrap=True)

        # Fiting model
        model.fit(x_train, y_train)

        # Predicting testing datasets value
        y_pred = model.predict(x_test)

        # Calculating the accuracy score of the model
        accu = accuracy_score(y_test, y_pred)
        print(f'Accuracy score: {accu}')

        # Predicting the value
        test_pred = model.predict(test)

        test_data['Survived'] = test_pred
        test_data.to_csv('./submission.csv', sep=',',columns=['PassengerId','Survived'], index=False)

        artifacts = {
        'model': model,
        'scaler': scalar,
        'mean_age': mean_age,
        'embarked': embarked,
        'feature_columns': ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
        }

        with open('./titanic_xgb_artifacts.pkl', 'wb') as f:
            pickle.dump(artifacts, f)

        print('Artifacts saved to titanic_xgb_artifacts.pkl')

    except Exception as e:
        print(f'Erorr: {e}')