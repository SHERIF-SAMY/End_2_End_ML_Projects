## main
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os, argparse
from imblearn.over_sampling import SMOTE
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn_features.transformers import DataFrameSelector
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score, roc_curve, auc

import warnings
warnings.filterwarnings('ignore')

#--------------------------------[ Data preprocessing ]-------------------------------------

## Read the Dataset
TRAIN_PATH = os.path.join(os.getcwd(), 'loan_approval_dataset.csv')
df = pd.read_csv(TRAIN_PATH)

def preprocess_data(df):
    """
    Performs preprocessing steps on the loan approval dataset.

    Args:
        df: pandas DataFrame containing the loan approval data.

    Returns:
        pandas DataFrame with preprocessing applied.
    """
    # Drop the 'loan_id' column
    df = df.drop(columns=['loan_id'])

    # Label encode ' education' and ' self_employed'
    df[' education'] = df[' education'].replace({' Graduate': 1, ' Not Graduate': 0})
    df[' self_employed'] = df[' self_employed'].replace({' Yes': 1, ' No': 0})
    df[' loan_status'] = df[' loan_status'].replace({' Approved': 1, ' Rejected': 0})
    return df

df_processed = preprocess_data(df)

#------------------------------------------------------------------------------------

x = df_processed.drop(columns=[' loan_status'])
y = df_processed[' loan_status']

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

## --------------------- Modeling ---------------------------- ##

def train_model(X_train, y_train, plot_name, n_estimators, max_depth, class_weight=None):

    mlflow.set_experiment(f'loan-status-1')
    with mlflow.start_run() as run:
        mlflow.set_tag('clf', 'forest')

        # Try random forest
        clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, 
                                     random_state=45, class_weight=class_weight)
        clf.fit(X_train, y_train)
        y_pred_test = clf.predict(X_test)
        
        ## metrics
        f1_test = f1_score(y_test, y_pred_test)
        acc_test = accuracy_score(y_test, y_pred_test)

        # Log params, metrics, and model 
        mlflow.log_params({'n_estimators': n_estimators, 'max_depth': max_depth})
        mlflow.log_metrics({'accuracy': acc_test, 'f1-score': f1_test})
        mlflow.sklearn.log_model(clf, f'{clf.__class__.__name__}/{plot_name}')

        ## Plot the confusion matrix and save it to mlflow
        plt.figure(figsize=(10, 6))
        sns.heatmap(confusion_matrix(y_test, y_pred_test), annot=True, cbar=False, fmt='.2f', cmap='Blues')
        plt.title(f'{plot_name}')
        plt.xticks(ticks=np.arange(2) + 0.5, labels=[False, True])
        plt.yticks(ticks=np.arange(2) + 0.5, labels=[False, True])


        # Save the plot to MLflow
        conf_matrix_fig = plt.gcf()
        mlflow.log_figure(figure=conf_matrix_fig, artifact_file=f'{plot_name}_conf_matrix.png')
        plt.close()


        # Compute ROC curve and AUC
        fpr, tpr, _ = roc_curve(y_test, y_pred_test)
        roc_auc = auc(fpr, tpr)

        # Plot ROC curve and save it to mlflow
        plt.figure()
        plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")

        # Save the plot to MLflow
        roc_fig = plt.gcf()
        mlflow.log_figure(figure=roc_fig, artifact_file=f'{plot_name}_roc_curve.png')
        plt.close()



def main(n_estimators: int, max_depth: int):

    # ---------------- Calling the above function -------------------- ##

    ## 1. without considering the imabalancing data
    train_model(X_train=X_train, y_train=y_train, plot_name='without-imbalance', 
                n_estimators=n_estimators, max_depth=max_depth, class_weight=None)


if __name__ == '__main__':
    ## Take input from user via CLI using argparser library
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_estimators', '-n', type=int, default=100)
    parser.add_argument('--max_depth', '-d', type=int, default=10)
    args = parser.parse_args()

    ## Call the main function
    main(n_estimators=args.n_estimators, max_depth=args.max_depth)