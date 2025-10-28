## main
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os, argparse
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import LabelEncoder
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn_features.transformers import DataFrameSelector
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score, roc_curve, auc
from sklearn.preprocessing import label_binarize
from mlflow.models.signature import infer_signature

import warnings
warnings.filterwarnings('ignore')

#--------------------------------[ Data preprocessing ]-------------------------------------

## Read the Dataset
TRAIN_PATH = os.path.join(os.getcwd(), 'global_cancer_patients_2015_2024.csv')
df = pd.read_csv(TRAIN_PATH)

def categorize_severity(score):
    if 0 <= score <= 3:
        return 0
    elif 3 < score <= 7:
        return 1
    elif 7 < score <= 10:
        return 2
    else:
        return 'unknown'  # Handle potential out-of-range values

def preprocess_data(df):
    df.dropna(inplace=True)

    # Drop Patient_ID column
    if 'Patient_ID' in df.columns:
        df.drop(columns=['Patient_ID'], inplace=True)

    # Encode Gender and Cancer_Stage
    df['Gender'] = df['Gender'].replace({'Male': 2, 'Female': 1, 'Other': 0})
    df['Cancer_Stage'] = df['Cancer_Stage'].replace({
        'Stage 0': 0, 'Stage I': 1, 'Stage II': 2, 'Stage III': 3, 'Stage IV': 4
    })

    # Label encode Country_Region and Cancer_Type
    le = LabelEncoder()
    df['Country_Region'] = le.fit_transform(df['Country_Region'])
    df['Cancer_Type'] = le.fit_transform(df['Cancer_Type'])
    
    # Create Severity Category
    df['Severity_Category'] = df['Target_Severity_Score'].apply(categorize_severity)

    return df

# Apply preprocessing
df_processed = preprocess_data(df)

#---------------------------------------------------------------------------------------------

x = df_processed.drop(columns=['Target_Severity_Score', 'Severity_Category'])
y = df_processed['Severity_Category']

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

## --------------------- Modeling ---------------------------- ##

def train_model(X_train, y_train, plot_name, n_estimators, max_depth, class_weight=None):
    mlflow.set_experiment(f'Cancer-patients')
    with mlflow.start_run() as run:
        mlflow.set_tag('clf', 'RandomForest')

        # Initialize Random Forest
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=45,
            class_weight=class_weight
        )
        clf.fit(X_train, y_train)
        y_pred_test = clf.predict(X_test)
        
        # ✅ FIXED: Multiclass F1-score
        f1_test = f1_score(y_test, y_pred_test, average='weighted')
        acc_test = accuracy_score(y_test, y_pred_test)

        # Log parameters, metrics, and model 
        mlflow.log_params({'n_estimators': n_estimators, 'max_depth': max_depth})
        mlflow.log_metrics({'accuracy': acc_test, 'f1-score': f1_test})

        # Add MLflow model signature and input example
        signature = infer_signature(X_train, clf.predict(X_train))
        input_example = X_train.head(1)

        mlflow.sklearn.log_model(
            sk_model=clf,
            artifact_path=f'{clf.__class__.__name__}/{plot_name}',
            signature=signature,
            input_example=input_example
        )

        # Confusion Matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(confusion_matrix(y_test, y_pred_test), annot=True, fmt='d', cmap='Blues')
        plt.title(f'{plot_name} - Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        conf_matrix_fig = plt.gcf()
        mlflow.log_figure(conf_matrix_fig, f'{plot_name}_conf_matrix.png')
        plt.close()

        # ✅ Multiclass ROC curve
        y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
        y_pred_bin = label_binarize(y_pred_test, classes=[0, 1, 2])

        fpr, tpr, _ = roc_curve(y_test_bin.ravel(), y_pred_bin.ravel())
        roc_auc = auc(fpr, tpr)

        plt.figure()
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        roc_fig = plt.gcf()
        mlflow.log_figure(roc_fig, f'{plot_name}_roc_curve.png')
        plt.close()


def main(n_estimators: int, max_depth: int):
    train_model(
        X_train=X_train, 
        y_train=y_train, 
        plot_name='RandomForest_without_imbalance', 
        n_estimators=n_estimators, 
        max_depth=max_depth, 
        class_weight=None
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_estimators', '-n', type=int, default=100)
    parser.add_argument('--max_depth', '-d', type=int, default=15)
    args = parser.parse_args()

    main(n_estimators=args.n_estimators, max_depth=args.max_depth)
