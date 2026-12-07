
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import os

def load_and_pivot_features(input_path):
    """
    Loads data and pivots to (Subject x Feature) matrix.
    Returns X, y, feature_names, subjects
    """
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    
    # Create unique feature names
    df['Feature_Name'] = df['band'] + '_' + df['metric'] + '_Run' + df['Run'].astype(str)
    
    # Pivot
    pivoted = df.pivot_table(index='Subject', columns='Feature_Name', values='Metric_Value')
    
    # Handle missing
    if pivoted.isnull().values.any():
        print(f"Warning: {pivoted.isnull().sum().sum()} missing values found. Imputing with column mean.")
        pivoted = pivoted.fillna(pivoted.mean())
        
    # Categories
    categories = df[['Subject', 'Category']].drop_duplicates().set_index('Subject')
    categories = categories.loc[pivoted.index]
    
    X = pivoted.values
    y = categories['Category'].values
    subjects = pivoted.index.values
    feature_names = pivoted.columns.values
    
    return X, y, feature_names, subjects

def run_loso_pca_validation(X, y, subjects, kernel='linear', output_dir='.'):
    """
    Performs LOSO with PCA inside the loop.
    """
    n_subjects = len(subjects)
    y_true_all = []
    y_pred_all = []
    
    print(f"\n--- Running LOSO with PCA + SVM ({kernel.upper()}) ---")
    
    for i in range(n_subjects):
        # Leave out subject i
        test_idx = [i]
        train_idx = [j for j in range(n_subjects) if j != i]
        
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # 1. Scaling (Fit on Train)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 2. PCA (Fit on Train)
        # Retain 95% variance
        pca = PCA(n_components=0.95, random_state=42)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_test_pca = pca.transform(X_test_scaled)
        
        # 3. SVM Training
        model = SVC(kernel=kernel, class_weight='balanced', random_state=42)
        model.fit(X_train_pca, y_train)
        
        # 4. Prediction
        pred = model.predict(X_test_pca)[0]
        
        y_true_all.append(y_test[0])
        y_pred_all.append(pred)
        
    # Evaluation
    acc = accuracy_score(y_true_all, y_pred_all)
    conf_mat = confusion_matrix(y_true_all, y_pred_all, labels=['Improved', 'No Improvement', 'Worsened'])
    
    print(f"Overall LOSO Accuracy: {acc:.2%}")
    print("Confusion Matrix:")
    print(conf_mat)
    
    # Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(conf_mat, annot=True, fmt='d', cmap='Greens',
                xticklabels=['Improved', 'No Imp', 'Worsened'],
                yticklabels=['Improved', 'No Imp', 'Worsened'])
    plt.title(f'PCA + SVM ({kernel}) LOSO Confusion Matrix\nAccuracy: {acc:.2%}')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'svm_pca_{kernel}_confusion_matrix.png'))
    plt.close()
    
    return acc

def run_analysis(input_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    X, y, feature_names, subjects = load_and_pivot_features(input_path)
    print(f"Feature matrix shape: {X.shape}")
    
    kernels = ['linear', 'rbf', 'poly']
    results = {}
    
    for k in kernels:
        results[k] = run_loso_pca_validation(X, y, subjects, kernel=k, output_dir=output_dir)
        
    print("\n--- Summary (PCA Features) ---")
    for k, acc in results.items():
        print(f"SVM {k.upper()}: {acc:.2%}")

if __name__ == "__main__":
    run_analysis('results/full_rest/complete_dataset_with_behavioral_and_fits.csv', 'results/full_rest/classification_pca')
