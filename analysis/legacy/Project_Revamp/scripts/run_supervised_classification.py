
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from scipy.stats import linregress
import os

def extract_slope_features(df):
    """
    Extracts slope of each metric/band combination over runs for each subject.
    Returns X (features), y (labels), feature_names, subject_ids
    """
    bands = df['band'].unique()
    metrics = df['metric'].unique()
    subjects = df['Subject'].unique()
    
    features = []
    labels = []
    valid_subjects = []
    
    # We need to ensure consistent feature order
    feature_names_ordered = []
    for band in bands:
        for metric in metrics:
            feature_names_ordered.append(f"{band}_{metric}_slope")
            
    print(f"Extracting {len(feature_names_ordered)} slope features for {len(subjects)} subjects...")
    
    for sub in subjects:
        sub_df = df[df['Subject'] == sub]
        
        # Check runs
        runs = sub_df['Run'].unique()
        if len(runs) < 2:
            continue
            
        cat = sub_df['Category'].iloc[0]
        
        sub_feats = []
        
        for band in bands:
            for metric in metrics:
                combo_df = sub_df[(sub_df['band'] == band) & (sub_df['metric'] == metric)]
                combo_df = combo_df.sort_values('Run')
                
                x = combo_df['Run'].values
                y = combo_df['Metric_Value'].values
                
                if len(x) < 2:
                    slope = 0
                else:
                    res = linregress(x, y)
                    slope = res.slope
                    if np.isnan(slope): slope = 0
                
                sub_feats.append(slope)
        
        features.append(sub_feats)
        labels.append(cat)
        valid_subjects.append(sub)
        
    return np.array(features), np.array(labels), feature_names_ordered, valid_subjects

def run_loso_validation(X, y, subjects, kernel='linear', output_dir='.'):
    """
    Performs Leave-One-Subject-Out Cross-Validation
    """
    n_subjects = len(subjects)
    y_true_all = []
    y_pred_all = []
    
    # Store feature importances for linear kernel
    # We will average the coefs across folds
    feature_importances = []
    
    print(f"\n--- Running LOSO with SVM ({kernel.upper()}) ---")
    
    scaler = StandardScaler()
    
    for i in range(n_subjects):
        # Leave out subject i
        test_idx = [i]
        train_idx = [j for j in range(n_subjects) if j != i]
        
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Scale based on training set ONLY
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train
        model = SVC(kernel=kernel, class_weight='balanced', random_state=42)
        model.fit(X_train_scaled, y_train)
        
        # Predict
        pred = model.predict(X_test_scaled)[0]
        
        y_true_all.append(y_test[0])
        y_pred_all.append(pred)
        
        # Capture coefficients if linear
        if kernel == 'linear':
            # shape: (n_classes_one_vs_one, n_features) if >2 classes
            # For 3 classes (Improved, No, Worsened), SVC uses one-vs-one.
            # We can just store the raw coefs and average them later to check magnitude.
            feature_importances.append(np.abs(model.coef_).mean(axis=0)) 
            
    # Evaluation
    acc = accuracy_score(y_true_all, y_pred_all)
    conf_mat = confusion_matrix(y_true_all, y_pred_all, labels=['Improved', 'No Improvement', 'Worsened'])
    
    print(f"Overall LOSO Accuracy: {acc:.2%}")
    print("Confusion Matrix:")
    print(conf_mat)
    
    # Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(conf_mat, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Improved', 'No Imp', 'Worsened'],
                yticklabels=['Improved', 'No Imp', 'Worsened'])
    plt.title(f'SVM ({kernel}) LOSO Confusion Matrix\nAccuracy: {acc:.2%}')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'svm_{kernel}_confusion_matrix.png'))
    plt.close()
    
    return acc, feature_importances

def run_analysis(input_path, output_dir):
    df = pd.read_csv(input_path)
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Extract Features
    X, y, feature_names, subjects = extract_slope_features(df)
    print(f"Feature shape: {X.shape}")
    
    # 2. Run LOSO for Linear, RBF, Poly
    kernels = ['linear', 'rbf', 'poly']
    results = {}
    
    avg_feat_imp = None
    
    for k in kernels:
        acc, imports = run_loso_validation(X, y, subjects, kernel=k, output_dir=output_dir)
        results[k] = acc
        if k == 'linear':
            # Average feature importance across all folds
            # imports is a list of arrays
            avg_feat_imp = np.mean(imports, axis=0)
            
    # 3. Plot Feature Importance (for Linear)
    if avg_feat_imp is not None:
        feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': avg_feat_imp})
        feat_df = feat_df.sort_values('Importance', ascending=False).head(15)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(data=feat_df, x='Importance', y='Feature', palette='viridis')
        plt.title('Top 15 Most Discriminative Neural Adaptations (Linear SVM)')
        plt.xlabel('Average Abs Coefficient Weight')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'svm_linear_feature_importance.png'))
        print(f"Top 5 Features:\n{feat_df.head(5)}")

    print("\n--- Summary ---")
    for k, acc in results.items():
        print(f"SVM {k.upper()}: {acc:.2%}")

if __name__ == "__main__":
    run_analysis('results/full_rest/complete_dataset_with_behavioral_and_fits.csv', 'results/full_rest/classification')
