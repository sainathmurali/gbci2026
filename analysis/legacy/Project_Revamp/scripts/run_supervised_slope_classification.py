import pandas as pd
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, classification_report
import warnings

# --- Set larger global font sizes ---
plt.rcParams.update({
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'figure.titlesize': 20,
    'legend.fontsize': 12
})

def parse_args():
    parser = argparse.ArgumentParser(description='Supervised classification of subject metric slopes.')
    parser.add_argument('--method', type=str, required=True, choices=['full_rest', 'epoched_rest', 'trialwise_rest'],
                        help='The rest method to analyze.')
    return parser.parse_args()

def run_loso_classification(X, y, groups, clf):
    """Performs Leave-One-Subject-Out classification."""
    logo = LeaveOneGroupOut()
    y_true = []
    y_pred = []
    
    for train_index, test_index in logo.split(X, y, groups):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        # Scale locally to prevent data leakage
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        clf.fit(X_train_scaled, y_train)
        y_pred.extend(clf.predict(X_test_scaled))
        y_true.extend(y_test)
        
    return np.array(y_true), np.array(y_pred)

def main():
    args = parse_args()
    method = args.method
    
    input_file = f"results/{method}/explanation/subject_metric_slopes.csv"
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found. Please run generate_slope_explanation.py first.")
        return

    output_dir = f"results/{method}/supervised_slopes"
    plot_dir = f"plots/{method}/supervised_slopes"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    print(f"Loading slope data from {input_file}...")
    df = pd.read_csv(input_file)
    
    # Identify metadata and feature columns
    metadata_cols = ['Subject', 'Category', 'Performance_Slope']
    feature_cols = [c for c in df.columns if c not in metadata_cols]
    
    # Extract features, labels, and groups
    X = df[feature_cols].values
    y = df['Category'].values
    groups = df['Subject'].values
    
    # Define Classifiers
    classifiers = {
        'LDA': LinearDiscriminantAnalysis(),
        'ElasticNet_LR': LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, 
                                           multi_class='multinomial', max_iter=5000, random_state=42)
    }
    
    cat_order = ['Improved', 'No Improvement', 'Worsened']
    performance_metrics = {}

    for name, clf in classifiers.items():
        print(f"\n--- Running {name} (LOSO CV) ---")
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y_true, y_pred = run_loso_classification(X, y, groups, clf)
        
        acc = accuracy_score(y_true, y_pred)
        bal_acc = balanced_accuracy_score(y_true, y_pred)
        
        performance_metrics[name] = {
            'Accuracy': acc,
            'Balanced_Accuracy': bal_acc
        }
        
        print(f"Accuracy: {acc:.3f}")
        print(f"Balanced Accuracy: {bal_acc:.3f}")
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, target_names=cat_order, labels=cat_order))
        
        # --- Visualizations ---
        
        # A. Confusion Matrix
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_true, y_pred, labels=cat_order)
        # Normalize by row (true class)
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', 
                    xticklabels=cat_order, yticklabels=cat_order,
                    annot_kws={'size': 16})
        plt.title(f"{name} Confusion Matrix (Normalized)\n({method})", fontsize=16)
        plt.ylabel("True Category")
        plt.xlabel("Predicted Category")
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, f"{name.lower()}_confusion_matrix.png"), dpi=300)
        plt.close()
        
        # B. Feature Importance / Coefficients (using whole dataset for stability)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        clf.fit(X_scaled, y)
        
        if name == 'ElasticNet_LR':
            # Multinomial LR has coefficients for each class
            coef_df = pd.DataFrame(clf.coef_, columns=feature_cols, index=clf.classes_)
            
            # Plot top features for each class
            fig, axes = plt.subplots(1, 3, figsize=(18, 10), sharex=True)
            for j, cat in enumerate(cat_order):
                if cat in coef_df.index:
                    top_coefs = coef_df.loc[cat].abs().sort_values(ascending=False).head(15)
                    # Use original sign
                    top_features = coef_df.loc[cat][top_coefs.index]
                    
                    sns.barplot(x=top_features.values, y=top_features.index, ax=axes[j], palette='coolwarm')
                    axes[j].set_title(f"Top Drivers for {cat}")
                    axes[j].set_xlabel("Coefficient")
                    axes[j].grid(True, linestyle='--', alpha=0.6)
            
            plt.suptitle(f"{name} Multi-class Feature Importance ({method})", fontsize=22, y=1.02)
            plt.tight_layout()
            plt.savefig(os.path.join(plot_dir, f"{name.lower()}_feature_importance.png"), dpi=300, bbox_inches='tight')
            plt.close()
        
        elif name == 'LDA':
            # Plot LDA components if n_classes > 2
            if len(np.unique(y_true)) > 2:
                X_lda = clf.transform(X_scaled)
                plt.figure(figsize=(10, 8))
                sns.scatterplot(x=X_lda[:, 0], y=X_lda[:, 1], hue=y, hue_order=cat_order, 
                                palette={'Improved': 'tab:green', 'No Improvement': 'tab:gray', 'Worsened': 'tab:red'},
                                s=100, alpha=0.8)
                plt.title(f"LDA Latent Space Projection ({method})", fontsize=18)
                plt.xlabel("LD1")
                plt.ylabel("LD2")
                plt.grid(True, linestyle='--', alpha=0.6)
                plt.tight_layout()
                plt.savefig(os.path.join(plot_dir, "lda_projection.png"), dpi=300)
                plt.close()

    # Save summary metrics
    metrics_df = pd.DataFrame(performance_metrics).T
    metrics_df.to_csv(os.path.join(output_dir, "classification_metrics.csv"))
    print(f"\nResults and plots saved to {output_dir} and {plot_dir}")

if __name__ == "__main__":
    main()
