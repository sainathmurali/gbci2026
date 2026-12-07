
import pandas as pd
import numpy as np

ARCHIVE_CSV = '../archive2/Single_Band_Project/complete_dataset_with_behavioral_and_fits.csv'
REVAMP_CSV = 'results/full_rest/complete_dataset_with_behavioral_and_fits.csv'

def compare_csvs():
    print(f"Comparing:\n1. {ARCHIVE_CSV}\n2. {REVAMP_CSV}\n")
    
    try:
        df_old = pd.read_csv(ARCHIVE_CSV)
        df_new = pd.read_csv(REVAMP_CSV)
    except FileNotFoundError as e:
        print(f"Error loading files: {e}")
        return

    # Extract unique fits per subject (Subject, Slope, Category, Y_Reported_Performance for Run 1-5)
    # Since Y_Reported varies by run, we'll pivot/aggregate to see the full profile per subject.
    
    def get_subject_profile(df, name):
        # Group by Subject to get Slope and Category (should be constant)
        # And get list of Performance values
        profiles = {}
        grouped = df.groupby('Subject')
        for sub, group in grouped:
            # Sort by Run
            group = group.sort_values('Run')
            perf_vals = group['Y_Reported_Performance'].head(5).tolist() # First 5 runs
            
            # Check consistency of slope/cat
            slope = group['Slope'].iloc[0]
            cat = group['Category'].iloc[0]
            
            profiles[sub] = {
                'source': name,
                'performance': perf_vals,
                'slope': slope,
                'category': cat,
                'run_count': len(group)
            }
        return profiles

    old_profiles = get_subject_profile(df_old, 'Old')
    new_profiles = get_subject_profile(df_new, 'New')
    
    # Compare common subjects
    common_subs = sorted(list(set(old_profiles.keys()) & set(new_profiles.keys())))
    
    print(f"{'Subject':<8} | {'Metric':<12} | {'Old Value':<30} | {'New Value':<30} | {'Diff'}")
    print("-" * 100)
    
    mismatches = 0
    
    for sub in common_subs:
        old_p = old_profiles[sub]
        new_p = new_profiles[sub]
        
        # 1. Compare Performance Values
        if old_p['performance'] != new_p['performance']:
            print(f"{sub:<8} | {'Perf':<12} | {str(old_p['performance']):<30} | {str(new_p['performance']):<30} | MISMATCH")
            mismatches += 1
            
        # 2. Compare Slope
        if abs(old_p['slope'] - new_p['slope']) > 1e-4:
            print(f"{sub:<8} | {'Slope':<12} | {old_p['slope']:<30.4f} | {new_p['slope']:<30.4f} | {abs(old_p['slope'] - new_p['slope']):.4f}")
            mismatches += 1

        # 3. Compare Category
        if old_p['category'] != new_p['category']:
            print(f"{sub:<8} | {'Category':<12} | {old_p['category']:<30} | {new_p['category']:<30} | MISMATCH")
            mismatches += 1

    print(f"\nTotal Mismatches found across {len(common_subs)} subjects: {mismatches}")
    
    # Check if calculation logic explains the slope difference
    # Let's try to recalculate slope for a mismatched subject using both methods
    
    if mismatches > 0:
        print("\n--- Investigating Calculation Logic ---")
        # Find first mismatch
        for sub in common_subs:
            old_p = old_profiles[sub]
            new_p = new_profiles[sub]
            
            if abs(old_p['slope'] - new_p['slope']) > 1e-4:
                print(f"\nAnalyzing Subject {sub}:")
                y_perf = old_p['performance'] # Use OLD performance to see if formula differs
                x_runs = list(range(1, len(y_perf) + 1))
                
                # Method 1: np.polyfit (Revamp)
                slope_poly, intercept = np.polyfit(x_runs, y_perf, 1)
                print(f"  np.polyfit(x, y, 1) slope: {slope_poly:.4f}")
                
                # Method 2: scipy.stats.linregress (Archive Script)
                from scipy.stats import linregress
                slope_lin, intercept, r, p, stderr = linregress(x_runs, y_perf)
                print(f"  linregress(x, y) slope:    {slope_lin:.4f}")
                
                print(f"  Archive File Slope:        {old_p['slope']:.4f}")
                print(f"  Revamp File Slope:         {new_p['slope']:.4f}")
                
                # Check if archive was using 0-based indexing for x?
                # or maybe different performance values were used?
                if old_p['performance'] != new_p['performance']:
                     print("  NOTE: Performance values themselves differ! Fix data loading first.")
                
                break

if __name__ == "__main__":
    compare_csvs()
