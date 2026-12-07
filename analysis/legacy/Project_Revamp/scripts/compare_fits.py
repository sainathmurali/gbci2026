
import pandas as pd
import numpy as np

OLD_CSV = '../Single_Band_Project/complete_dataset_with_behavioral_and_fits.csv'
NEW_CSV = 'results/full_rest/complete_dataset_with_behavioral_and_fits.csv'

def compare_fits():
    print("Comparing Fits (Slope/Category)...")
    
    try:
        df_old = pd.read_csv(OLD_CSV)
        df_new = pd.read_csv(NEW_CSV)
    except FileNotFoundError as e:
        print(e)
        return

    # Extract unique fits per subject
    # Fits should be same for all rows of a subject
    fits_old = df_old[['Subject', 'Slope', 'Category']].drop_duplicates().sort_values('Subject').set_index('Subject')
    fits_new = df_new[['Subject', 'Slope', 'Category']].drop_duplicates().sort_values('Subject').set_index('Subject')
    
    print(f"Old Subjects: {len(fits_old)}")
    print(f"New Subjects: {len(fits_new)}")
    
    # Align
    common = fits_old.index.intersection(fits_new.index)
    fits_old = fits_old.loc[common]
    fits_new = fits_new.loc[common]
    
    # Compare Slopes
    slope_diff = (fits_old['Slope'] - fits_new['Slope']).abs()
    bad_slopes = slope_diff[slope_diff > 1e-4]
    
    if len(bad_slopes) > 0:
        print(f"\nSlope Mismatches: {len(bad_slopes)}")
        print(pd.concat([fits_old.loc[bad_slopes.index, 'Slope'], fits_new.loc[bad_slopes.index, 'Slope']], axis=1, keys=['Old', 'New']))
    else:
        print("\nSlopes match perfectly.")
        
    # Compare Categories
    cat_mismatch = fits_old[fits_old['Category'] != fits_new['Category']]
    
    if len(cat_mismatch) > 0:
        print(f"\nCategory Mismatches: {len(cat_mismatch)}")
        details = pd.concat([fits_old.loc[cat_mismatch.index, 'Category'], fits_new.loc[cat_mismatch.index, 'Category']], axis=1, keys=['Old_Cat', 'New_Cat'])
        details['Slope_Old'] = fits_old.loc[cat_mismatch.index, 'Slope']
        details['Slope_New'] = fits_new.loc[cat_mismatch.index, 'Slope']
        print(details)
    else:
        print("\nCategories match perfectly.")
        
    # Check Extra Subjects
    old_subs = set(fits_old.index)
    new_subs = set(fits_new.index)
    
    added = new_subs - old_subs
    removed = old_subs - new_subs
    
    if added: print(f"\nSubjects in New but not Old ({len(added)}): {sorted(list(added))}")
    if removed: print(f"\nSubjects in Old but not New ({len(removed)}): {sorted(list(removed))}")

if __name__ == "__main__":
    compare_fits()
