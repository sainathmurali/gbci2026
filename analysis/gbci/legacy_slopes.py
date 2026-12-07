"""Historical slope definition, preserved verbatim; see docs/REPRODUCIBILITY.md."""
import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def extract_metric_slopes(original_df):
    """
    Calculates the slope of each (Metric x Band) combination across runs for each subject.
    Standardizes and removes outliers consistent with LME analysis.
    """
    bands = original_df['band'].dropna().unique()
    metrics = original_df['metric'].dropna().unique()
    subjects = original_df['Subject'].unique()
    
    # --- Global Standardization and Outlier Removal ---
    # We must operate on the whole band to get the same Z-scores as LME
    df = original_df.copy()
    scaler = StandardScaler()
    for band in bands:
        mask = df['band'] == band
        if not df[df['band'] == band].empty:
            df.loc[mask, 'Metric_Value'] = scaler.fit_transform(df.loc[mask, ['Metric_Value']])
    
    # Outlier removal (consistent with LME script)
    initial_len = len(df)
    df = df[df['Metric_Value'].abs() <= 2.0]
    print(f"Removed {initial_len - len(df)} rows as outliers (z > 2.0).")
    # ---------------------------------------------------
    
    slope_data = []
    
    print(f"Extracting slopes for {len(subjects)} subjects across {len(metrics)} metrics and {len(bands)} bands...")
    
    for sub in subjects:
        sub_df = df[df['Subject'] == sub]
        if sub_df.empty: continue
        
        # Category is constant for subject
        cat = sub_df['Category'].iloc[0]
        performance_slope = sub_df['Slope'].iloc[0]
        
        sub_entry = {
            'Subject': sub,
            'Category': cat,
            'Performance_Slope': performance_slope
        }
        
        for metric in metrics:
            for band in bands:
                combo_df = sub_df[(sub_df['metric'] == metric) & (sub_df['band'] == band)]
                
                # Clean name for column safety
                safe_band = re.sub(r'[^A-Za-z0-9_]+', '_', band)
                safe_metric = re.sub(r'[^A-Za-z0-9_]+', '_', metric)
                col_name = f"{safe_metric}_{safe_band}"
                
                # Filter subjects with insufficient points after outlier removal
                if len(combo_df) < 2:
                    # Fallback to the raw, unfiltered data for this specific calculation
                    # (Standardized but no outliers removed)
                    raw_df = original_df[(original_df['Subject'] == sub) & (original_df['metric'] == metric) & (original_df['band'] == band)].copy()
                    
                    # Also standardize this raw slice using the global scaler
                    mask = original_df['band'] == band
                    global_mean = original_df.loc[mask, 'Metric_Value'].mean()
                    global_std = original_df.loc[mask, 'Metric_Value'].std()
                    raw_df['Metric_Value'] = (raw_df['Metric_Value'] - global_mean) / global_std
                    
                    if len(raw_df) < 2:
                        sub_entry[col_name] = 0.0 # Truly missing data
                        continue
                    combo_df = raw_df
                
                # Sort by Run
                combo_df = combo_df.sort_values('Run')
                
                # Calculate slope using np.polyfit (matches behavioral logic)
                slope, intercept = np.polyfit(combo_df['Run'], combo_df['Metric_Value'], 1)
                
                if np.isnan(slope): slope = 0.0
                
                sub_entry[col_name] = slope
                
        slope_data.append(sub_entry)
        
    df_out = pd.DataFrame(slope_data)
    
    # Final safety check to ensure absolutely no missing features
    feature_cols = [c for c in df_out.columns if c not in ['Subject', 'Category', 'Performance_Slope']]
    
    # Filter out 'best_freq_band' to focus on standard physiological bands
    feature_cols = [c for c in feature_cols if 'best_freq_band' not in c]
    df_out = df_out[['Subject', 'Category', 'Performance_Slope'] + feature_cols]
    
    df_out[feature_cols] = df_out[feature_cols].fillna(0.0)
    
    return df_out
