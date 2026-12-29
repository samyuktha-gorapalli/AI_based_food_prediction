import pandas as pd


def load_data(filepath):
    """
    Loads and cleans the food wastage Excel dataset.
    
    Args:
        filepath: path to the Excel file
        
    Returns:
        Clean DataFrame with all 6 months combined
    """
    sheet_names = ['oct 25', 'nov 25', 'dec 25', 'jan 26', 'feb 26', 'march 26']
    all_dfs = []
    
    for sheet in sheet_names:
        temp_df = pd.read_excel(filepath, sheet_name=sheet)
        temp_df = temp_df.drop(columns=[col for col in temp_df.columns if 'Unnamed' in col])
        temp_df = temp_df.dropna(subset=['Date'])
        all_dfs.append(temp_df)

    return pd.concat(all_dfs, ignore_index=True )


def engineer_features(df):
    """..."""
    df = df.copy()
    
    df['month'] = df['Date'].dt.month
    df['day_of_week'] = df['Date'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int) 
    df['attendance_ratio'] = df['MEALS PLANNED PER DAY']/ df['ACTUAL MEALS PER DAY']
    
    return df