import pandas as pd
import numpy as np

# T1-1: load dataset
df = pd.read_csv('smartphone_battery.csv')

print('original shape:', df.shape)
print(df.head())

# T1-2: check for missing vals and fill with median
print('\nmissing values per column:')
print(df.isnull().sum())

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
for col in numeric_cols:
    if df[col].isnull().any():
        median_value = df[col].median()
        df[col] = df[col].fillna(median_value)
        print(f'  filled "{col}" with median ({median_value})')

# fill categorical missing values with mode
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
categorical_cols = [c for c in categorical_cols if c != 'Device_ID']
for col in categorical_cols:
    if df[col].isnull().any():
        mode_value = df[col].mode()[0]
        df[col] = df[col].fillna(mode_value)
        print(f'  filled "{col}" with mode ({mode_value})')

print('missing values after filling:', df.isnull().sum().sum())

# T1-3: check and drop duplicates
duplicate_count = df.duplicated().sum()
print(f'\nduplicate rows: {duplicate_count}')
df = df.drop_duplicates()
print('shape after drop duplicats:', df.shape)

# T1-4: remove outliers using IQR
# skip score cols since they are already engineerd features
cols_for_outlier = [
    c for c in numeric_cols
    if c not in ['charging_habit_score', 'usage_intensity_score']
]

before = len(df)
for col in cols_for_outlier:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df = df[(df[col] >= lower) & (df[col] <= upper)]

after = len(df)
print(f'\nrows removed as outliers: {before - after}')
print('shape after outlier removal:', df.shape)

# T1-5: encode catgorical cols using ordinal mapping
# background_app_usage_level: Low < Medium < High
background_map = {'Low': 0, 'Medium': 1, 'High': 2}
df['background_app_usage_level'] = df['background_app_usage_level'].map(background_map)

# signal_strength_avg: Poor < Moderate < Good
signal_map = {'Poor': 0, 'Moderate': 1, 'Good': 2}
df['signal_strength_avg'] = df['signal_strength_avg'].map(signal_map)

print('\nencoding done')
print('background_app_usage_level values:', df['background_app_usage_level'].unique())
print('signal_strength_avg values:', df['signal_strength_avg'].unique())

# T1-6: drop ID col, save cleaned csv, print first 10 rows
df = df.drop(columns=['Device_ID'])

df.to_csv('smartphone_battery_cleaned.csv', index=False)
print('\ncleaned dataset saved to "smartphone_battery_cleaned.csv"')
print('\nfirst 10 rows:')
print(df.head(10))
