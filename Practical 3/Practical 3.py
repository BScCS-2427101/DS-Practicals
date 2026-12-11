# T101 - DS Practical 3
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Functions for neatly formatted text output in IDLE
def heading(number, title):
    print('\n' + '=' * 80)
    print(f'{number}. {title}')
    print('=' * 80)
def show_table(data):
    print(data.to_string(float_format=lambda x: f'{x:.4f}'))
def show_records(data):
    # Print wide datasets in groups of three columns.
    for start in range(0, len(data.columns), 3):
        show_table(data.iloc[:5, start:start + 3])
        print()
def show_encoded(data):
    # Display features as rows and the first five listings as columns.
    # This avoids wrapping even when there are many dummy columns.
    preview = data.head().T.copy()
    preview.columns = [f'Row {i}' for i in preview.columns]
    preview.index.name = 'Feature'
    show_table(preview)

# 1. Import Dataset
path = r"C:\Users\rajde\OneDrive\Rajdeep's File\Data Science\Practical 3\airbnb.xlsx"
# Use the original Windows path, or the workbook beside this script.
path = Path(path)
if not path.is_file():
    path = Path(__file__).resolve().parent / 'airbnb.xlsx'
df = pd.read_excel(path, sheet_name='AirBnB_NYC')
df.columns = df.columns.str.strip()
heading(1, 'ORIGINAL DATASET - FIRST FIVE RECORDS')
show_records(df)
heading(2, 'SHAPE OF DATASET')
print('Number of rows    :', df.shape[0])
print('Number of columns :', df.shape[1])
heading(3, 'DESCRIPTIVE STATISTICS')
numeric_stats = df.select_dtypes(include='number').describe().T
show_table(numeric_stats[['count', 'mean', 'std', 'min']])
print()
show_table(numeric_stats[['25%', '50%', '75%', 'max']])
# Display date statistics separately, consistently across pandas versions.
for col in df.select_dtypes(include=['datetime', 'datetimetz']).columns:
    print('\nDate statistics:', col)
    print('Count:', df[col].count())
    print('Earliest:', df[col].min())
    print('Latest:', df[col].max())

# 2. Select numerical and categorical features.
numerical = ['Price', 'Beds', 'Number Of Reviews']
categorical = ['Room Type', 'Neighbourhood', 'Property Type']
features = df[numerical + categorical].copy()
heading(4, 'SELECTED FEATURES')
print('Numerical   :', ', '.join(numerical))
print('Categorical :', ', '.join(categorical))

# 3. Handle missing values.
missing_before = features.isna().sum()
for col in numerical:
    features[col] = features[col].fillna(features[col].median())
for col in categorical:
    features[col] = features[col].fillna('Unknown')
missing_after = features.isna().sum()
heading(5, 'MISSING VALUES BEFORE AND AFTER PREPROCESSING')
show_table(pd.DataFrame({'Before': missing_before, 'After': missing_after}))
print('\nNumerical method   : Median imputation')
print('Categorical method : Replace with Unknown')
print('Total missing values before :', missing_before.sum())
print('Total missing values after  :', missing_after.sum())

# 4. Standardization
standard_scaler = StandardScaler()
standardized = pd.DataFrame(
    standard_scaler.fit_transform(features[numerical]),
    columns=numerical, index=features.index
)

# 5. Normalization
minmax_scaler = MinMaxScaler()
normalized = pd.DataFrame(
    minmax_scaler.fit_transform(features[numerical]),
    columns=numerical, index=features.index
)
heading(6, 'STANDARDIZATION (Z-SCORE SCALING)')
print('Standardized values - first five records:')
show_table(standardized.head())
print('\nVerification:')
verification = pd.DataFrame({'Mean': standardized.mean(),
                             'Std': standardized.std(ddof=0)})
# Suppress negative zero caused by floating-point rounding in the display only.
show_table(verification.round(4).replace(-0.0, 0.0))
heading(7, 'NORMALIZATION (MIN-MAX SCALING)')
print('Normalized values - first five records:')
show_table(normalized.head())
print('\nVerification:')
show_table(normalized.agg(['min', 'max']).T)

# 6. Feature dummification
heading(8, 'FEATURE DUMMIFICATION (ONE-HOT ENCODING)')
print('Original categorical features:')
show_table(features[categorical].head())
print('\nNumber of unique categories:')
show_table(features[categorical].nunique().to_frame('Categories'))
# Create dummy variables BEFORE any final table or visualization uses them.
dummies = pd.get_dummies(features[categorical], dtype=int)
print('\nDummy values: 1 = Present, 0 = Absent')
print('Row 0 to Row 4 correspond to the original DataFrame indices.')
for col in categorical:
    print('\n' + col.upper() + ' DUMMY VARIABLES')
    print('-' * 80)
    group = dummies.filter(like=col + '_').copy()
    group.columns = group.columns.str.replace(col + '_', '', regex=False)
    show_encoded(group)
print('\nTotal dummy columns:', dummies.shape[1])

# 7. Combine scaled numerical features and dummy variables.
standardized_df = pd.concat([standardized, dummies], axis=1)
normalized_df = pd.concat([normalized, dummies], axis=1)
heading(9, 'FINAL STANDARDIZED DATASET - FIRST FIVE RECORDS')
print('Scaled numerical features:')
show_table(standardized_df[numerical].head())
for col in categorical:
    print('\n' + col + ' dummy features:')
    show_encoded(standardized_df.filter(like=col + '_'))
heading(10, 'FINAL NORMALIZED DATASET - FIRST FIVE RECORDS')
print('Scaled numerical features:')
show_table(normalized_df[numerical].head())
for col in categorical:
    print('\n' + col + ' dummy features:')
    show_encoded(normalized_df.filter(like=col + '_'))
heading(11, 'FINAL PREPROCESSING SUMMARY')
print('Original dataset shape        :', df.shape)
print('Selected numerical features   :', len(numerical))
print('Selected categorical features :', len(categorical))
print('Total dummy columns           :', dummies.shape[1])
print('Missing selected values       :', missing_after.sum())
print('Standardized dataset shape    :', standardized_df.shape)
print('Normalized dataset shape      :', normalized_df.shape)
print('=' * 80)

# Visual 1: Original, standardized and normalized feature distributions.
fig, axes = plt.subplots(3, 3, figsize=(12, 9))
for i, col in enumerate(numerical):
    for j, (label, data) in enumerate([('Original', features),
                                       ('Standardized', standardized),
                                       ('Normalized', normalized)]):
        axes[i, j].hist(data[col], bins=30, edgecolor='black')
        axes[i, j].set_title(f'{col} - {label}')
        axes[i, j].set_ylabel('Frequency')
fig.suptitle('Feature Scaling Comparison')
fig.tight_layout()

# Visual 2: One-hot encoding of room types (first 10 listings).
room_dummy = dummies.filter(like='Room Type_').head(10)
fig, ax = plt.subplots(figsize=(8, 5))
im = ax.imshow(room_dummy.to_numpy(), cmap='Blues', vmin=0, vmax=1, aspect='auto')
ax.set_xticks(range(len(room_dummy.columns)))
ax.set_xticklabels(room_dummy.columns.str.replace('Room Type_', '', regex=False), rotation=15)
ax.set_yticks(range(len(room_dummy)))
ax.set_yticklabels(range(1, len(room_dummy) + 1))
ax.set_ylabel('Listing number')
ax.set_title('Room Type Dummification (0 or 1)')
for i in range(len(room_dummy)):
    for j in range(len(room_dummy.columns)):
        val = room_dummy.iloc[i, j]
        ax.text(j, i, str(val), ha='center', va='center', color='white' if val else 'black')
fig.colorbar(im, ax=ax, ticks=[0, 1])
fig.tight_layout()

# Visual 3: Count of listings by room type.
fig, ax = plt.subplots(figsize=(7, 4))
features['Room Type'].value_counts().plot(kind='bar', ax=ax)
plt.title('Listings by Room Type')
plt.ylabel('Number of listings')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
