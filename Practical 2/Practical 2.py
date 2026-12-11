#T101 Data Structure Practical 2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tempfile import TemporaryDirectory
pd.set_option('display.width', 120)
pd.set_option('display.max_columns', 12)

# 1. Import Dataset (CSV and JSON)
path = Path(r"C:\Users\rajde\OneDrive\Rajdeep's File\Data Science\Practical 2\EdX_2013 Academic Year Courses.csv")
df = pd.read_csv(path, encoding='cp1252', low_memory=False)
print("\n1. CSV Dataset:\n", df.head())

# Create and read a sample JSON file
with TemporaryDirectory() as folder:
    json_path = Path(folder) / 'edx_sample.json'
    df.head(100).to_json(json_path, orient='records')
    json_df = pd.read_json(json_path)
    print("\nJSON Dataset:\n", json_df.head())

# 2. Print Shape
print("\n2. Shape of Dataset:", df.shape)

# 3. Describe Function
print("\n3. Descriptive Statistics:\n", df.describe())

# Convert invalid numerical values into missing values
df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
df['Age'] = df['Age'].where(df['Age'].between(0, 100))
df['grade'] = pd.to_numeric(df['grade'], errors='coerce')

# 4. Selecting Rows Based on Conditionals
cols = ['userid_DI', 'Age', 'gender', 'grade', 'certified']
print("\n4. Learners with Age Above 25:\n",
      df.loc[df['Age'] > 25, cols].head())

# 5. Multiple Conditions
print("\n5. Learners Above 25 and Certified:\n",
      df.loc[(df['Age'] > 25) &
             (df['certified'] == 1), cols].head())

# 6. Replacing Values
df['gender'] = df['gender'].replace({
    'm': 'male',
    'f': 'female',
    'o': 'other'
})
print("\n6. Replaced Gender Values:\n",
      df['gender'].value_counts())

# 7. Replace Female with Woman
df['gender'] = df['gender'].replace('female', 'woman')
print("\n7. Female Replaced with Woman:\n",
      df['gender'].value_counts())

# 8. Renaming Columns
df = df.rename(columns={
    'gender': 'Gender',
    'grade': 'Grade',
    'Country': 'Country_Name',
    'ndays_act': 'Active_Days'
})
print("\n8. Renamed Columns:\n", df.columns.tolist())

# 9. Finding Min, Max, Sum, Average and Count
print("\n9. Aggregate Statistics:\n",
      df[['Age', 'Grade', 'Active_Days']].agg(
          ['min', 'max', 'sum', 'mean', 'count']
      ))

# 10. Finding Unique Values
print("\n10. Unique Gender Values:",
      df['Gender'].unique())
print("Number of Unique Countries:",
      df['Country_Name'].nunique())


# 11. Handling Missing Values
print("\n11. Missing Values:\n", df.isna().sum())
selected = ['Age', 'Grade', 'Active_Days', 'Gender']
missing_before = df[selected].isna().sum()

# Select 1000 records with known ages
# for demonstrating missingness mechanisms
sample = df.loc[df['Age'].notna(),
                ['Age', 'viewed']].sample(
                    1000, random_state=42
                ).copy()
rng = np.random.default_rng(42)

# 12. Missing Completely at Random (MCAR)
sample['MCAR'] = sample['Age'].mask(
    rng.random(len(sample)) < 0.20
)

# 13. Missing at Random (MAR)
mar_prob = np.where(sample['viewed'] == 0, 0.35, 0.10)
sample['MAR'] = sample['Age'].mask(
    rng.random(len(sample)) < mar_prob
)

# 14. Missing Not at Random (MNAR)
mnar_prob = np.where(sample['Age'] > 35, 0.50, 0.10)
sample['MNAR'] = sample['Age'].mask(
    rng.random(len(sample)) < mnar_prob
)
print("\n12-14. Simulated Missing Values:\n",
      sample[['MCAR', 'MAR', 'MNAR']].isna().sum())
print(sample.head(10))

# 17. Missingness Indicators
# Must be created before imputation
for col in selected:
    df[col + '_Missing'] = df[col].isna().astype(int)
print("\n17. Missingness Indicators:\n",
      df[[c + '_Missing' for c in selected]].sum())

# 19. Deleting Rows
# Demonstrated separately before imputation
rows_deleted = df.dropna(subset=['Grade'])
print("\n19. Shape After Deleting Rows:",
      rows_deleted.shape)
del rows_deleted

# 15. Simple Imputation
# Median Imputation for Numerical Columns
for col in ['Age', 'Grade', 'Active_Days']:
    df[col] = df[col].fillna(df[col].median())

# Mode Imputation for Categorical Column
df['Gender'] = df['Gender'].fillna(
    df['Gender'].mode()[0]
)
missing_after = df[selected].isna().sum()
print("\n15. Missing Values After Imputation:\n",
      missing_after)

# 16. Time-Series Filling
dates = pd.to_datetime(
    df['start_time_DI'],
    format='%d/%m/%Y',
    errors='coerce'
)
daily = dates.value_counts().sort_index().asfreq(
    'D', fill_value=0
)
time_series = daily.astype(float).copy()

# Simulate missing daily observations
time_series.iloc[5:8] = np.nan
filled = pd.DataFrame({
    'Original': time_series,
    'Forward_Fill': time_series.ffill(),
    'Backward_Fill': time_series.bfill(),
    'Interpolation': time_series.interpolate(method='time')
})
print("\n16. Time-Series Filling:\n", filled.head(12))

# 18. Deleting Columns
df = df.drop(columns=['roles'])
print("\n18. Shape After Deleting Column:", df.shape)

# Handling Outliers Using IQR Method
age_before = df['Age'].copy()
observed_age = df.loc[df['Age_Missing'] == 0, 'Age']
Q1 = observed_age.quantile(0.25)
Q3 = observed_age.quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
outliers = ((age_before < lower) |
            (age_before > upper)).sum()
df['Age'] = df['Age'].clip(lower, upper)
print("\nNumber of Outliers Capped:", outliers)
print("Lower Limit:", lower)
print("Upper Limit:", upper)

# Sorting Data
print("\nSorted Data According to Grade:\n",
      df[['userid_DI', 'Grade']].sort_values(
          'Grade', ascending=False
      ).head())

# 20. Grouping Rows by Value
grouped = df.groupby('Gender').agg(
    Learners=('userid_DI', 'count'),
    Average_Grade=('Grade', 'mean'),
    Certified=('certified', 'sum')
)
print("\n20. Grouped Data:\n", grouped)

# Visualization 1: Missing Values Before and After Imputation
pd.DataFrame({
    'Before': missing_before,
    'After': missing_after
}).plot(kind='bar', figsize=(8, 4))
plt.title('Missing Values Before and After Imputation')
plt.ylabel('Missing Values')
plt.xticks(rotation=0)
plt.tight_layout()

# Visualization 2: Outlier Detection and Treatment
plt.figure(figsize=(7, 4))
plt.boxplot([age_before, df['Age']], showfliers=True)
plt.xticks([1, 2], ['Before IQR Capping',
                   'After IQR Capping'])
plt.ylabel('Age')
plt.title('Age Outlier Treatment')
plt.tight_layout()

# Visualization 3: MCAR, MAR and MNAR
sample[['MCAR', 'MAR', 'MNAR']].isna().sum().plot(
    kind='bar', figsize=(7, 4)
)
plt.title('Simulated Missingness Mechanisms')
plt.ylabel('Missing Age Values')
plt.xticks(rotation=0)
plt.tight_layout()

# Visualization 4: Time-Series Filling
filled[['Original', 'Interpolation']].head(15).plot(
    marker='o', figsize=(8, 4)
)
plt.title('Time-Series Missing Value Filling')
plt.ylabel('Daily Registrations')
plt.tight_layout()

# Visualization 5: Grouped Data
grouped['Learners'].plot(kind='bar', figsize=(7, 4))
plt.title('Learner Records by Gender After Imputation')
plt.ylabel('Learner Records')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
