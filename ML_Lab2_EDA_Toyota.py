# ML Lab – Assignment 2: Exploratory Data Analysis (EDA)
# Janhavi Kendre | PEC2026106 | ML Lab (24PCMEC103L)
# Paste into one Colab/Jupyter cell (or one cell per section) and run.

from IPython.display import display


# ===== Step 0: Import libraries and load the dataset =====
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, MinMaxScaler, StandardScaler
import warnings
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# In Colab: upload Toyota.csv using the Files panel (left side) first
df = pd.read_csv('Toyota.csv', index_col=0)
print('Shape of dataset:', df.shape)
display(df.head(10))


# ===== Step 1: Data types of all attributes =====
print(df.dtypes)
print()
df.info()


# ===== Step 2: Numeric and non-numeric (categorical) features =====
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
non_numeric_cols = df.select_dtypes(exclude=np.number).columns.tolist()
print('Numeric features (as read)     :', numeric_cols)
print('Non-numeric features (as read) :', non_numeric_cols)

# Looking at the unique values of the object columns
for col in non_numeric_cols:
    print(f'\n{col}: {df[col].nunique()} unique values -> sample:', df[col].unique()[:12])


# ===== 3.1 Find the junk values =====
print("Rows with '??' in KM   :", (df['KM'] == '??').sum())
print("Rows with '????' in HP :", (df['HP'] == '????').sum())
print('Unique values in Doors  :', df['Doors'].unique())


# ===== 3.2 Replace junk values with NaN and fix the Doors column =====
df_clean = df.copy()

# '??' and '????' are not real values -> mark them as missing (NaN)
df_clean = df_clean.replace(['??', '????'], np.nan)

# Doors has words instead of numbers -> convert to digits
df_clean['Doors'] = df_clean['Doors'].replace({'three': 3, 'four': 4, 'five': 5})

# Now convert KM, HP, Doors to numbers
df_clean['KM'] = pd.to_numeric(df_clean['KM'])
df_clean['HP'] = pd.to_numeric(df_clean['HP'])
df_clean['Doors'] = pd.to_numeric(df_clean['Doors'])

print(df_clean.dtypes)


# ===== 3.3 Count missing values in each column =====
missing = pd.DataFrame({'Missing count': df_clean.isnull().sum(),
                        'Missing %': (df_clean.isnull().mean() * 100).round(2)})
print(missing)

plt.figure(figsize=(8, 4))
sns.heatmap(df_clean.isnull(), cbar=False, yticklabels=False, cmap='viridis')
plt.title('Missing values (yellow = missing)')
plt.show()


# ===== 3.4 Check and remove duplicate rows =====
print('Duplicate rows before:', df_clean.duplicated().sum())
df_clean = df_clean.drop_duplicates()
print('Shape after removing duplicates:', df_clean.shape)


# ===== 3.5 Fill (impute) the missing values =====
for col in ['Age', 'KM', 'HP']:
    med = df_clean[col].median()
    df_clean[col] = df_clean[col].fillna(med)
    print(f'{col:8s} missing values filled with median = {med}')

for col in ['MetColor', 'FuelType']:
    mode_val = df_clean[col].mode()[0]
    df_clean[col] = df_clean[col].fillna(mode_val)
    print(f'{col:8s} missing values filled with mode   = {mode_val}')

print('\nMissing values after cleaning:')
print(df_clean.isnull().sum())


# ===== 3.6 Fix data types after cleaning =====
for col in ['Age', 'KM', 'HP', 'MetColor', 'Doors']:
    df_clean[col] = df_clean[col].astype(int)
df_clean['FuelType'] = df_clean['FuelType'].astype('category')
print(df_clean.dtypes)
print('\nFinal shape:', df_clean.shape)
display(df_clean.head())


# ===== 3.7 Outlier check using the IQR method =====
num_cols = ['Price', 'Age', 'KM', 'HP', 'CC', 'Weight']
for col in num_cols:
    Q1, Q3 = df_clean[col].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    low, high = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    n_out = ((df_clean[col] < low) | (df_clean[col] > high)).sum()
    print(f'{col:7s} -> lower={low:10.1f}, upper={high:10.1f}, outliers={n_out}')


# ===== Step 4: Statistical parameters of the dataset =====
print('Numeric attributes:')
print(df_clean.describe().T.round(2))
print('\nCategorical attribute:')
print(df_clean.describe(include='category').T)

print('FuelType value counts:')
print(df_clean['FuelType'].value_counts())
print('\nDoors value counts:')
print(df_clean['Doors'].value_counts().sort_index())


# ===== Step 5: Central tendency and measures of dispersion =====
cols = ['Price', 'Age', 'KM', 'HP', 'CC', 'Weight']
stats = pd.DataFrame(index=cols)
# Central tendency
stats['Mean']     = df_clean[cols].mean()
stats['Median']   = df_clean[cols].median()
stats['Mode']     = df_clean[cols].mode().iloc[0]
# Dispersion
stats['Min']      = df_clean[cols].min()
stats['Max']      = df_clean[cols].max()
stats['Range']    = stats['Max'] - stats['Min']
stats['Variance'] = df_clean[cols].var()
stats['Std Dev']  = df_clean[cols].std()
stats['IQR']      = df_clean[cols].quantile(0.75) - df_clean[cols].quantile(0.25)
stats['CV (%)']   = stats['Std Dev'] / stats['Mean'] * 100
stats['Skewness'] = df_clean[cols].skew()
stats['Kurtosis'] = df_clean[cols].kurt()
print('--- Measures of central tendency ---')
print(stats[['Mean', 'Median', 'Mode']].round(2))
print('\n--- Measures of dispersion ---')
print(stats[['Min', 'Max', 'Range', 'Variance', 'Std Dev', 'IQR', 'CV (%)', 'Skewness', 'Kurtosis']].round(2).to_string(float_format=lambda x: f'{x:.2f}'))


# ===== 6.1 Histograms – distribution of each numeric attribute =====
df_clean[['Price', 'Age', 'KM', 'HP', 'Weight']].hist(bins=25, figsize=(12, 7), color='steelblue', edgecolor='black')
plt.suptitle('Histograms of numeric attributes')
plt.tight_layout()
plt.show()


# ===== 6.2 Boxplots – to see outliers =====
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, col in zip(axes, ['Price', 'Age', 'KM', 'Weight']):
    sns.boxplot(y=df_clean[col], ax=ax, color='lightgreen')
    ax.set_title(col)
plt.suptitle('Boxplots of numeric attributes')
plt.tight_layout()
plt.show()


# ===== 6.3 Count plot – categorical attribute FuelType =====
plt.figure(figsize=(6, 4))
sns.countplot(x='FuelType', data=df_clean, palette='Set2')
plt.title('Number of cars by fuel type')
plt.show()


# ===== 6.4 Scatter plot – Price vs Age and Price vs KM =====
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.scatterplot(x='Age', y='Price', hue='FuelType', data=df_clean, ax=axes[0], s=18)
axes[0].set_title('Price vs Age')
sns.scatterplot(x='KM', y='Price', hue='FuelType', data=df_clean, ax=axes[1], s=18)
axes[1].set_title('Price vs KM')
plt.tight_layout()
plt.show()


# ===== 6.5 Boxplot – Price for each FuelType =====
plt.figure(figsize=(6, 4))
sns.boxplot(x='FuelType', y='Price', data=df_clean, palette='Set3')
plt.title('Price distribution by fuel type')
plt.show()


# ===== 6.6 Correlation heatmap =====
plt.figure(figsize=(9, 6))
sns.heatmap(df_clean.select_dtypes(include=np.number).corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation matrix')
plt.show()


# ===== 7.1 OneHotEncoder =====
ohe = OneHotEncoder(sparse_output=False)
fuel_ohe = ohe.fit_transform(df_clean[['FuelType']])
fuel_ohe_df = pd.DataFrame(fuel_ohe, columns=ohe.get_feature_names_out(['FuelType']), index=df_clean.index).astype(int)
print('Categories:', ohe.categories_)
print(pd.concat([df_clean[['FuelType']], fuel_ohe_df], axis=1).head(10))


# ===== 7.2 OrdinalEncoder =====
oe = OrdinalEncoder(categories=[['CNG', 'Diesel', 'Petrol']])
df_clean['FuelType_Ordinal'] = oe.fit_transform(df_clean[['FuelType']]).astype(int)
print('Mapping: CNG -> 0, Diesel -> 1, Petrol -> 2')
print(df_clean[['FuelType', 'FuelType_Ordinal']].drop_duplicates('FuelType'))


# ===== Step 8: Feature scaling =====
scale_cols = ['Price', 'Age', 'KM', 'HP', 'Weight']

mm = MinMaxScaler()
df_minmax = pd.DataFrame(mm.fit_transform(df_clean[scale_cols]), columns=scale_cols)

ss = StandardScaler()
df_std = pd.DataFrame(ss.fit_transform(df_clean[scale_cols]), columns=scale_cols)

print('After MinMaxScaler (range 0 to 1):')
print(df_minmax.describe().loc[['min', 'max', 'mean']].round(3))
print('\nAfter StandardScaler (mean 0, std 1):')
print(df_std.describe().loc[['mean', 'std', 'min', 'max']].round(3))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for col in ['Age', 'KM', 'Weight']:
    sns.kdeplot(df_clean[col], ax=axes[0], label=col)
    sns.kdeplot(df_minmax[col], ax=axes[1], label=col)
    sns.kdeplot(df_std[col], ax=axes[2], label=col)
axes[0].set_title('Original data')
axes[1].set_title('After MinMaxScaler')
axes[2].set_title('After StandardScaler')
for ax in axes: ax.legend()
plt.tight_layout()
plt.show()
