# =============================================================================
# PANDAS COMPLETE MASTERFILE
# =============================================================================
# This file is your comprehensive guide to Pandas for ML data preparation.
# Every section = theory notes in comments + runnable code.
#
# WHY PANDAS?
#   NumPy: Fast numerical arrays (homogeneous data, fixed types)
#   Pandas: Works with REAL datasets (mixed types, missing values, labels)
#   Every ML project starts: load data → pandas → clean → NumPy/PyTorch
#
# STRUCTURE:
#   SECTION 1  — What is Pandas & Core Data Structures
#   SECTION 2  — Series: 1D labeled arrays
#   SECTION 3  — DataFrame: 2D labeled data (your main tool)
#   SECTION 4  — Data Loading (CSV, Excel, JSON)
#   SECTION 5  — Data Cleaning (missing values, duplicates, types)
#   SECTION 6  — Data Manipulation (filtering, sorting, selecting)
#   SECTION 7  — Groupby & Aggregations (group by category, compute stats)
#   SECTION 8  — Feature Engineering (create new features, encode categories)
#   SECTION 9  — Practical ML Patterns
# =============================================================================

import pandas as pd
import numpy as np
import io

np.random.seed(42)

# =============================================================================
# SECTION 1 — WHAT IS PANDAS & WHY IT EXISTS
# =============================================================================
#
# THEORY:
# A DataFrame is a TABLE with:
#   - Index (row labels)
#   - Columns (feature names)
#   - Data (actual values)
#   - Dtypes (type of each column: int64, float64, object, datetime64, category)
#
# Unlike NumPy arrays which are homogeneous (all same type):
#   NumPy array: [[1, 2, 3], [4, 5, 6]]  — all numbers
#   DataFrame can have: [Age (int), Name (string), Salary (float), JoinDate (datetime)]
#
# INDEXING:
#   df['column_name']  — select a column (returns Series)
#   df.loc[row_label, 'column']  — label-based indexing
#   df.iloc[row_num, col_num]    — integer-based indexing (0, 1, 2, ...)
#   df[mask]           — boolean indexing
#
# WHY ML engineers use Pandas:
#   1. Load CSVs effortlessly
#   2. Handle missing data (crucial!)
#   3. Group and aggregate (compute per-group statistics)
#   4. Feature engineering (create new columns)
#   5. Data exploration (.describe(), .info(), .head())
#   6. Merging datasets (SQL-like joins)

print("=" * 70)
print("SECTION 1 — Introduction to Pandas")
print("=" * 70)

print(f"\nPandas version: {pd.__version__}")

# Create a simple DataFrame from dictionary
data = {
    'Age': [25, 30, 22, 28, 35],
    'Name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'],
    'Salary': [50000, 60000, 45000, 65000, 70000],
    'Department': ['Engineering', 'Sales', 'Engineering', 'HR', 'Sales']
}
df = pd.DataFrame(data)
print(f"\nSimple DataFrame:\n{df}")
print(f"\nDataFrame info:")
print(f"  Shape: {df.shape}  (5 rows, 4 columns)")
print(f"  Columns: {list(df.columns)}")
print(f"  Index: {list(df.index)}  (default: 0,1,2,3,4)")
print(f"  Dtypes:\n{df.dtypes}")


# =============================================================================
# SECTION 2 — SERIES: 1D LABELED ARRAYS
# =============================================================================
#
# THEORY:
# A Series is a 1D labeled array. Think of it as ONE column from a DataFrame,
# or a Python dict where keys are the index and values are the data.
#
# Series has:
#   - Index (labels for each element)
#   - Values (the actual data, as NumPy array)
#   - Name (optional label for the series)
#   - Dtype (int64, float64, object, etc.)
#
# You'll use Series when:
#   - Working with one column at a time
#   - Computing statistics across a group
#   - Returning results from aggregations

print("\n" + "=" * 70)
print("SECTION 2 — Series (1D labeled data)")
print("=" * 70)

# Create Series from list
s1 = pd.Series([10, 20, 30, 40, 50])
print(f"\nSeries from list:\n{s1}")
print(f"  Index  : {list(s1.index)}")
print(f"  Values : {list(s1.values)}")  # numpy array

# Create Series with custom index
temperatures = pd.Series(
    [22.5, 23.1, 21.8, 24.0],
    index=['Monday', 'Tuesday', 'Wednesday', 'Thursday'],
    name='Temperature(°C)'
)
print(f"\nSeries with custom index:\n{temperatures}")
print(f"  temperatures['Monday'] = {temperatures['Monday']}")
print(f"  temperatures[0] = {temperatures.iloc[0]}  (positional indexing)")

# Create Series from dictionary
pop_dict = {'USA': 330, 'China': 1400, 'India': 1380, 'Germany': 83}
population = pd.Series(pop_dict, name='Population(millions)')
print(f"\nSeries from dict:\n{population}")

# Series operations (vectorized, like NumPy)
print(f"\nSeries operations (vectorized):")
print(f"  population * 1_000_000 (convert to actual count):\n{(population * 1_000_000).astype('int64')}")
print(f"  population[population > 100]  (filter):\n{population[population > 100]}")
print(f"  population.sum() = {population.sum()}")
print(f"  population.mean() = {population.mean():.1f}")
print(f"  population.std() = {population.std():.1f}")

# Sorting
print(f"\nSorted (ascending): {list(population.sort_values().index)}")
print(f"Sorted (descending): {list(population.sort_values(ascending=False).index)}")


# =============================================================================
# SECTION 3 — DATAFRAME: 2D LABELED DATA
# =============================================================================
#
# THEORY:
# DataFrame = the central data structure in Pandas and ML.
# Think of it as:
#   - Excel spreadsheet (with index and column names)
#   - Dict of Series (each value is a Series)
#   - NumPy array with labeled rows/columns
#
# Creating DataFrames:
#   pd.DataFrame(dict)          — from dict of lists/arrays
#   pd.DataFrame(array)         — from NumPy 2D array
#   pd.read_csv()               — from CSV file
#   pd.DataFrame(list_of_dicts) — from list of dictionaries

print("\n" + "=" * 70)
print("SECTION 3 — DataFrame (2D labeled data)")
print("=" * 70)

# Create from dict (most common)
employees = pd.DataFrame({
    'Name': ['Alice', 'Bob', 'Charlie', 'Diana'],
    'Age': [28, 34, 25, 31],
    'Salary': [60000, 75000, 55000, 70000],
    'Years': [2, 5, 1, 4]
})
print(f"\nDataFrame:\n{employees}")

# Accessing columns
print(f"\nAccessing columns:")
print(f"  employees['Name'] (returns Series):\n{employees['Name']}")
print(f"  employees[['Name', 'Salary']] (returns DataFrame):\n{employees[['Name', 'Salary']]}")

# Accessing rows
print(f"\nAccessing rows:")
print(f"  employees.loc[0] (by label):\n{employees.loc[0]}")
print(f"  employees.iloc[0] (by position):\n{employees.iloc[0]}")
print(f"  employees.loc[1:2] (slice labels 1-2):\n{employees.loc[1:2]}")
print(f"  employees.iloc[1:3] (slice positions 1-2):\n{employees.iloc[1:3]}")

# Specific element
print(f"\nAccessing specific elements:")
print(f"  employees.loc[0, 'Salary'] = {employees.loc[0, 'Salary']}")
print(f"  employees.iloc[0, 2] = {employees.iloc[0, 2]}  (same element)")

# Boolean indexing (crucial for data cleaning!)
print(f"\nBoolean indexing:")
high_earners = employees[employees['Salary'] > 60000]
print(f"  Employees earning > 60k:\n{high_earners}")

# Compound conditions
experienced = employees[(employees['Years'] >= 3) & (employees['Age'] < 35)]
print(f"\n  Experienced (≥3 yrs) AND young (<35):\n{experienced}")

# Adding columns
employees['Bonus'] = employees['Salary'] * 0.1
print(f"\nAdded 'Bonus' column (10% of salary):\n{employees}")

# Renaming columns
employees_renamed = employees.rename(columns={'Salary': 'Annual_Salary', 'Years': 'Tenure'})
print(f"\nRenamed columns:\n{employees_renamed.columns.tolist()}")

# Dropping columns
employees_drop = employees.drop('Bonus', axis=1)
print(f"Dropped 'Bonus': {employees_drop.columns.tolist()}")

# Data types
print(f"\nData types:\n{employees.dtypes}")

# Summary statistics
print(f"\nSummary statistics (numeric columns only):\n{employees.describe()}")

# Shape and size
print(f"\nShape: {employees.shape}  (rows, columns)")
print(f"Size (total elements): {employees.size}")


# =============================================================================
# SECTION 4 — DATA LOADING
# =============================================================================
#
# THEORY:
# The first step of ANY ML project: load data.
# Pandas can read: CSV, Excel, JSON, SQL databases, parquet, HDF5, ...
#
# CSV (Comma-Separated Values): most common
#   - Lightweight text format
#   - Human readable
#   - Standard for Kaggle, scientific data
#
# Excel: business data (but slower to read than CSV)
# JSON: web APIs, nested data structures
#
# KEY PARAMETERS:
#   sep=','          — delimiter (CSVs use comma, some use semicolon)
#   header=0         — row number with column names (default: 0)
#   index_col=0      — use first column as index
#   nrows=1000       — load only first 1000 rows (for big files)
#   dtype={'Age': 'int32'}  — specify column types upfront
#   parse_dates=['Date']    — parse string as datetime

print("\n" + "=" * 70)
print("SECTION 4 — Data Loading")
print("=" * 70)

# Simulate a CSV file in memory
csv_data = """Name,Age,Salary,JoinDate
Alice,28,60000,2020-01-15
Bob,34,75000,2018-03-22
Charlie,25,55000,2022-06-01
Diana,31,70000,2019-11-10
Eve,29,62000,2021-02-28"""

# Read CSV from string (pd.read_csv can also take file path)
df_loaded = pd.read_csv(io.StringIO(csv_data))
print(f"\nLoaded from CSV:\n{df_loaded}")
print(f"  Dtypes: {df_loaded.dtypes.to_dict()}")

# Parse dates (convert string to datetime)
df_dated = pd.read_csv(io.StringIO(csv_data), parse_dates=['JoinDate'])
print(f"\nWith parse_dates=['JoinDate']:\n{df_dated.dtypes}")
print(f"  JoinDate is now datetime64: {df_dated['JoinDate'].dtype}")

# Other loading functions
print(f"\nOther loading functions:")
print(f"  pd.read_excel('file.xlsx')       — read Excel files")
print(f"  pd.read_json('file.json')        — read JSON")
print(f"  pd.read_sql(query, connection)   — read from databases")
print(f"  pd.read_parquet('file.parquet')  — read Parquet (columnar format)")

# Saving data
print(f"\nSaving data:")
print(f"  df.to_csv('output.csv', index=False)")
print(f"  df.to_excel('output.xlsx')")
print(f"  df.to_json('output.json')")
print(f"  df.to_parquet('output.parquet')")


# =============================================================================
# SECTION 5 — DATA CLEANING
# =============================================================================
#
# THEORY:
# "Data cleaning takes 80% of ML project time"
#
# Common issues in raw data:
#   1. Missing values (NaN)
#   2. Duplicates
#   3. Wrong data types
#   4. Inconsistent formatting
#   5. Outliers
#   6. Typos
#
# MISSING VALUES (NaN):
#   pd.isna(x)  → True if x is NaN
#   df.isna()   → boolean DataFrame showing which cells are NaN
#   df.dropna() → remove rows with ANY NaN
#   df.dropna(thresh=n)  → keep rows with at least n non-null values
#   df.fillna(value)  → replace NaN with a value
#   df.fillna(method='ffill')  → forward fill (use previous value)

print("\n" + "=" * 70)
print("SECTION 5 — Data Cleaning")
print("=" * 70)

# Create a messy dataset
messy_data = {
    'ID': [1, 2, 3, 4, 5, 6],
    'Name': ['Alice', 'Bob', None, 'Diana', 'Eve', 'Alice'],  # NaN, duplicate
    'Age': [28, 34, 25, None, 29, 28],  # NaN
    'Salary': [60000, 75000, None, 70000, 62000, 60000],  # NaN
    'Department': ['Sales', 'SALES', 'Engineering', 'HR', 'engineering', 'Sales']  # inconsistent
}
df_messy = pd.DataFrame(messy_data)
print(f"\nMessy dataset:\n{df_messy}")

# --- Missing Values ---
print(f"\nMissing Value Detection:")
print(f"  df.isna():\n{df_messy.isna()}")
print(f"  df.isna().sum() (count per column):\n{df_messy.isna().sum()}")
print(f"  df.isnull() (alias for isna()): same as above")

# Drop rows with ANY missing value
df_dropna = df_messy.dropna()
print(f"\nAfter dropna() (removes ANY row with NaN):\n{df_dropna}")
print(f"  Rows kept: {len(df_dropna)} out of {len(df_messy)}")

# Drop rows where SPECIFIC column is missing
df_drop_salary = df_messy.dropna(subset=['Salary'])
print(f"\nAfter dropna(subset=['Salary']):\n{df_drop_salary}")

# Fill missing values with a constant
df_filled = df_messy.fillna({'Age': 30, 'Salary': 65000, 'Name': 'Unknown'})
print(f"\nAfter fillna with constants:\n{df_filled}")

# Forward fill (use previous non-NaN value)
df_ffill = df_messy.ffill()  # newer pandas syntax
print(f"\nAfter ffill() (forward fill):\n{df_ffill}")

# Fill with statistics
age_mean = df_messy['Age'].mean()  # ignores NaN by default
df_filled_mean = df_messy.fillna({'Age': age_mean})
print(f"\nFilled Age NaN with mean ({age_mean:.0f}):\n{df_filled_mean}")

# --- Duplicates ---
print(f"\nDuplicate Detection:")
print(f"  df.duplicated() (shows which rows are duplicates):\n{df_messy.duplicated()}")
print(f"  df.duplicated(subset=['Name']) (duplicates in Name column only):\n{df_messy.duplicated(subset=['Name'])}")
print(f"  df.drop_duplicates():\n{df_messy.drop_duplicates()}")
print(f"  df.drop_duplicates(subset=['Name', 'Age'])  (same Name AND Age):\n{df_messy.drop_duplicates(subset=['Name', 'Age'])}")

# --- Type Conversion ---
print(f"\nType Conversion:")
print(f"  Original dtypes:\n{df_messy.dtypes}")

df_typed = df_messy.copy()
df_typed['Age'] = df_typed['Age'].fillna(df_typed['Age'].median()).astype('int32')
df_typed['Salary'] = df_typed['Salary'].astype('float32')
print(f"  After astype with Age->int32:\n{df_typed.dtypes}")

# Convert to category (saves memory for low-cardinality columns)
df_category = df_messy.astype({'Department': 'category'})
print(f"  Department as category: {df_category['Department'].dtype}")

# Convert to datetime
dates = pd.Series(['2020-01-15', '2020-01-16', '2020-01-17'])
dates_dt = pd.to_datetime(dates)
print(f"  String to datetime: {dates_dt.dtype}")

# --- Inconsistent Formatting ---
print(f"\nFixing Inconsistent Strings:")
# Standardize department names
df_clean = df_messy.copy()
df_clean['Department'] = df_clean['Department'].str.lower().str.strip()
print(f"  After .str.lower().str.strip():\n{df_clean['Department'].unique()}")

# Replace specific values
df_clean['Department'] = df_clean['Department'].str.replace('engineering', 'Engineering')
print(f"  After replacing 'engineering' → 'Engineering':\n{df_clean['Department'].unique()}")


# =============================================================================
# SECTION 6 — DATA MANIPULATION
# =============================================================================
#
# THEORY:
# After cleaning, you manipulate data to extract insights:
#   - Filter: keep rows where condition is True
#   - Sort: order by column values
#   - Select: choose specific columns/rows
#   - Merge: combine multiple datasets
#   - Transform: apply functions to columns
#
# These operations are the BUILDING BLOCKS of feature engineering.

print("\n" + "=" * 70)
print("SECTION 6 — Data Manipulation")
print("=" * 70)

employees = pd.DataFrame({
    'Name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'],
    'Department': ['Engineering', 'Sales', 'Engineering', 'HR', 'Sales'],
    'Salary': [60000, 55000, 70000, 50000, 58000],
    'Years': [4, 2, 6, 1, 3]
})
print(f"\nDataFrame:\n{employees}")

# --- Filtering ---
print(f"\nFiltering:")
high_salary = employees[employees['Salary'] > 60000]
print(f"  Salary > 60k:\n{high_salary}")

# Multiple conditions
seniors = employees[(employees['Years'] >= 3) & (employees['Salary'] >= 60000)]
print(f"  Years ≥ 3 AND Salary ≥ 60k:\n{seniors}")

# isin: check if value is in a list
is_eng_or_sales = employees[employees['Department'].isin(['Engineering', 'Sales'])]
print(f"  Department in ['Engineering', 'Sales']:\n{is_eng_or_sales}")

# str.contains: string matching
names_with_a = employees[employees['Name'].str.contains('a', case=False)]
print(f"  Names containing 'a' (case-insensitive):\n{names_with_a}")

# --- Sorting ---
print(f"\nSorting:")
sorted_by_salary = employees.sort_values('Salary', ascending=False)
print(f"  By Salary (descending):\n{sorted_by_salary}")

sorted_multi = employees.sort_values(['Department', 'Salary'], ascending=[True, False])
print(f"  By Department (asc) then Salary (desc):\n{sorted_multi}")

# --- Selecting columns and rows ---
print(f"\nSelecting:")
print(f"  First 2 rows: employees.head(2):\n{employees.head(2)}")
print(f"  Last 2 rows: employees.tail(2):\n{employees.tail(2)}")
print(f"  Random 2 rows: employees.sample(2):\n{employees.sample(2)}")
print(f"  Specific rows [0, 2, 4]: employees.iloc[[0,2,4]]:\n{employees.iloc[[0,2,4]]}")

# --- Apply: transform columns with functions ---
print(f"\nApplying functions (map, apply):")

# Map: transform values in a column
dept_abbreviation = {
    'Engineering': 'ENG',
    'Sales': 'SAL',
    'HR': 'HR'
}
employees['Dept_Abbrev'] = employees['Department'].map(dept_abbreviation)
print(f"  After mapping departments:\n{employees[['Department', 'Dept_Abbrev']]}")

# Apply: apply a function to a column
employees['Salary_USD'] = employees['Salary'].apply(lambda x: f"${x:,.0f}")
print(f"  After apply (format salary):\n{employees[['Salary', 'Salary_USD']]}")

# Apply to entire DataFrame rows
def calculate_bonus(row):
    if row['Salary'] > 60000:
        return row['Salary'] * 0.15
    else:
        return row['Salary'] * 0.10

employees['Bonus'] = employees.apply(calculate_bonus, axis=1)
print(f"  After row-wise apply (calculate bonus):\n{employees[['Name', 'Salary', 'Bonus']]}")

# --- String methods ---
print(f"\nString operations:")
s = pd.Series(['Alice', 'BOB', 'charlie'])
print(f"  Original:    {list(s)}")
print(f"  .str.lower():  {list(s.str.lower())}")
print(f"  .str.upper():  {list(s.str.upper())}")
print(f"  .str.len():    {list(s.str.len())}")
print(f"  .str[0]:       {list(s.str[0])}")  # first character
print(f"  .str[:3]:      {list(s.str[:3])}")  # first 3 characters


# =============================================================================
# SECTION 7 — GROUPBY & AGGREGATIONS
# =============================================================================
#
# THEORY:
# Groupby is one of Pandas' MOST POWERFUL features.
# It follows the "split-apply-combine" pattern:
#   1. SPLIT the data into groups (by column value)
#   2. APPLY a function to each group
#   3. COMBINE results into a new DataFrame/Series
#
# EXAMPLE: You have sales data with multiple regions.
# GroupBy region, sum revenue per region.
#
# SYNTAX:
#   df.groupby('column').agg(function)
#   df.groupby('column')['other_column'].mean()
#   df.groupby(['col1', 'col2']).sum()

print("\n" + "=" * 70)
print("SECTION 7 — GroupBy & Aggregations")
print("=" * 70)

sales = pd.DataFrame({
    'Date': pd.date_range('2024-01-01', periods=8),
    'Region': ['North', 'South', 'North', 'East', 'South', 'East', 'North', 'South'],
    'Product': ['A', 'B', 'A', 'C', 'B', 'A', 'B', 'C'],
    'Revenue': [1000, 1500, 1200, 800, 1400, 950, 1100, 1600],
    'Units': [10, 15, 12, 8, 14, 9, 11, 16]
})
print(f"\nSales data:\n{sales}")

# --- Basic groupby ---
print(f"\nGroupBy Region:")
by_region = sales.groupby('Region')['Revenue'].sum()
print(f"  Total revenue per region:\n{by_region}")

by_region_count = sales.groupby('Region').size()
print(f"  Number of sales per region:\n{by_region_count}")

# --- Multiple aggregations ---
print(f"\nMultiple aggregations:")
agg_result = sales.groupby('Region')['Revenue'].agg(['sum', 'mean', 'count', 'std'])
print(f"  Revenue stats by region:\n{agg_result}")

# Multiple aggregations on multiple columns
agg_multi = sales.groupby('Region')[['Revenue', 'Units']].agg({
    'Revenue': ['sum', 'mean'],
    'Units': 'sum'
})
print(f"  Multiple columns:\n{agg_multi}")

# --- GroupBy multiple columns ---
print(f"\nGroupBy multiple columns:")
by_region_product = sales.groupby(['Region', 'Product'])['Revenue'].sum()
print(f"  Revenue by Region and Product:\n{by_region_product}")

# Unstack to pivot table (convert index levels to columns)
pivot = by_region_product.unstack()
print(f"  Pivoted to table:\n{pivot}")

# --- Transform: add group-level calculations as new column ---
print(f"\nTransform (add group stats to original DataFrame):")
sales_with_total = sales.copy()
sales_with_total['Region_Total'] = sales_with_total.groupby('Region')['Revenue'].transform('sum')
sales_with_total['Region_Pct'] = sales_with_total['Revenue'] / sales_with_total['Region_Total'] * 100
print(f"{sales_with_total[['Region', 'Revenue', 'Region_Total', 'Region_Pct']]}")

# --- Custom aggregation function ---
def custom_agg(group):
    return pd.Series({
        'Total': group['Revenue'].sum(),
        'Average': group['Revenue'].mean(),
        'Range': group['Revenue'].max() - group['Revenue'].min(),
        'Coefficient_of_Variation': group['Revenue'].std() / group['Revenue'].mean()
    })

custom_stats = sales.groupby('Region').apply(custom_agg)
print(f"\nCustom aggregation function:\n{custom_stats}")

# --- Pivot tables (SQL GROUP BY equivalent) ---
print(f"\nPivot tables:")
pivot_table = pd.pivot_table(
    sales,
    values='Revenue',
    index='Region',
    columns='Product',
    aggfunc='sum',
    fill_value=0
)
print(f"  Pivot table (Region vs Product):\n{pivot_table}")

# With multiple aggregations
pivot_agg = pd.pivot_table(
    sales,
    values=['Revenue', 'Units'],
    index='Region',
    aggfunc={'Revenue': 'sum', 'Units': 'mean'}
)
print(f"\nPivot table with multiple agg functions:\n{pivot_agg}")


# =============================================================================
# SECTION 8 — FEATURE ENGINEERING
# =============================================================================
#
# THEORY:
# "Feature engineering is the art of creating useful features from raw data."
#
# Process:
#   1. Understand the domain (what matters for the problem?)
#   2. Create new features (interactions, transformations)
#   3. Encode categorical variables (convert strings to numbers)
#   4. Scale numerical features (normalize to [0,1] or standardize)
#   5. Handle temporal features (extract year, month, day, etc.)
#
# In ML:
#   Raw data → features → model
#   A good feature can be worth 10x more training data.

print("\n" + "=" * 70)
print("SECTION 8 — Feature Engineering")
print("=" * 70)

# Create a dataset for feature engineering
df_feat = pd.DataFrame({
    'Age': [25, 34, 22, 45, 28, 52, 19, 37],
    'Income': [30000, 65000, 28000, 90000, 50000, 85000, 22000, 58000],
    'Product': ['A', 'B', 'A', 'C', 'B', 'C', 'A', 'B'],
    'Date_Purchased': pd.date_range('2023-01-01', periods=8),
    'Review': [4, 5, 3, 5, 2, 4, 5, 3]
})
print(f"\nOriginal DataFrame:\n{df_feat}")

# --- Numerical feature engineering ---
print(f"\nNumerical features:")

# Polynomial features
df_feat['Age_squared'] = df_feat['Age'] ** 2
df_feat['Age_Income_interaction'] = df_feat['Age'] * df_feat['Income']
print(f"  Added Age² and Age×Income:\n{df_feat[['Age', 'Age_squared', 'Age_Income_interaction']].head(3)}")

# Binning/bucketing (continuous → categorical)
df_feat['Age_Group'] = pd.cut(df_feat['Age'], bins=[0, 25, 35, 50, 100], labels=['Young', 'Adult', 'Middle', 'Senior'])
df_feat['Income_Bracket'] = pd.qcut(df_feat['Income'], q=3, labels=['Low', 'Medium', 'High'])
print(f"  Binned Age and Income:\n{df_feat[['Age', 'Age_Group', 'Income', 'Income_Bracket']].head(3)}")

# Scaling (crucial before neural networks!)
# Method 1: Normalize to [0, 1]
df_feat['Age_normalized'] = (df_feat['Age'] - df_feat['Age'].min()) / (df_feat['Age'].max() - df_feat['Age'].min())
print(f"  Age normalized to [0,1]:\n{df_feat['Age_normalized'].head(3)}")

# Method 2: Standardize (z-score normalization)
df_feat['Income_standardized'] = (df_feat['Income'] - df_feat['Income'].mean()) / df_feat['Income'].std()
print(f"  Income standardized (mean=0, std=1):\n{df_feat['Income_standardized'].head(3)}")

# --- Categorical feature engineering ---
print(f"\nCategorical features:")

# One-hot encoding (convert category to binary columns)
one_hot = pd.get_dummies(df_feat['Product'], prefix='Product')
df_feat = pd.concat([df_feat, one_hot], axis=1)
print(f"  One-hot encoded Product:\n{df_feat[['Product', 'Product_A', 'Product_B', 'Product_C']].head(3)}")

# Label encoding (arbitrary number assignment — use when order matters)
product_map = {'A': 0, 'B': 1, 'C': 2}
df_feat['Product_encoded'] = df_feat['Product'].map(product_map)
print(f"  Label encoded Product:\n{df_feat[['Product', 'Product_encoded']].head(3)}")

# --- Temporal features ---
print(f"\nTemporal features:")
df_feat['Year'] = df_feat['Date_Purchased'].dt.year
df_feat['Month'] = df_feat['Date_Purchased'].dt.month
df_feat['DayOfWeek'] = df_feat['Date_Purchased'].dt.dayofweek
df_feat['Days_Since'] = (pd.Timestamp.now() - df_feat['Date_Purchased']).dt.days
print(f"  Extracted date components:\n{df_feat[['Date_Purchased', 'Year', 'Month', 'DayOfWeek', 'Days_Since']].head(3)}")

# --- Text features ---
print(f"\nText features:")
text_data = pd.Series(['good product', 'bad quality', 'EXCELLENT', 'okay', 'AWFUL'])
text_data_lower = text_data.str.lower()
text_data_length = text_data.str.len()
text_data_word_count = text_data.str.split().str.len()
print(f"  Text length and word count:")
print(f"    Original: {list(text_data)}")
print(f"    Length: {list(text_data_length)}")
print(f"    Words: {list(text_data_word_count)}")


# =============================================================================
# SECTION 9 — PRACTICAL ML PATTERNS
# =============================================================================
#
# These are patterns you'll use in EVERY ML project.

print("\n" + "=" * 70)
print("SECTION 9 — Practical ML Patterns")
print("=" * 70)

# Pattern 1: Train/test split
print(f"\nPattern 1: Train/Test Split")
np.random.seed(42)
df_full = pd.DataFrame({
    'Feature1': np.random.randn(100),
    'Feature2': np.random.randn(100),
    'Target': np.random.randint(0, 2, 100)
})

# Random 80/20 split
train_mask = np.random.rand(len(df_full)) < 0.8
df_train = df_full[train_mask]
df_test = df_full[~train_mask]
print(f"  Train: {len(df_train)}, Test: {len(df_test)}")

# Pattern 2: Handling class imbalance
print(f"\nPattern 2: Checking Class Balance")
target_counts = df_full['Target'].value_counts()
print(f"  Class distribution:\n{target_counts}")
print(f"  Percentages: {(target_counts / len(df_full) * 100).round(1).to_dict()}")

# Pattern 3: Feature selection
print(f"\nPattern 3: Correlation Analysis")
corr_with_target = df_full.corr()['Target'].sort_values(ascending=False)
print(f"  Correlation with Target:\n{corr_with_target}")

# Pattern 4: Handling multicollinearity
print(f"\nPattern 4: Checking for Multicollinearity")
correlation_matrix = df_full.corr()
print(f"  Correlation matrix:\n{correlation_matrix}")

# Pattern 5: Creating a target variable
print(f"\nPattern 5: Creating Target Variable")
df_create = pd.DataFrame({
    'Age': [25, 45, 35, 28, 50],
    'Income': [30000, 70000, 60000, 50000, 80000]
})
df_create['High_Income'] = (df_create['Income'] > 55000).astype(int)
print(f"  Created target (Income > 55k):\n{df_create}")

# Pattern 6: Handling missing values strategically
print(f"\nPattern 6: Handling Missing Values")
df_missing = pd.DataFrame({
    'Age': [25, np.nan, 35, 28, np.nan],
    'Salary': [50000, 60000, np.nan, 70000, 65000]
})
print(f"  Original:\n{df_missing}")
print(f"  Drop NaN: {len(df_missing.dropna())} rows")
print(f"  Fill with mean:\n{df_missing.fillna(df_missing.mean())}")

# Pattern 7: Converting to NumPy for ML
print(f"\nPattern 7: Convert to NumPy")
df_ml = pd.DataFrame({
    'Feature1': [1.0, 2.0, 3.0],
    'Feature2': [4.0, 5.0, 6.0],
    'Target': [0, 1, 0]
})
X = df_ml[['Feature1', 'Feature2']].values  # NumPy array (N, 2)
y = df_ml['Target'].values                   # NumPy array (N,)
print(f"  X shape: {X.shape}, y shape: {y.shape}")
print(f"  Ready for sklearn.fit(X, y) or PyTorch!")


print("\n" + "=" * 70)
print("PANDAS MASTERFILE COMPLETE")
print("=" * 70)
print("""
CHECKLIST — Pandas Phase 2 Done When:
  [ ] Series: create, index, compute stats
  [ ] DataFrame: create, select columns/rows, add columns
  [ ] Load: CSV, Excel, JSON (and save)
  [ ] Clean: handle NaN, remove duplicates, type conversion
  [ ] Filter: boolean conditions, string matching
  [ ] Sort: single and multiple columns
  [ ] GroupBy: sum, mean, count, custom aggregations
  [ ] Features: numerical (scaling, binning), categorical (one-hot), temporal
  [ ] Convert: to NumPy arrays for ML
""")
