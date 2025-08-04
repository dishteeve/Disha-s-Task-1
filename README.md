# Disha-s-Task-1
Data Cleaning and Preprocessing
Let's go into more detail about the first part of my code:

### 1. Import Libraries

I imported several key Python libraries:

- **pandas (pd)**: This library is central for data manipulation and analysis. I use it to work with DataFrames, which are tables of data with rows and columns.
- **numpy (np)**: Fundamental for numerical operations, particularly for arrays and mathematical functions.
- **seaborn (sns)**: A statistical data visualization library built on top of matplotlib. It provides beautiful and informative graphs.
- **matplotlib.pyplot (plt)**: The core plotting library used for creating various types of plots and charts.
- **StandardScaler from sklearn.preprocessing**: This tool standardizes features by removing the mean and scaling to unit variance, which is useful for many machine learning algorithms.

### 2. Load Titanic Dataset

```python
df = sns.load_dataset('titanic')
```

- I load the Titanic dataset from seaborn’s built-in collection.
- The dataset contains data about Titanic passengers, such as:
  - Demographics (age, sex)
  - Ticket information (class, fare paid)
  - Travel specifics (embarked port)
  - Survival status (whether they survived the shipwreck)

### 3. Explore Dataset Information and Missing Values

```python
print(df.info())
print(df.isnull().sum())
```

#### What does `df.info()` do?

- It prints a **summary of the DataFrame’s structure**:
  - The number of rows and columns.
  - The column names.
  - The data type of each column (e.g., integer, float, object for strings).
  - The **count of non-null (non-missing) values** in each column, which helps identify missing data.
  - The amount of memory used by the DataFrame in computer memory.

This method is essential because it gives me a quick overview of what types of data each column contains and how complete the data is.

#### What does `df.isnull().sum()` do?

- It computes the **number of missing (null/NaN) values** in each column.
- This helps me pinpoint which columns need cleaning or imputation for missing data.

### Why is this important?

Before any data analysis or machine learning task, understanding the dataset is crucial:

- Knowing the **data types** helps me decide how to process each column (e.g., convert strings to numeric).
- Identifying **missing values** is necessary so I can decide on strategies to handle them (like filling in with median values or dropping rows).
- Understanding the dataset structure informs my next steps, such as feature engineering or model building.

### Summary

The first code section sets the foundation for my data science workflow by:

- Importing necessary libraries,
- Loading a real-world dataset (Titanic) into a DataFrame,
- Using `info()` to get a snapshot of the dataset structure including column types and completeness,
- Using `isnull().sum()` to quantify missing data in each column.
