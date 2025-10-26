# Bike Sharing Demand prediction Project for the hourly dataset
#
# Prerequisites
# - Knowledge of basic Python
# - Statistics
# - Data Processing
# - Multiple Linear regression


# ------------------------------------------------------------
# Step 0 - Import Libraries
# ------------------------------------------------------------
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import math


# ------------------------------------------------------------
# Step 1 - Read the data
# ------------------------------------------------------------
bikes = pd.read_csv('hour.csv')


# ------------------------------------------------------------
# Step 2 - Prelim Analysis and Feature selection
# ------------------------------------------------------------
bikes_prep = bikes.copy()
bikes_prep = bikes_prep.drop(['index', 'date', 'casual', 'registered'], axis=1)

bikes_prep.isnull().sum()

# Create pandas histogram
#bikes_prep.hist(rwidth = 0.9)
#plt.tight_layout()

# ------------------------------------------------------------
# Step 3 - Data Visualisation
# ------------------------------------------------------------
#
# Visualise the continuous features Vs demand
plt.subplot(2,2,1)
plt.title("Temperature VS Demand")
plt.scatter(bikes_prep['temp'],bikes_prep['demand'], s=2, c='g')

plt.subplot(2,2,2)
plt.title('aTemp Vs Demand')
plt.scatter(bikes_prep['atemp'], bikes_prep['demand'], s=2, c='b')

plt.subplot(2,2,3)
plt.title('Humidity Vs Demand')
plt.scatter(bikes_prep['humidity'], bikes_prep['demand'], s=2, c='m')

plt.subplot(2,2,4)
plt.title('Windspeed Vs Demand')
plt.scatter(bikes_prep['windspeed'], bikes_prep['demand'], s=2, c='c')
plt.tight_layout()



# Visualise the categorical features
colors = ['g', 'r', 'm', 'b']

plt.subplot(3,3,1)
plt.title('Mean per season')
cat_list = bikes_prep['season'].unique()
cat_average = bikes_prep.groupby('season').mean()['demand']
plt.bar(cat_list, cat_average, color=colors)

plt.subplot(3,3,2)
plt.title('Average Demand per month')
cat_list = bikes_prep['month'].unique()
cat_average = bikes_prep.groupby('month').mean()['demand']
plt.bar(cat_list, cat_average, color=colors)


plt.subplot(3,3,3)
plt.title('Average Demand per Holiday')
cat_list = bikes_prep['holiday'].unique()
cat_average = bikes_prep.groupby('holiday').mean()['demand']
plt.bar(cat_list, cat_average, color=colors)

plt.subplot(3,3,4)
plt.title('Average Demand per Weekday')
cat_list = bikes_prep['weekday'].unique()
cat_average = bikes_prep.groupby('weekday').mean()['demand']
plt.bar(cat_list, cat_average, color=colors)

plt.subplot(3,3,5)
plt.title('Average Demand per Year')
cat_list = bikes_prep['year'].unique()
cat_average = bikes_prep.groupby('year').mean()['demand']
plt.bar(cat_list, cat_average, color=colors)

plt.subplot(3,3,6)
plt.title('Average Demand per hour')
cat_list = bikes_prep['hour'].unique()
cat_average = bikes_prep.groupby('hour').mean()['demand']
plt.bar(cat_list, cat_average, color=colors)

plt.subplot(3,3,7)
plt.title('Average Demand per Workinday')
cat_list = bikes_prep['workingday'].unique()
cat_average = bikes_prep.groupby('workingday').mean()['demand']
plt.bar(cat_list, cat_average, color=colors)

plt.subplot(3,3,8)
plt.title('Average Demand per Weather')
cat_list = bikes_prep['weather'].unique()
cat_average = bikes_prep.groupby('weather').mean()['demand']
plt.bar(cat_list, cat_average, color=colors)
plt.tight_layout()

# Check for outliers
print(bikes_prep ['demand'].describe())
print(bikes_prep ['demand'].quantile([.5,.95]))

# ------------------------------------------------------------
# Step 4 - Check Multiple Linear Regression Assumptions
# ------------------------------------------------------------

# Linearity using correlation coefficient matrix using corr
correlation = bikes_prep[['temp', 'atemp', 'humidity', 'windspeed', 'demand']].corr()

# Step 5 - Drop irrelevant features
bikes_prep = bikes_prep.drop(['weekday', 'year', 'workingday', 'atemp', 'windspeed'], axis=1)

# Autocorrelation of demand using acor
df1 = pd.to_numeric(bikes_prep['demand'], downcast='float')
plt.acorr(df1, maxlags=12)


# ------------------------------------------------------------
# Step 6 - Create/Modify new features
# ------------------------------------------------------------
# Log Normalise the feature 'Demand'
df1 = bikes_prep['demand']
df2 = np.log(df1)

plt.figure()
df1.hist()

plt.figure()
df2.hist()

bikes_prep['demand'] = np.log(bikes_prep['demand'])


# Solve the problem of Autocorrelation
# Shift the demand by 3 lags
t_1 = bikes_prep['demand'].shift(+1).to_frame()
t_1.columns = ['t_1']

t_2 = bikes_prep['demand'].shift(+2).to_frame()
t_2.columns = ['t_2']

t_3 = bikes_prep['demand'].shift(+3).to_frame()
t_3.columns = ['t_3']

bikes_prep_lag = pd.concat([bikes_prep, t_1, t_2, t_3], axis=1)
bikes_prep_lag = bikes_prep_lag.dropna()


# ------------------------------------------------------------
# Step 7 - Create Dummy Variables and drop first to avoid dummy variables
# ------------------------------------------------------------
# - season
# - holiday
# - weather
# - month
# - hour
#
# Using get_dummies
#
bikes_prep_lag['season'] = bikes_prep_lag['season'].astype('category')
bikes_prep_lag['holiday'] = bikes_prep_lag['holiday'].astype('category')
bikes_prep_lag['weather'] = bikes_prep_lag['weather'].astype('category')
bikes_prep_lag['month'] = bikes_prep_lag['month'].astype('category')
bikes_prep_lag['hour'] = bikes_prep_lag['hour'].astype('category')

bikes_prep_lag = pd.get_dummies(bikes_prep_lag, drop_first=True)



# ------------------------------------------------------------
# Step 8 - Create Train and test split
# ------------------------------------------------------------

# Split the X and Y dataset into training and testing set
#
# from sklearn.model_selection import train_test_split
# X_train, X_test, Y_train, Y_test = \
#     train_test_split(X, Y, test_size = 0.4, random_state = 1234)
#
# Demand is time-series type of data
Y = bikes_prep_lag[['demand']]
X = bikes_prep_lag.drop(['demand'], axis=1)

tr_size = 0.7 * len(X)
tr_size = int(tr_size)

X_train = X.values[0:tr_size]
X_test = X.values[tr_size:len(X)]

Y_train = Y.values[0:tr_size]
Y_test = Y.values[tr_size:len(Y)]


# ------------------------------------------------------------
# Step 9 - Fit and Score the model
# ------------------------------------------------------------
# Linear Regression
from sklearn.linear_model import LinearRegression

std_reg = LinearRegression()
std_reg.fit(X_train, Y_train)

r2_train = std_reg.score(X_train, Y_train)
r2_test  = std_reg.score(X_test, Y_test)

# Create Y Predictions
Y_predict = std_reg.predict(X_test)

from sklearn.metrics import mean_squared_error
rmse = math.sqrt(mean_squared_error(Y_test, Y_predict))



# Create Y Predictions



# Calculate RMSLE and compare results
# Exponent opposite to log

























