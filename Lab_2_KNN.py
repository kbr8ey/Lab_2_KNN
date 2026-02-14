# %%
# Imports
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix

# %%
# Loading data
file_path = "cc_institution_details.csv"  # replace with your file path
data = pd.read_csv(file_path)
data.info()

# %%
# Dropping only unnecessary columns (IDs, names, geographic info)
drop_cols = [
    'index','unitid','chronname','city','site','nicknames',
    'lat_y','long_x','vsa_year'
]
data.drop(columns=drop_cols, inplace=True, errors='ignore')

# %%
# Handling missing values
for cat in ['control','level','state','hbcu','flagship','carnegie_ct']:
    if cat in data.columns:
        data[cat] = data[cat].astype('category')
        data[cat] = data[cat].cat.add_categories('No').fillna('No')

# Dropping rows with missing graduation rate
target_var = 'vsa_grad_after6_transfer'
data = data.dropna(subset=[target_var])

# Dropping rows with missing numeric predictors
numeric_cols = data.select_dtypes(include=np.number).columns.tolist()
data = data.dropna(subset=numeric_cols)

# %%
# Convert target of high vs low graduation rate to classification
threshold = data[target_var].median()
data['target_class'] = (data[target_var] >= threshold).astype(int)

# %%
# Hot-one encoding for categorical variables
categorical_vars = ['control','level','state','hbcu','flagship','carnegie_ct']
data_encoded = pd.get_dummies(data, columns=categorical_vars, drop_first=True)

# %%
# Scaling numeric predictors
predictors = [col for col in data_encoded.columns if col not in ['target_class', target_var]]
numeric_predictors = data_encoded[predictors].select_dtypes(include=np.number).columns.tolist()
scaler = MinMaxScaler()
data_encoded[numeric_predictors] = scaler.fit_transform(data_encoded[numeric_predictors])

# %%
# Splitting into train/test
X = data_encoded[numeric_predictors]
y = data_encoded['target_class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# %%
# Training kNN (k=3) classifier
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

y_proba = knn.predict_proba(X_test)[:,1]
y_pred = (y_proba >= 0.5).astype(int)

results_df = pd.DataFrame({
    'y_test': y_test,
    'y_pred': y_pred,
    'y_proba': y_proba
})
results_df.head()

# %%
# 2 Functions for cleaning and training 

def clean_and_split(file_path, target_var, test_size=0.3, random_state=42):
    data = pd.read_csv(file_path)
    drop_cols = [
        'index','unitid','chronname','city','site','nicknames',
        'lat_y','long_x','vsa_year'
    ]
    data.drop(columns=drop_cols, inplace=True, errors='ignore')

    for cat in ['control','level','state','hbcu','flagship','carnegie_ct']:
        if cat in data.columns:
            data[cat] = data[cat].astype('category')
            data[cat] = data[cat].cat.add_categories('No').fillna('No')

    data = data.dropna(subset=[target_var])
    numeric_cols = data.select_dtypes(include=np.number).columns.tolist()
    data = data.dropna(subset=numeric_cols)

    threshold_val = data[target_var].median()
    data['target_class'] = (data[target_var] >= threshold_val).astype(int)

    categorical_vars = ['control','level','state','hbcu','flagship','carnegie_ct']
    data_encoded = pd.get_dummies(data, columns=categorical_vars, drop_first=True)

    predictors = [col for col in data_encoded.columns if col not in ['target_class', target_var]]
    numeric_predictors = data_encoded[predictors].select_dtypes(include=np.number).columns.tolist()
    scaler = MinMaxScaler()
    data_encoded[numeric_predictors] = scaler.fit_transform(data_encoded[numeric_predictors])

    X = data_encoded[numeric_predictors]
    y = data_encoded['target_class']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


    return X_train, y_train, X_test, y_test, threshold_val

 #If you adjusted the k hyperparameter what do you think would
#happen to the threshold function? Would the confusion matrix look the same at the same threshold 
#levels or not? Why or why not?

# The threshold function itself would not change but what goes into it would. The confusion matrix will not be the same at the same threshold level because applying the same threshold to those new probabilities results in different class assignments.


def train_test_knn_func(X_train, y_train, X_test, y_test, k=3, threshold=0.5):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)

    y_proba = knn.predict_proba(X_test)[:,1]
    y_pred = (y_proba >= threshold).astype(int)

    results_df = pd.DataFrame({
        'y_true': y_test,
        'y_pred': y_pred,
        'y_proba': y_proba
    })

    cm = confusion_matrix(y_test, y_pred)
    return results_df, cm

#Optimizing model

def optimize_knn_func(X_train, y_train, X_test, y_test, k_values=[3,5,7], thresholds=[0.4,0.5,0.6]):
    best_score = 0
    best_params = None
    best_results = None

    for k in k_values:
        for t in thresholds:
            results_df, cm = train_test_knn_func(X_train, y_train, X_test, y_test, k=k, threshold=t)
            accuracy = (results_df['y_true'] == results_df['y_pred']).mean()
            if accuracy > best_score:
                best_score = accuracy
                best_params = (k, t)
                best_results = results_df.copy()

    return best_results, best_params, best_score


#Testing the functions with the original target variable
# %%
# Example usage for original target
X_train, y_train, X_test, y_test, thresh_val = clean_and_split(file_path, target_var='vsa_grad_after6_transfer')

results_df, cm = train_test_knn_func(X_train, y_train, X_test, y_test, k=3, threshold=0.5)
print("Confusion matrix:\n", cm)
print(results_df.head())

#The matrix shows the model was 84% right for graduations after 6 years, which is fairly good

best_results, best_params, best_score = optimize_knn_func(X_train, y_train, X_test, y_test)
print("Best k and threshold:", best_params)
print("Best accuracy:", best_score)


# Testing the functions with a second target variable
# %%
# Example usage for a second target 
second_target = 'vsa_enroll_after6_first' 

X_train2, y_train2, X_test2, y_test2, thresh_val2 = clean_and_split(file_path, target_var=second_target)
best_results2, best_params2, best_score2 = optimize_knn_func(X_train2, y_train2, X_test2, y_test2)
print("Second target best k and threshold:", best_params2)
print("Second target best accuracy:", best_score2)

# The model performed very well and yes adjusting k values helps the model because more values means average over more neighbors, smoothing out predictions.
# Changing the threshold did not have a large effect on the model's performance, suggesting that the default threshold of 0.5 was already a good choice for this dataset.
