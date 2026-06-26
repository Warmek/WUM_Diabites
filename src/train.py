import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import f1_score, precision_score, recall_score

warnings.filterwarnings('ignore')
# Set plotting style
plt.style.use('seaborn-v0_8-whitegrid')

# --- 1. Data Loading and Preprocessing ---

# Load the data
try:
    # NOTE: Corrected the file name path in the print statement for clarity
    df = pd.read_csv("data/diabetes.csv")
except FileNotFoundError:
    # IMPORTANT: Update this path if your file name is different
    print("Error: Please make sure the file 'data/diabetes.csv' is in the correct path.")
    exit()

df = df.drop_duplicates()

# Handling zero values (Imputation)
df['Glucose'] = df['Glucose'].replace(0, df['Glucose'].mean())
df['BloodPressure'] = df['BloodPressure'].replace(0, df['BloodPressure'].mean())
df['SkinThickness'] = df['SkinThickness'].replace(0, df['SkinThickness'].median())
df['Insulin'] = df['Insulin'].replace(0, df['Insulin'].median())
df['BMI'] = df['BMI'].replace(0, df['BMI'].median())

# --- 2. Scaling and Feature Selection ---
from sklearn.preprocessing import QuantileTransformer

# Drop columns that are not suitable for the MLP classifier
df_selected = df.drop(['BloodPressure', 'Insulin', 'DiabetesPedigreeFunction'], axis='columns')
x = df_selected

# Applying Quantile Transformation
quantile = QuantileTransformer(output_distribution='normal', n_quantiles=1000)
X_scaled = quantile.fit_transform(x)
X = pd.DataFrame(X_scaled, columns=df_selected.columns)

target_name = 'Outcome'
y = df_selected[target_name]
X = X.drop(target_name, axis=1)

print("Scaled Data Head:")
print(X.head())


# --- 3. Visualization of Initial Data Distribution ---
# Visualize feature relationships before modeling
print("\nGenerating Feature Pair Plot...")
sns.pairplot(df_selected, hue='Outcome', markers=["o", "X"])
plt.suptitle("Feature Distribution vs Outcome (Original Data)", y=1.02)
plt.savefig("out/pairplot_raw_data.png")
print("Saved pairplot_raw_data.png")


# --- 4. Model Training and Testing ---

# Splitting data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# --- *** CRITICAL FIX APPLIED HERE *** ---
# Removing KNN parameters (n_neighbors, p, weights, metric) 
# because the estimator is MLPClassifier.
# We simplify the grid search to test only different MLP parameters.
param_grid_mlp = {
    'alpha': [0.0001, 0.001, 0.01], # Regularization parameter
    'learning_rate_init': [1e-2, 1e-3] # Initial learning rate
}

model = MLPClassifier(random_state=42, max_iter=30_000)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=1)

# The model now uses the appropriate parameters
grid_search = GridSearchCV(
    estimator=model, 
    param_grid=param_grid_mlp, 
    n_jobs=-1, 
    cv=cv, 
    scoring='f1', 
    error_score=0
)

# Training the model
best_model = grid_search.fit(X_train, y_train)
print(f"\nBest MLP Parameters found: {best_model.best_params_}")

# Prediction
# Using the best estimator for prediction
knn_pred = best_model.best_estimator_.predict(X_test)


# --- 5. Performance Evaluation ---

print("\n" + "="*50)
print("        CLASSIFICATION PERFORMANCE REPORT    ")
print("="*50)
print("Classification Report:\n", classification_report(y_test, knn_pred))
print("F1 Score:", f1_score(y_test, knn_pred))
print("Precision:", precision_score(y_test, knn_pred))
print("Recall:", recall_score(y_test, knn_pred))


# --- 6. GENERATE VISUALIZATION: ROC CURVE ---

# Get the probabilities for the positive class (class 1)
y_proba = best_model.best_estimator_.predict_proba(X_test)[:, 1]

# Calculate ROC curve and AUC
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

# Plotting the ROC Curve
plt.figure(figsize=(8, 8))
plt.plot(fpr, tpr, color='deeppink', label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--', label='Chance (AUC = 0.5)')
plt.xlabel('False Positive Rate (FPR)')
plt.ylabel('True Positive Rate (TPR)')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend()
plt.savefig("out/roc_curve.png")
print("\nSaved Visualization: roc_curve.png")


# --- 7. Visualization of Confusion Matrix ---

# Generating and saving the confusion matrix plot
cm = confusion_matrix(y_test, knn_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Predicted 0', 'Predicted 1'], 
            yticklabels=['Actual 0', 'Actual 1'])
plt.title('Confusion Matrix')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.savefig("out/confusion_matrix.png")
print("Saved Visualization: confusion_matrix.png")

# Optional: Display the saved plot (if running in an interactive environment)
plt.show()
