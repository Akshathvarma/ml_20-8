import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, silhouette_score

# Classifiers
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
import xgboost as xgb
import catboost as cb

# Clustering
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering

# Explainability
import shap
from lime.lime_tabular import LimeTabularExplainer


file_path = "/mnt/data/ecg.csv.xlsx"
df = pd.read_excel(file_path)

# Drop non-numeric column
X = df.drop(columns=["signal_type"])
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# A1. Continue experiments (Simulate labels for classification practice)


np.random.seed(42)
y = np.random.choice([0, 1], size=len(df))

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)


# A2. Cross-validation + Hyperparameter Tuning

svc = SVC()
param_dist = {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"]}
random_search = RandomizedSearchCV(svc, param_distributions=param_dist, cv=3, n_iter=5, random_state=42)
random_search.fit(X_train, y_train)

print("Best Params (SVC):", random_search.best_params_)


# A3. Classification with multiple classifiers

models = {
    "SVM": SVC(**random_search.best_params_),
    "DecisionTree": DecisionTreeClassifier(),
    "RandomForest": RandomForestClassifier(),
    "CatBoost": cb.CatBoostClassifier(verbose=0),
    "AdaBoost": AdaBoostClassifier(),
    "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss"),
    "NaiveBayes": GaussianNB(),
    "MLP": MLPClassifier(max_iter=500),
    "Perceptron": Perceptron()
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"\n{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

# Tabulate results
results_df = pd.DataFrame(results, index=["Accuracy"]).T
print("\nClassification Results:\n", results_df)


# A5. Clustering (since dataset unlabeled)

print("\n--- Clustering ---")
kmeans = KMeans(n_clusters=3, random_state=42).fit(X_scaled)
print("KMeans Silhouette:", silhouette_score(X_scaled, kmeans.labels_))

dbscan = DBSCAN(eps=1.5, min_samples=10).fit(X_scaled)
print("DBSCAN Silhouette:", silhouette_score(X_scaled, dbscan.labels_))

agg = AgglomerativeClustering(n_clusters=3).fit(X_scaled)
print("Agglomerative Silhouette:", silhouette_score(X_scaled, agg.labels_))

sns.scatterplot(x=X_scaled[:,0], y=X_scaled[:,1], hue=kmeans.labels_, palette="Set1")
plt.title("KMeans Clustering on ECG Dataset")
plt.show()


# O1. SHAP Explainability

print("\n--- SHAP Explainability ---")
explainer = shap.Explainer(models["RandomForest"], X_test)
shap_values = explainer(X_test[:100]) # explain first 100 samples
shap.summary_plot(shap_values, X_test, feature_names=X.columns)


# O2. LIME Explainability

print("\n--- LIME Explainability ---")
lime_explainer = LimeTabularExplainer(X_train, feature_names=X.columns, class_names=["Class0", "Class1"],
                                      discretize_continuous=True)

i = 10
exp = lime_explainer.explain_instance(X_test[i], models["RandomForest"].predict_proba, num_features=5)
exp.show_in_notebook(show_table=True)