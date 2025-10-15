import shap

def plot_feature_importance(model, X):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)
    shap.summary_plot(shap_values, X, plot_type="bar")
