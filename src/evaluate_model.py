import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error

def evaluate(y_true, y_pred, model_name="Model"):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    print(f"{model_name}: R²={r2:.3f}, MAE=₹{mae:,.0f}")
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title(f"{model_name} Performance")
    plt.show()
