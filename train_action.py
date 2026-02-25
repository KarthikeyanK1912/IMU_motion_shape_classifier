import numpy as np
import pandas as pd
import joblib
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from quaternion_sim import simulate_quaternion_rotation


def extract_features(acc, gyro):
    return np.array([
        np.mean(acc[:,0]), np.std(acc[:,0]),
        np.mean(acc[:,1]), np.std(acc[:,1]),
        np.mean(acc[:,2]), np.std(acc[:,2]),
        np.mean(gyro[:,0]), np.std(gyro[:,0]),
        np.mean(gyro[:,1]), np.std(gyro[:,1]),
        np.mean(gyro[:,2]), np.std(gyro[:,2]),
    ])


def generate_dataset(samples=100):
    X, y = [], []
    shapes = ["circle", "square", "triangle"]

    for shape in shapes:
        for _ in range(samples):
            acc, gyro, quat = simulate_quaternion_rotation(shape)
            X.append(extract_features(acc, gyro))
            y.append(shape)

    return np.array(X), np.array(y)


if __name__ == "__main__":
    print("Generating dataset...")
    X, y = generate_dataset(samples=50)

    print("Training model...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = SVC(kernel='rbf', probability=True)
    model.fit(X_train, y_train)

    print("Accuracy:", model.score(X_test, y_test))
    print(classification_report(y_test, model.predict(X_test)))

    joblib.dump(model, "models/imu_model.pkl")
    print("Model saved to models/imu_model.pkl")
