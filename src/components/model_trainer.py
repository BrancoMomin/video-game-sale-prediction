import os
import pickle
import sys

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score
from xgboost import XGBRegressor

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.exception import CustomException
from src.logger import logging


class ModelTrainer:
    def __init__(self):
        self.model_path = os.path.join("artifacts", "model.pkl")

    def initiate_model_trainer(self):

        try:
            logging.info("Starting model training")

            # Step 1: Reuse Unit 4 components

            train_path, test_path = DataIngestion().initiate_data_ingestion()

            X_train, y_train, X_test, y_test = (
                DataTransformation().initiate_data_transformation(train_path, test_path)
            )

            logging.info("Unit 4 components executed successfully")

            # Step 2: Shortlist candidate models

            candidates = {
                "LinearRegression": LinearRegression(),
                "RandomForest": RandomForestRegressor(random_state=42),
                "XGBoost": XGBRegressor(objective="reg:squarederror", random_state=42),
            }

            logging.info("Three candidate models created")

            # Step 3: Evaluate all three using 5-fold CV

            scores = {}

            for name, model in candidates.items():
                cv_scores = cross_val_score(
                    model, X_train, y_train, cv=5, scoring="neg_root_mean_squared_error"
                )

                mean_rmse = -cv_scores.mean()

                scores[name] = mean_rmse

                logging.info(f"{name}: Mean CV RMSE = {mean_rmse:.4f}")

                print(f"{name}: {mean_rmse:.4f}")

            # Display model comparison

            print("\nModel Comparison (5-fold CV RMSE)")

            for name, score in sorted(scores.items(), key=lambda item: item[1]):
                print(f"{name}: {score:.4f}")

            # Step 4: Tune the strongest candidate

            param_grids = {
                "LinearRegression": {"fit_intercept": [True, False]},
                "RandomForest": {
                    "n_estimators": [100, 200],
                    "max_depth": [5, 10, None],
                },
                "XGBoost": {"max_depth": [3, 5, 7], "learning_rate": [0.01, 0.1, 0.3]},
            }

            # Lower RMSE means better performance

            best_name = min(scores, key=scores.get)

            logging.info(f"Selected model for tuning: {best_name}")

            print("\nSelected Model:", best_name)

            search = GridSearchCV(
                candidates[best_name],
                param_grids[best_name],
                cv=5,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
            )

            search.fit(X_train, y_train)

            print("Best Parameters:", search.best_params_)
            print("Best CV RMSE:", -search.best_score_)

            logging.info(f"Best parameters: {search.best_params_}")

            best_model = search.best_estimator_

            # Step 5: Confirm on the held-out test set

            predictions = best_model.predict(X_test)

            test_mae = mean_absolute_error(y_test, predictions)

            test_mse = mean_squared_error(y_test, predictions)

            test_rmse = test_mse**0.5

            test_r2 = r2_score(y_test, predictions)

            print("\nFinal Test Results")
            print(f"MAE: {test_mae:.4f}")
            print(f"MSE: {test_mse:.4f}")
            print(f"RMSE: {test_rmse:.4f}")
            print(f"R2 Score: {test_r2:.4f}")

            logging.info(f"Final Test RMSE: {test_rmse:.4f}")

            logging.info(f"Final Test R2: {test_r2:.4f}")

            # Step 6: Save the winner

            os.makedirs("artifacts", exist_ok=True)

            with open(self.model_path, "wb") as file:
                pickle.dump(best_model, file)

            logging.info("Best model saved successfully to artifacts/model.pkl")

            print("\nBest model saved to artifacts/model.pkl")

            return {
                "best_model": best_name,
                "best_parameters": search.best_params_,
                "best_cv_rmse": float(-search.best_score_),
                "test_mae": float(test_mae),
                "test_mse": float(test_mse),
                "test_rmse": float(test_rmse),
                "test_r2": float(test_r2),
            }

        except Exception as e:
            logging.exception("Error occurred during model training")

            raise CustomException(e, sys) from e
