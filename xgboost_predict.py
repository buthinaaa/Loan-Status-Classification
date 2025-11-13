import warnings
warnings.filterwarnings('ignore')

import argparse
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import sklearn
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
import os
import json
from preprocess import preprocess_data

# Set explicit tracking URI to local directory
mlflow.set_tracking_uri("file:./mlruns")

# File to store best parameters
BEST_PARAMS_FILE = "best_xgboost_params.json"

def load_best_params():
    """Load best parameters from previous runs if they exist"""
    if os.path.exists(BEST_PARAMS_FILE):
        try:
            with open(BEST_PARAMS_FILE, 'r') as f:
                params = json.load(f)
            print(f"✓ Loaded best parameters from previous search: {params}")
            return params
        except Exception as e:
            print(f"Warning: Could not load best params: {e}")
    return None

def save_best_params(params):
    """Save best parameters for future use"""
    try:
        with open(BEST_PARAMS_FILE, 'w') as f:
            json.dump(params, f, indent=4)
        print(f"✓ Best parameters saved to {BEST_PARAMS_FILE}")
    except Exception as e:
        print(f"Warning: Could not save best params: {e}")

def train_xgboost(X_train, y_train, X_test, y_test, n_estimators, max_depth, 
                  learning_rate, subsample, colsample_bytree, gamma, reg_lambda, 
                  reg_alpha, min_child_weight, perform_search=False, use_best=False, 
                  search_type='random', register_model=True):
    """
    Train XGBoost with optional hyperparameter tuning
    
    Args:
        perform_search: If True, performs hyperparameter search
        use_best: If True, uses best parameters from previous search (if available)
        search_type: Type of search - 'random' or 'grid'
        register_model: If True, registers model to MLflow Model Registry
    """
    try:
        # Define comprehensive parameter grid for both grid and random search
        comprehensive_param_grid = {
            'n_estimators': [100, 200, 300, 400, 500],
            'max_depth': [3, 4, 5, 6, 8, 10],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
            'gamma': [0, 0.1, 0.2, 0.3, 0.4],
            'reg_lambda': [0.5, 1, 1.5, 2, 3],
            'reg_alpha': [0, 0.1, 0.5, 1],
            'min_child_weight': [1, 3, 5, 7]
        }
        
        # For grid search, use a smaller subset (since it's exhaustive)
        if search_type == 'grid':
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 5, 6, 8],
                'learning_rate': [0.05, 0.1, 0.2],
                'subsample': [0.7, 0.8, 0.9],
                'colsample_bytree': [0.7, 0.8, 0.9],
                'gamma': [0, 0.1, 0.2],
                'reg_lambda': [1, 1.5, 2],
                'reg_alpha': [0, 0.1],
                'min_child_weight': [1, 3, 5]
            }
        else:
            # For random search, use the full comprehensive grid
            param_grid = comprehensive_param_grid
        
        # Check if we should use best params from previous search
        if use_best and not perform_search:
            saved_params = load_best_params()
            if saved_params:
                print("Using best parameters from previous search...")
                n_estimators = saved_params.get('n_estimators', n_estimators)
                max_depth = saved_params.get('max_depth', max_depth)
                learning_rate = saved_params.get('learning_rate', learning_rate)
                subsample = saved_params.get('subsample', subsample)
                colsample_bytree = saved_params.get('colsample_bytree', colsample_bytree)
                gamma = saved_params.get('gamma', gamma)
                reg_lambda = saved_params.get('reg_lambda', reg_lambda)
                reg_alpha = saved_params.get('reg_alpha', reg_alpha)
                min_child_weight = saved_params.get('min_child_weight', min_child_weight)
        
        if perform_search:
            xgb_model = xgb.XGBClassifier(
                random_state=45,
                eval_metric='logloss',
                scale_pos_weight=(y_train.value_counts()[0] / y_train.value_counts()[1])
            )
            
            if search_type == 'grid':
                print("Performing GRID SEARCH (exhaustive)...")
                total_combinations = 1
                for v in param_grid.values():
                    total_combinations *= len(v)
                print(f"Total combinations to try: {total_combinations}")
                
                search = GridSearchCV(
                    xgb_model, 
                    param_grid=param_grid, 
                    cv=3, 
                    n_jobs=-1, 
                    verbose=2,
                    scoring='accuracy'
                )
            else:
                print("Performing RANDOM SEARCH...")
                search = RandomizedSearchCV(
                    xgb_model, 
                    param_distributions=param_grid, 
                    n_iter=50, 
                    cv=3, 
                    random_state=45, 
                    n_jobs=-1, 
                    verbose=2,
                    scoring='accuracy'
                )
            
            search.fit(X_train, y_train)
            best_model = search.best_estimator_
            best_params = search.best_params_
            print(f"\nBest parameters found: {best_params}")
            print(f"Best cross-validation score: {search.best_score_:.4f}")
            
            # Save best parameters for future use
            save_best_params(best_params)
        else:
            # Use provided parameters
            print("Training with provided parameters...")
            best_model = xgb.XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                gamma=gamma,
                reg_lambda=reg_lambda,
                reg_alpha=reg_alpha,
                min_child_weight=min_child_weight,
                random_state=45,
                eval_metric='logloss',
                scale_pos_weight=(y_train.value_counts()[0] / y_train.value_counts()[1])
            )
            best_model.fit(X_train, y_train)
            best_params = {
                'n_estimators': n_estimators,
                'max_depth': max_depth,
                'learning_rate': learning_rate,
                'subsample': subsample,
                'colsample_bytree': colsample_bytree,
                'gamma': gamma,
                'reg_lambda': reg_lambda,
                'reg_alpha': reg_alpha,
                'min_child_weight': min_child_weight
            }

        y_pred = best_model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')

        # Set experiment explicitly
        mlflow.set_experiment('loan-approval-classification')
        
        # Disable autologging to avoid conflicts
        mlflow.xgboost.autolog(disable=True)
        
        with mlflow.start_run():
            mlflow.set_tag('model', 'XGBoost')
            mlflow.set_tag('search_performed', str(perform_search))
            mlflow.set_tag('search_type', search_type if perform_search else 'none')
            mlflow.log_params(best_params)
            mlflow.log_metrics({'accuracy': accuracy, 'f1_score': f1})
            
            # Log visualizations FIRST (at root level)
            # These will be separate artifacts for analysis
            
            # Log confusion matrix
            try:
                plt.figure(figsize=(10, 8))
                cm = confusion_matrix(y_test, y_pred)
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
                plt.title('XGBoost - Confusion Matrix')
                plt.xlabel('Predicted')
                plt.ylabel('Actual')
                plt.tight_layout()
                
                mlflow.log_figure(plt.gcf(), 'xgb_confusion_matrix.png')
                plt.close()
                print("✓ Confusion matrix logged successfully")
            except Exception as e:
                print(f"Warning: Could not log confusion matrix: {e}")
            
            # Log classification report heatmap
            try:
                report = classification_report(y_test, y_pred, output_dict=True)
                report_df = pd.DataFrame(report).transpose()
                plt.figure(figsize=(10, 6))
                sns.heatmap(report_df.iloc[:-1, :3].T, annot=True, cmap='Blues', fmt='.3f')
                plt.title('Classification Report Heatmap')
                mlflow.log_figure(plt.gcf(), 'classification_report_heatmap.png')
                plt.close()
                print("✓ Classification report heatmap logged successfully")
            except Exception as e:
                print(f"Warning: Could not log classification report heatmap: {e}")
            
            # Now log the model
            try:
                # Create proper input example
                if isinstance(X_test, pd.DataFrame):
                    input_example = X_test.iloc[:1]
                elif isinstance(X_test, np.ndarray):
                    input_example = X_test[:1]
                else:
                    input_example = None

                print("Logging model to MLflow...")
                
                from mlflow.models.signature import infer_signature
                
                # Infer signature from training data
                signature = infer_signature(X_train, best_model.predict(X_train))
                
                # Use log_model to properly register the model
                model_info = mlflow.xgboost.log_model(
                    xgb_model=best_model,
                    artifact_path="model",  # Standard path
                    signature=signature,
                    input_example=input_example,
                    registered_model_name="loan-approval-xgboost" if register_model else None,
                    pip_requirements=[
                        f"xgboost=={xgb.__version__}",
                        f"scikit-learn=={sklearn.__version__}",
                        "numpy",
                        "pandas"
                    ]
                )
                
                print(f"✓ Model logged successfully!")
                if register_model:
                    print(f"✓ Model registered as 'loan-approval-xgboost'")
                
            except Exception as e:
                print(f"Error logging model: {e}")
                import traceback
                traceback.print_exc()
                raise
            
            # Log confusion matrix as separate artifact
            try:
                plt.figure(figsize=(10, 8))
                cm = confusion_matrix(y_test, y_pred)
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
                plt.title('XGBoost - Confusion Matrix')
                plt.xlabel('Predicted')
                plt.ylabel('Actual')
                plt.tight_layout()
                
                mlflow.log_figure(plt.gcf(), 'xgb_confusion_matrix.png')
                plt.close()
                print("✓ Confusion matrix logged successfully")
            except Exception as e:
                print(f"Warning: Could not log confusion matrix: {e}")
            
            # Log classification report as separate artifact
            try:
                report = classification_report(y_test, y_pred, output_dict=True)
                report_df = pd.DataFrame(report).transpose()
                plt.figure(figsize=(10, 6))
                sns.heatmap(report_df.iloc[:-1, :3].T, annot=True, cmap='Blues', fmt='.3f')
                plt.title('Classification Report Heatmap')
                mlflow.log_figure(plt.gcf(), 'classification_report_heatmap.png')
                plt.close()
                print("✓ Classification report heatmap logged successfully")
            except Exception as e:
                print(f"Warning: Could not log classification report heatmap: {e}")
            
            # Log model - FIXED VERSION
            try:
                # Create proper input example
                if isinstance(X_test, pd.DataFrame):
                    input_example = X_test.iloc[:1]
                elif isinstance(X_test, np.ndarray):
                    input_example = X_test[:1]
                else:
                    input_example = None

                print("Logging model to MLflow...")
                
                from mlflow.models.signature import infer_signature
                
                # Infer signature from training data
                signature = infer_signature(X_train, best_model.predict(X_train))
                
                # Use log_model to properly register the model
                model_info = mlflow.xgboost.log_model(
                    xgb_model=best_model,
                    artifact_path="model",  # Standard path
                    signature=signature,
                    input_example=input_example,
                    registered_model_name="loan-approval-xgboost" if register_model else None,
                    pip_requirements=[
                        f"xgboost=={xgb.__version__}",
                        f"scikit-learn=={sklearn.__version__}",
                        "numpy",
                        "pandas"
                    ]
                )
                
                print(f"✓ Model logged successfully!")
                if register_model:
                    print(f"✓ Model registered as 'loan-approval-xgboost'")
                
            except Exception as e:
                print(f"Error logging model: {e}")
                import traceback
                traceback.print_exc()
                raise
            
            # Get run info
            run = mlflow.active_run()
            
            # List all artifacts to verify
            print("\n" + "="*60)
            print("Artifacts logged in this run:")
            client = mlflow.tracking.MlflowClient()
            artifacts = client.list_artifacts(run.info.run_id)
            for artifact in artifacts:
                print(f"  ✓ {artifact.path}")
                if artifact.is_dir:
                    sub_artifacts = client.list_artifacts(run.info.run_id, artifact.path)
                    for sub in sub_artifacts:
                        print(f"      - {sub.path}")
            print("="*60)
            
            print(f"\n{'='*60}")
            print(f"Run Information:")
            print(f"  Run ID: {run.info.run_id}")
            print(f"  Experiment ID: {run.info.experiment_id}")
            print(f"  Artifact URI: {run.info.artifact_uri}")
            print(f"  Tracking URI: {mlflow.get_tracking_uri()}")
            print(f"  Model URI: runs:/{run.info.run_id}/model")
            print(f"{'='*60}")
            
            print(f"\n{'='*50}")
            print(f"XGBoost Results:")
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  F1-Score: {f1:.4f}")
            print(f"  Best parameters: {best_params}")
            print(f"{'='*50}\n")
            
            # Print detailed classification report
            print("Detailed Classification Report:")
            print(classification_report(y_test, y_pred))
            
        return best_model, accuracy, f1, best_params
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()
        raise

def main():
    parser = argparse.ArgumentParser(description='Train XGBoost classifier for loan approval prediction')
    parser.add_argument('--n_estimators', type=int, default=200, 
                       help='Number of boosting rounds (default: 200)')
    parser.add_argument('--max_depth', type=int, default=8,
                       help='Maximum tree depth (default: 8)')
    parser.add_argument('--learning_rate', type=float, default=0.1,
                       help='Learning rate (default: 0.1)')
    parser.add_argument('--subsample', type=float, default=0.6,
                       help='Subsample ratio of training instances (default: 0.6)')
    parser.add_argument('--colsample_bytree', type=float, default=0.8,
                       help='Subsample ratio of columns when constructing each tree (default: 0.8)')
    parser.add_argument('--gamma', type=float, default=0.1,
                       help='Minimum loss reduction required to make a split (default: 0.1)')
    parser.add_argument('--reg_lambda', type=float, default=3,
                       help='L2 regularization term on weights (default: 3)')
    parser.add_argument('--reg_alpha', type=float, default=0.1,
                       help='L1 regularization term on weights (default: 0.1)')
    parser.add_argument('--min_child_weight', type=int, default=1,
                       help='Minimum sum of instance weight needed in a child (default: 1)')
    parser.add_argument('--search', action='store_true',
                       help='Perform hyperparameter search')
    parser.add_argument('--use-best', action='store_true',
                       help='Use best parameters from previous search')
    parser.add_argument('--search-type', type=str, default='random', choices=['random', 'grid'],
                       help='Type of hyperparameter search: random or grid (default: random)')
    parser.add_argument('--no-register', action='store_true',
                       help='Do not register model to Model Registry')
    
    args = parser.parse_args()
    
    try:
        # Print tracking info before starting
        print(f"MLflow Tracking URI: {mlflow.get_tracking_uri()}")
        
        # Preprocess data
        print("Loading and preprocessing data...")
        X_train, X_test, y_train, y_test = preprocess_data()
        
        print(f"Training set size: {X_train.shape}")
        print(f"Test set size: {X_test.shape}")
        print(f"Number of classes: {len(np.unique(y_train))}")
        print(f"Class distribution: {dict(zip(*np.unique(y_train, return_counts=True)))}")
        
        # Train model
        model, accuracy, f1, params = train_xgboost(
            X_train, y_train, X_test, y_test,
            args.n_estimators, args.max_depth, 
            args.learning_rate, args.subsample,
            args.colsample_bytree, args.gamma,
            args.reg_lambda, args.reg_alpha,
            args.min_child_weight,
            perform_search=args.search,
            use_best=args.use_best,
            search_type=args.search_type,
            register_model=not args.no_register
        )
        
        print("\n" + "✅ "*20)
        print("Training completed successfully!")
        print("\n" + "="*60)
        print("\nTo view experiments and models:")
        print("  1. Run: mlflow ui")
        print("  2. Open: http://localhost:5000 in your browser")
        print("  3. Check the 'loan-approval-classification' experiment")
        print("  4. Go to 'Models' tab to see registered models")
        print("  5. Or check the 'mlruns' folder in your project directory")
        print("="*60 + "\n")
        
        print("\nTo load the model later:")
        print("  import mlflow")
        print("  model = mlflow.xgboost.load_model('models:/loan-approval-xgboost/latest')")
        print("  # or")
        print(f"  # model = mlflow.xgboost.load_model('runs:/<run_id>/model')")
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"Fatal error: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == '__main__':
    main()