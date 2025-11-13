import warnings
warnings.filterwarnings('ignore')

import argparse
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import os
import json
from preprocess import preprocess_data

# Set explicit tracking URI to local directory
mlflow.set_tracking_uri("file:./mlruns")

# File to store best parameters
BEST_PARAMS_FILE = "best_logistic_regression_params.json"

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

def train_logistic_regression(X_train, y_train, X_test, y_test, C, penalty, solver, 
                               max_iter, perform_search=False, use_best=False, 
                               search_type='random', register_model=True):
    """
    Train Logistic Regression with optional hyperparameter tuning
    
    Args:
        perform_search: If True, performs hyperparameter search
        use_best: If True, uses best parameters from previous search (if available)
        search_type: Type of search - 'random' or 'grid'
        register_model: If True, registers model to MLflow Model Registry
    """
    try:
        # Define parameter grid
        if search_type == 'grid':
            # Smaller grid for Grid Search (exhaustive)
            param_grid = {
                'C': [0.1, 1, 10],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga'],
                'max_iter': [500, 1000, 2000]
            }
        else:
            # Larger grid for Random Search (samples randomly)
            param_grid = {
                'C': [0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga'],
                'max_iter': [100, 500, 1000, 2000]
            }
        
        # Check if we should use best params from previous search
        if use_best and not perform_search:
            saved_params = load_best_params()
            if saved_params:
                print("Using best parameters from previous search...")
                C = saved_params.get('C', C)
                penalty = saved_params.get('penalty', penalty)
                solver = saved_params.get('solver', solver)
                max_iter = saved_params.get('max_iter', max_iter)
        
        if perform_search:
            lr = LogisticRegression(random_state=45, multi_class='auto')
            
            if search_type == 'grid':
                print("Performing GRID SEARCH (exhaustive)...")
                total_combinations = 1
                for v in param_grid.values():
                    total_combinations *= len(v)
                print(f"Total combinations to try: {total_combinations}")
                
                search = GridSearchCV(
                    lr, 
                    param_grid=param_grid, 
                    cv=3, 
                    n_jobs=-1, 
                    verbose=2,
                    scoring='accuracy'
                )
            else:
                print("Performing RANDOM SEARCH...")
                search = RandomizedSearchCV(
                    lr, 
                    param_distributions=param_grid, 
                    n_iter=20, 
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
            best_model = LogisticRegression(
                C=C,
                penalty=penalty,
                solver=solver,
                max_iter=max_iter,
                random_state=45,
                multi_class='auto'
            )
            best_model.fit(X_train, y_train)
            best_params = {
                'C': C,
                'penalty': penalty,
                'solver': solver,
                'max_iter': max_iter
            }

        y_pred = best_model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')

        # Set experiment explicitly
        mlflow.set_experiment('loan-approval-classification')
        
        # Disable autologging to avoid conflicts
        mlflow.sklearn.autolog(disable=True)
        
        with mlflow.start_run():
            mlflow.set_tag('model', 'LogisticRegression')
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
                sns.heatmap(cm, annot=True, fmt='d', cmap='Greens')
                plt.title('Logistic Regression - Confusion Matrix')
                plt.xlabel('Predicted')
                plt.ylabel('Actual')
                plt.tight_layout()
                
                mlflow.log_figure(plt.gcf(), 'lr_confusion_matrix.png')
                plt.close()
                print("✓ Confusion matrix logged successfully")
            except Exception as e:
                print(f"Warning: Could not log confusion matrix: {e}")
            
            # Log classification report heatmap
            try:
                report = classification_report(y_test, y_pred, output_dict=True)
                report_df = pd.DataFrame(report).transpose()
                plt.figure(figsize=(10, 6))
                sns.heatmap(report_df.iloc[:-1, :3].T, annot=True, cmap='Greens', fmt='.3f')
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
                model_info = mlflow.sklearn.log_model(
                    sk_model=best_model,
                    artifact_path="model",  # Standard path
                    signature=signature,
                    input_example=input_example,
                    registered_model_name="loan-approval-logistic-regression" if register_model else None,
                    pip_requirements=[
                        f"scikit-learn=={sklearn.__version__}",
                        "numpy",
                        "pandas"
                    ]
                )
                
                print(f"✓ Model logged successfully!")
                if register_model:
                    print(f"✓ Model registered as 'loan-approval-logistic-regression'")
                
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
            print(f"Logistic Regression Results:")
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
    parser = argparse.ArgumentParser(description='Train Logistic Regression classifier for loan approval prediction')
    parser.add_argument('--C', type=float, default=1.0,
                       help='Inverse of regularization strength (default: 1.0)')
    parser.add_argument('--penalty', type=str, default='l2',
                       help='Penalty norm (l1 or l2) (default: l2)')
    parser.add_argument('--solver', type=str, default='liblinear',
                       help='Algorithm to use in optimization (default: liblinear)')
    parser.add_argument('--max_iter', type=int, default=1000,
                       help='Maximum number of iterations (default: 1000)')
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
        model, accuracy, f1, params = train_logistic_regression(
            X_train, y_train, X_test, y_test,
            args.C, args.penalty, args.solver, args.max_iter,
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
        print("  model = mlflow.sklearn.load_model('models:/loan-approval-logistic-regression/latest')")
        print("  # or")
        print(f"  # model = mlflow.sklearn.load_model('runs:/<run_id>/model')")
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"Fatal error: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == '__main__':
    main()