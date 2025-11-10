import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, roc_curve
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
import pickle
import warnings
warnings.filterwarnings('ignore')

class CustomerChurnPredictor:
    """
    A class to predict customer churn for telecom service providers
    """
    
    def __init__(self):
        self.models = {}
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.best_model = None
        
    def load_and_preprocess_data(self, file_path):
        """
        Load and preprocess the customer churn dataset
        """
        # Load the data
        df = pd.read_csv(file_path)
        
        # Replace empty spaces with NaN and drop them
        df.replace(" ", np.nan, inplace=True)
        df.dropna(inplace=True)
        
        # Convert TotalCharges to numeric
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'])
        
        # Remove customerID as it's not a feature for prediction
        df.drop('customerID', axis=1, inplace=True)
        
        # Encode categorical variables
        encoder = LabelEncoder()
        for col in df.columns:
            if df[col].dtype == 'object':
                df[col] = encoder.fit_transform(df[col])
        
        # Separate features and target
        X = df.drop('Churn', axis=1)
        y = df['Churn']
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.25, random_state=42
        )
        
        print(f"Data loaded and preprocessed: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"Training set: {self.X_train.shape[0]} samples")
        print(f"Test set: {self.X_test.shape[0]} samples")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_chaid_model(self):
        """
        Train a CHAID-like Decision Tree model
        """
        print("Training CHAID (Decision Tree) model...")
        
        # Create and train the CHAID model (using Decision Tree with entropy)
        chaid_model = DecisionTreeClassifier(criterion='entropy', random_state=42)
        chaid_model.fit(self.X_train, self.y_train)
        
        # Make predictions
        y_pred_tree = chaid_model.predict(self.X_test)
        
        # Calculate metrics
        tree_accuracy = accuracy_score(self.y_test, y_pred_tree)
        tree_auc = roc_auc_score(self.y_test, chaid_model.predict_proba(self.X_test)[:, 1])
        
        print(f"CHAID Model - Accuracy: {tree_accuracy:.4f}")
        print(f"CHAID Model - ROC-AUC: {tree_auc:.4f}")
        print("\nCHAID Classification Report:")
        print(classification_report(self.y_test, y_pred_tree))
        
        # Store the model
        self.models['CHAID'] = chaid_model
        return chaid_model, tree_accuracy, tree_auc
    
    def train_logistic_regression(self):
        """
        Train a Logistic Regression model
        """
        print("Training Logistic Regression model...")
        
        # Create and train the logistic regression model
        log_model = LogisticRegression(max_iter=200, random_state=42)
        log_model.fit(self.X_train, self.y_train)
        
        # Make predictions
        y_pred_log = log_model.predict(self.X_test)
        
        # Calculate metrics
        log_accuracy = accuracy_score(self.y_test, y_pred_log)
        log_auc = roc_auc_score(self.y_test, log_model.predict_proba(self.X_test)[:, 1])
        
        print(f"Logistic Regression - Accuracy: {log_accuracy:.4f}")
        print(f"Logistic Regression - ROC-AUC: {log_auc:.4f}")
        print("\nLogistic Regression Classification Report:")
        print(classification_report(self.y_test, y_pred_log))
        
        # Store the model
        self.models['Logistic_Regression'] = log_model
        return log_model, log_accuracy, log_auc
    
    def compare_models(self):
        """
        Compare both models and select the best one
        """
        if 'CHAID' not in self.models or 'Logistic_Regression' not in self.models:
            print("Please train both models first!")
            return
        
        # Get AUC scores for comparison
        chaid_auc = roc_auc_score(self.y_test, self.models['CHAID'].predict_proba(self.X_test)[:, 1])
        log_auc = roc_auc_score(self.y_test, self.models['Logistic_Regression'].predict_proba(self.X_test)[:, 1])
        
        print(f"\nModel Comparison:")
        print(f"CHAID ROC-AUC: {chaid_auc:.4f}")
        print(f"Logistic Regression ROC-AUC: {log_auc:.4f}")
        
        # Choose the best model based on AUC
        if log_auc > chaid_auc:
            self.best_model = self.models['Logistic_Regression']
            print("Logistic Regression selected as best model")
        else:
            self.best_model = self.models['CHAID']
            print("CHAID model selected as best model")
        
        return self.best_model
    
    def plot_roc_curves(self):
        """
        Plot ROC curves for both models
        """
        if 'CHAID' not in self.models or 'Logistic_Regression' not in self.models:
            print("Please train both models first!")
            return
        
        # Get probabilities for both models
        y_prob_tree = self.models['CHAID'].predict_proba(self.X_test)[:, 1]
        y_prob_log = self.models['Logistic_Regression'].predict_proba(self.X_test)[:, 1]
        
        # Calculate ROC curves
        fpr1, tpr1, _ = roc_curve(self.y_test, y_prob_tree)
        fpr2, tpr2, _ = roc_curve(self.y_test, y_prob_log)
        
        # Plot ROC curves
        plt.figure(figsize=(7, 5))
        plt.plot(fpr1, tpr1, label="CHAID Model")
        plt.plot(fpr2, tpr2, label="Logistic Regression")
        plt.plot([0, 1], [0, 1], '--', label='Random Classifier')
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve Comparison")
        plt.legend()
        plt.grid(True)
        plt.show()
    
    def save_best_model(self, filepath="churn_model.pkl"):
        """
        Save the best model to a file
        """
        if self.best_model is None:
            print("No best model found. Train and compare models first!")
            return
        
        pickle.dump(self.best_model, open(filepath, "wb"))
        print(f"✅ Best model saved as {filepath}")
    
    def run_complete_analysis(self, file_path):
        """
        Run the complete analysis pipeline
        """
        print("Starting Customer Churn Prediction Analysis...")
        print("="*50)
        
        # Load and preprocess data
        self.load_and_preprocess_data(file_path)
        
        print("\n" + "="*50)
        
        # Train models
        self.train_chaid_model()
        print("\n" + "-"*30)
        self.train_logistic_regression()
        
        print("\n" + "="*50)
        
        # Compare models
        self.compare_models()
        
        # Plot ROC curves
        self.plot_roc_curves()
        
        # Save the best model
        self.save_best_model()
        
        print("\nAnalysis complete!")
        return self.best_model


if __name__ == "__main__":
    # Example usage
    predictor = CustomerChurnPredictor()
    
    # You need to specify the path to your data file
    # For example: "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    data_file_path = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    
    try:
        # Check if the data file exists before running the analysis
        import os
        if not os.path.exists(data_file_path):
            print(f"Data file '{data_file_path}' not found.")
            print("Please make sure the dataset file is in the correct location.")
        else:
            print(f"Found dataset: {data_file_path}")
            print("Starting analysis...")
            
            # Run the complete analysis and get the best model
            best_model = predictor.run_complete_analysis(data_file_path)
            
            # Show model output
            if best_model is not None:
                print("\n" + "="*50)
                print("MODEL OUTPUT SUMMARY")
                print("="*50)
                
                # Test the model to show actual predictions
                if predictor.X_test is not None and predictor.y_test is not None:
                    # Get predictions
                    y_pred = best_model.predict(predictor.X_test)
                    y_prob = best_model.predict_proba(predictor.X_test)[:, 1]
                    
                    # Calculate metrics
                    accuracy = accuracy_score(predictor.y_test, y_pred)
                    auc_score = roc_auc_score(predictor.y_test, y_prob)
                    
                    print(f"Model Accuracy: {accuracy:.4f}")
                    print(f"Model ROC-AUC Score: {auc_score:.4f}")
                    
                    # Show some sample predictions
                    print(f"\nSample predictions from test set (first 10):")
                    for i in range(min(10, len(y_pred))):
                        actual = predictor.y_test.iloc[i]
                        predicted = y_pred[i]
                        prob = y_prob[i]
                        print(f"  Actual: {actual}, Predicted: {predicted}, Probability: {prob:.3f}")
                        
                print("\nModel training and evaluation completed successfully!")
            else:
                print("No model was created due to errors during analysis.")
                
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()