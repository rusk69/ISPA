# Customer Churn Prediction Analysis

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-green.svg)](https://GitHub.com/your-username/your-repo/maintainers)
[![LinkedIn](https://img.shields.io/badge/-LinkedIn-blue.svg?style=flat-square&logo=linkedin&colorB=555)](https://linkedin.com/in/your-profile)

</div>

This project focuses on developing machine learning models to predict customer churn for telecommunications companies. By analyzing customer data, we can identify patterns that indicate when a customer is likely to discontinue their service, allowing for proactive retention strategies.

## 📊 Project Overview

**Objective**: To build and evaluate predictive models for identifying customers at risk of churning  
**Dataset**: Telco Customer Churn Dataset  
**Models**: Decision Tree (CHAID approach) and Logistic Regression  
**Primary Metric**: ROC-AUC Score  
**Best Performing Model**: Logistic Regression

## 🏗️ Project Structure

```
├── churn_prediction.py          # Main Python implementation
├── Customer_Churn_Analysis.ipynb # Original Jupyter notebook
├── WA_Fn-UseC_-Telco-Customer-Churn.csv # Dataset file
├── churn_model.pkl              # Trained model
└── README.md
```

## 📋 Dataset Information

- **Source**: Telecommunications service provider data
- **Records**: ~7,043 customer records
- **Target Variable**: Churn (Yes/No)
- **Features**: 20+ variables including tenure, contract type, payment method, etc.

### Selected Features
| Feature Name | Description |
|--------------|-------------|
| tenure | Number of months customer has been with company |
| MonthlyCharges | Amount charged to customer monthly |
| TotalCharges | Total amount charged to customer |
| Contract | Type of contract (month-to-month, one year, two year) |
| PaymentMethod | Customer's payment method |
| InternetService | Internet service type |
| OnlineSecurity | Whether customer has online security |

## ⚙️ Technologies & Libraries

| Category | Technology |
|----------|------------|
| **Language** | Python 3.8+ |
| **Data Processing** | pandas, numpy |
| **Visualization** | matplotlib, seaborn |
| **Machine Learning** | scikit-learn |
| **Model Persistence** | pickle |

## 🧪 Methodology

1. **Data Preprocessing**
   - Handle missing values
   - Encode categorical variables
   - Normalize/standardize features (as needed)

2. **Model Development**
   - Decision Tree (CHAID-inspired approach)
   - Logistic Regression
   - 75-25 train-test split

3. **Evaluation**
   - Accuracy Score
   - ROC-AUC Score
   - Classification Report
   - Confusion Matrix

## 📈 Results

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| CHAID (Decision Tree) | 0.76 | 0.808 |
| Logistic Regression | 0.79 | **0.832** ✅ |

**Winner**: Logistic Regression (higher ROC-AUC score)

## 🚀 Usage

### Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Running the Python Script
```bash
python churn_prediction.py
```

### Custom Implementation
```python
from churn_prediction import CustomerChurnPredictor

predictor = CustomerChurnPredictor()

# Load your data and run analysis
model = predictor.run_complete_analysis("your_data.csv")
```

### Loading Saved Model
```python
import pickle

model = pickle.load(open("churn_model.pkl", "rb"))

# Make predictions
predictions = model.predict(new_data)
```

## 🎯 Key Insights

- Month-to-month contracts have the highest churn rates
- Customers with electronic check payment methods are more likely to churn
- Lower tenure significantly impacts churn probability
- Customers without online security or device protection are at higher risk

## 🔧 Recommendations

1. **Target Month-to-Month Contract Holders**: Implement special retention offers
2. **Improve Payment Experience**: Focus on customers using electronic checks
3. **Early Intervention**: Target customers within first 12 months of tenure
4. **Value-Added Services**: Promote online security and device protection packages

## 📚 References

- Telco Customer Churn Dataset
- Scikit-learn Documentation
- Machine Learning Best Practices

## 🤝 Contributing

This project was developed for academic purposes. Feel free to use and modify the code for your own analysis.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is for educational purposes and can be used freely for research and learning.

```
MIT License

Copyright (c) 2025 Data Science Analysis Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 📬 Contact

Data Science Analysis Team - [your-email@example.com](mailto:your-email@example.com)

Project Link: [https://github.com/your-username/customer-churn-prediction](https://github.com/your-username/customer-churn-prediction)

---

<div align="center">

**Made with ❤️ for Data Science Enthusiasts**

[![forthebadge](https://forthebadge.com/images/badges/made-with-python.svg)](https://forthebadge.com) [![forthebadge](https://forthebadge.com/images/badges/built-with-love.svg)](https://forthebadge.com)

</div>