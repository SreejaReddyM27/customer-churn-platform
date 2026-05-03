import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.recommend import recommend_action

model = joblib.load("models/churn_model.pkl")
explainer = joblib.load("models/shap_explainer.pkl")

st.title("Customer Churn Prediction")
st.write("Enter customer details to predict churn likelihood")

# Feature names in order
feature_names = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
    'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 
    'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 
    'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 
    'MonthlyCharges', 'TotalCharges', 'AvgMonthlySpend'
]

# Feature descriptions with correct encoding mappings
feature_descriptions = {
    'gender': 'Gender (0=Female, 1=Male)',
    'SeniorCitizen': 'Senior Citizen (0=No, 1=Yes)',
    'Partner': 'Has Partner (0=No, 1=Yes)', 
    'Dependents': 'Has Dependents (0=No, 1=Yes)',
    'tenure': 'Months with Company',
    'PhoneService': 'Phone Service (0=No, 1=Yes)',
    'MultipleLines': 'Multiple Lines (0=No, 1=No phone service, 2=Yes)',
    'InternetService': 'Internet Service (0=DSL, 1=Fiber optic, 2=No)',
    'OnlineSecurity': 'Online Security (0=No, 1=No internet service, 2=Yes)',
    'OnlineBackup': 'Online Backup (0=No, 1=No internet service, 2=Yes)',
    'DeviceProtection': 'Device Protection (0=No, 1=No internet service, 2=Yes)',
    'TechSupport': 'Tech Support (0=No, 1=No internet service, 2=Yes)',
    'StreamingTV': 'Streaming TV (0=No, 1=No internet service, 2=Yes)',
    'StreamingMovies': 'Streaming Movies (0=No, 1=No internet service, 2=Yes)',
    'Contract': 'Contract Type (0=Month-to-month, 1=One year, 2=Two year)',
    'PaperlessBilling': 'Paperless Billing (0=No, 1=Yes)',
    'PaymentMethod': 'Payment Method (0=Bank transfer, 1=Credit card, 2=Electronic check, 3=Mailed check)',
    'MonthlyCharges': 'Monthly Charges ($)',
    'TotalCharges': 'Total Charges ($)',
    'AvgMonthlySpend': 'Avg Monthly Spend ($)'
}

features = []

# Categorical features with checkboxes/selectboxes
categorical_features = {
    'gender': ['Female', 'Male'],
    'SeniorCitizen': ['No', 'Yes'],
    'Partner': ['No', 'Yes'],
    'Dependents': ['No', 'Yes'],
    'PhoneService': ['No', 'Yes'],
    'MultipleLines': ['No', 'No phone service', 'Yes'],
    'InternetService': ['DSL', 'Fiber optic', 'No'],
    'OnlineSecurity': ['No', 'No internet service', 'Yes'],
    'OnlineBackup': ['No', 'No internet service', 'Yes'],
    'DeviceProtection': ['No', 'No internet service', 'Yes'],
    'TechSupport': ['No', 'No internet service', 'Yes'],
    'StreamingTV': ['No', 'No internet service', 'Yes'],
    'StreamingMovies': ['No', 'No internet service', 'Yes'],
    'Contract': ['Month-to-month', 'One year', 'Two year'],
    'PaperlessBilling': ['No', 'Yes'],
    'PaymentMethod': ['Bank transfer (automatic)', 'Credit card (automatic)', 'Electronic check', 'Mailed check']
}

# Numerical features with text input
numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges']

st.write("### Customer Information")
col1, col2 = st.columns(2)

with col1:
    st.write("**Demographics**")
    for feature in ['gender', 'SeniorCitizen', 'Partner', 'Dependents']:
        options = categorical_features[feature]
        selected = st.selectbox(f"{feature_descriptions[feature]}", options, key=feature)
        # Convert to encoded value
        if feature == 'gender':
            encoded_val = 0 if selected == 'Female' else 1
        elif feature in ['SeniorCitizen', 'Partner', 'Dependents']:
            encoded_val = 0 if selected == 'No' else 1
        features.append(encoded_val)
    
    st.write("**Services**")
    for feature in ['PhoneService', 'MultipleLines', 'InternetService']:
        options = categorical_features[feature]
        selected = st.selectbox(f"{feature_descriptions[feature]}", options, key=feature)
        # Convert to encoded value
        if feature == 'PhoneService':
            encoded_val = 0 if selected == 'No' else 1
        elif feature == 'MultipleLines':
            if selected == 'No':
                encoded_val = 0
            elif selected == 'No phone service':
                encoded_val = 1
            else:
                encoded_val = 2
        elif feature == 'InternetService':
            if selected == 'DSL':
                encoded_val = 0
            elif selected == 'Fiber optic':
                encoded_val = 1
            else:
                encoded_val = 2
        features.append(encoded_val)

with col2:
    st.write("**Additional Services**")
    for feature in ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']:
        options = categorical_features[feature]
        selected = st.selectbox(f"{feature_descriptions[feature]}", options, key=feature)
        # Convert to encoded value
        if selected == 'No':
            encoded_val = 0
        elif selected == 'No internet service':
            encoded_val = 1
        else:
            encoded_val = 2
        features.append(encoded_val)
    
    st.write("**Billing & Contract**")
    for feature in ['Contract', 'PaperlessBilling', 'PaymentMethod']:
        options = categorical_features[feature]
        selected = st.selectbox(f"{feature_descriptions[feature]}", options, key=feature)
        # Convert to encoded value
        if feature == 'Contract':
            if selected == 'Month-to-month':
                encoded_val = 0
            elif selected == 'One year':
                encoded_val = 1
            else:
                encoded_val = 2
        elif feature == 'PaperlessBilling':
            encoded_val = 0 if selected == 'No' else 1
        elif feature == 'PaymentMethod':
            if selected == 'Bank transfer (automatic)':
                encoded_val = 0
            elif selected == 'Credit card (automatic)':
                encoded_val = 1
            elif selected == 'Electronic check':
                encoded_val = 2
            else:
                encoded_val = 3
        features.append(encoded_val)

st.write("### Financial Information")
col3, col4 = st.columns(2)

with col3:
    tenure_val = st.text_input("Months with Company", value="1", key="tenure")
    monthly_val = st.text_input("Monthly Charges ($)", value="29.85", key="MonthlyCharges")
    try:
        features.append(float(tenure_val))
        features.append(float(monthly_val))
    except ValueError:
        st.error("Please enter valid numbers for tenure and monthly charges")
        features.append(1.0)  # default
        features.append(29.85)  # default

with col4:
    total_val = st.text_input("Total Charges ($)", value="29.85", key="TotalCharges")
    try:
        total_charges = float(total_val)
        features.append(total_charges)
        # Calculate AvgMonthlySpend
        tenure_val_float = float(tenure_val) if tenure_val.replace('.', '').isdigit() else 1.0
        avg_monthly = total_charges / (tenure_val_float + 1)
        features.append(avg_monthly)
        st.info(f"Avg Monthly Spend: ${avg_monthly:.2f}")
    except ValueError:
        st.error("Please enter valid number for total charges")
        features.append(29.85)  # default
        features.append(14.93)  # default

if st.button("Predict Churn"):
    arr = np.array(features).reshape(1, -1)
    pred = model.predict(arr)[0]
    prob = model.predict_proba(arr)[0][1]

    # Display results with better formatting
    st.subheader("Prediction Results")
    
    if pred == 1:
        st.error(f"**Customer will CHURN**")
        st.warning(f"Churn Probability: {prob:.2%}")
    else:
        st.success(f"**Customer will NOT CHURN**")
        st.info(f"Churn Probability: {prob:.2%}")
    
    # Show confidence
    confidence = "High" if prob > 0.7 else "Medium" if prob > 0.4 else "Low"
    st.write(f"Prediction Confidence: {confidence}")
    
    # SHAP Explanations
    st.subheader("Why This Prediction?")
    
    # Create DataFrame for SHAP
    feature_df = pd.DataFrame([features], columns=feature_names)
    
    # Calculate SHAP values
    shap_values = explainer.shap_values(feature_df)
    
    # Handle SHAP values with shape (1, 20, 2) - extract positive class (index 1)
    if len(shap_values.shape) == 3:
        # Shape is (samples, features, classes)
        shap_values_row = shap_values[0, :, 1]  # Take first sample, all features, positive class
    elif isinstance(shap_values, list) and len(shap_values) == 2:
        # List of two arrays for binary classification
        shap_values_row = shap_values[1][0]  # Positive class, first sample
    else:
        # Handle other cases
        shap_values_row = shap_values.flatten()[:len(features)]  # Take first N values
    
    # Ensure we have exactly 20 values
    if len(shap_values_row) != len(features):
        shap_values_row = shap_values_row[:len(features)]
    
    # Create SHAP explanation DataFrame
    shap_df = pd.DataFrame({
        'Feature': feature_names,
        'SHAP Value': shap_values_row,
        'Feature Value': features
    })
    
    # Sort by absolute SHAP value
    shap_df['Absolute SHAP'] = abs(shap_df['SHAP Value'])
    shap_df_sorted = shap_df.sort_values('Absolute SHAP', ascending=False).head(10)
    
    # Show top contributing factors
    st.write("**Top Factors Influencing This Prediction:**")
    
    for _, row in shap_df_sorted.iterrows():
        feature = row['Feature']
        shap_val = row['SHAP Value']
        value = row['Feature Value']
        
        # Determine impact direction and color
        if shap_val > 0:
            impact = "Increases Churn Risk"
            emoji = "red"
        else:
            impact = "Decreases Churn Risk"
            emoji = "green"
        
        # Get feature description
        desc = feature_descriptions.get(feature, feature)
        
        st.markdown(f":{emoji}[**{desc}**]: {impact} (SHAP: {shap_val:+.3f}, Value: {value})")
    
    # Create SHAP plot
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ['red' if x > 0 else 'green' for x in shap_df_sorted['SHAP Value']]
    bars = ax.barh(range(len(shap_df_sorted)), shap_df_sorted['SHAP Value'], color=colors)
    ax.set_yticks(range(len(shap_df_sorted)))
    ax.set_yticklabels([f"{feature_descriptions.get(row['Feature'], row['Feature'])}" 
                       for _, row in shap_df_sorted.iterrows()])
    ax.set_xlabel('SHAP Value (Impact on Churn)')
    ax.set_title('Feature Impact on Churn Prediction')
    ax.axvline(x=0, color='black', linestyle='-', alpha=0.3)
    ax.grid(True, alpha=0.3)
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, shap_df_sorted['SHAP Value'])):
        ax.text(val + (0.01 if val > 0 else -0.01), i, f'{val:+.3f}', 
                ha='left' if val > 0 else 'right', va='center')
    
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
    
    # Actionable Recommendations
    st.subheader("Actionable Recommendations")
    
    # Get recommendation based on customer data
    customer_data = dict(zip(feature_names, features))
    recommendation = recommend_action(customer_data)
    
    st.info(f"**Primary Recommendation**: {recommendation}")
    
    # Specific recommendations based on high-risk factors
    st.write("**Targeted Improvements Based on Risk Factors:**")
    
    # Analyze top risk factors and provide specific recommendations
    high_risk_factors = shap_df_sorted[shap_df_sorted['SHAP Value'] > 0].head(5)
    
    if len(high_risk_factors) > 0:
        for _, row in high_risk_factors.iterrows():
            feature = row['Feature']
            value = row['Feature Value']
            
            if feature == 'Contract' and value == 0:  # Month-to-month
                st.warning("**Contract**: Offer 6-12 month contract with 10-15% discount")
            elif feature == 'tenure' and value < 12:  # New customer
                st.warning("**Tenure**: Provide onboarding support and first 3 months discount")
            elif feature == 'MonthlyCharges' and value > 80:  # High charges
                st.warning("**Monthly Charges**: Review pricing, offer bundle discounts")
            elif feature == 'InternetService' and value == 1:  # Fiber optic
                st.warning("**Internet Service**: Ensure quality, offer tech support package")
            elif feature == 'TechSupport' and value == 0:  # No tech support
                st.warning("**Tech Support**: Offer free 30-day tech support trial")
            elif feature == 'OnlineSecurity' and value == 0:  # No security
                st.warning("**Online Security**: Provide free security tools and training")
            elif feature == 'PaymentMethod' and value == 2:  # Electronic check
                st.warning("**Payment Method**: Promote auto-pay with small discount")
    else:
        st.success("No major risk factors detected. Customer appears stable!")
    
    # Probability explanation
    st.subheader("Understanding the Probability")
    
    if prob < 0.3:
        st.success(f"**Low Risk ({prob:.1%})**: Customer shows strong loyalty indicators")
    elif prob < 0.6:
        st.warning(f"**Medium Risk ({prob:.1%})**: Monitor customer closely, consider preventive measures")
    else:
        st.error(f"**High Risk ({prob:.1%})**: Immediate action required to prevent churn")
    
    # Business impact
    st.subheader("Business Impact")
    
    estimated_monthly_revenue = customer_data.get('MonthlyCharges', 0) * 12  # Annual
    if pred == 1:
        potential_loss = estimated_monthly_revenue
        st.error(f"**Potential Annual Revenue Loss**: ${potential_loss:.2f}")
        st.info("Investment in retention: Target 20-30% of potential loss for retention efforts")
    else:
        st.success(f"**Customer Value**: ${estimated_monthly_revenue:.2f} annually")
        st.info("Continue engagement to maintain customer satisfaction")
