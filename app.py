# # Step 1: Import libraries
# import streamlit as st
# import pandas as pd
# import numpy as np
# import torch
# from pytorch_tabnet.tab_model import TabNetClassifier
# from sklearn.preprocessing import StandardScaler
# import joblib

# # Step 2: Load trained TabNet model
# tabnet_model = TabNetClassifier()
# tabnet_model.load_model("tabnet_pcos_model.zip")  # Make sure this file is in same folder

# # Step 3: Streamlit title
# st.title("Prediction Dashboard")
# st.markdown("Predict whether a user may have PCOS based on 10 pre-doctor parameters.")

# # Step 4: Sidebar: User Input OR CSV Upload
# st.sidebar.header("User Input Options")
# input_method = st.sidebar.radio("Select Input Method:", ["Manual Input", "Upload CSV"])

# # Initialize DataFrame for prediction
# input_df = pd.DataFrame()

# # ------------------ MANUAL INPUT ------------------
# if input_method == "Manual Input":
#     st.sidebar.subheader("Enter Your Details:")
    
#     age = st.sidebar.number_input("Age (yrs)", min_value=10, max_value=60, value=25)
#     weight = st.sidebar.number_input("Weight (Kg)", min_value=30, max_value=150, value=60)
#     height = st.sidebar.number_input("Height (Cm)", min_value=100, max_value=220, value=160)
#     bmi = st.sidebar.number_input("BMI", min_value=15.0, max_value=50.0, value=23.0)
    
#     cycle = st.sidebar.radio("Cycle Regularity", ["Regular", "Irregular"])
#     cycle_length = st.sidebar.number_input("Cycle length (days)", min_value=15, max_value=50, value=28)
    
#     weight_gain = st.sidebar.radio("Weight gain?", ["Yes", "No"])
#     hair_loss = st.sidebar.radio("Hair loss?", ["Yes", "No"])
#     pimples = st.sidebar.radio("Pimples?", ["Yes", "No"])
#     exercise = st.sidebar.radio("Regular Exercise?", ["Yes", "No"])
    
#     # Convert Y/N and R/I to 0/1
#     cycle = 1 if cycle=="Regular" else 0
#     weight_gain = 1 if weight_gain=="Yes" else 0
#     hair_loss = 1 if hair_loss=="Yes" else 0
#     pimples = 1 if pimples=="Yes" else 0
#     exercise = 1 if exercise=="Yes" else 0
    
#     input_df = pd.DataFrame({
#         "Age (yrs)":[age],
#         "Weight (Kg)":[weight],
#         "Height(Cm)":[height],
#         "BMI":[bmi],
#         "Cycle(R/I)":[cycle],
#         "Cycle length(days)":[cycle_length],
#         "Weight gain(Y/N)":[weight_gain],
#         "Hair loss(Y/N)":[hair_loss],
#         "Pimples(Y/N)":[pimples],
#         "Reg.Exercise(Y/N)":[exercise]
#     })

# # ------------------ CSV UPLOAD ------------------
# else:
#     uploaded_file = st.file_uploader("Upload CSV with 10 features", type=["csv"])
#     if uploaded_file:
#         input_df = pd.read_csv(uploaded_file)
#         st.write("Uploaded CSV Preview:", input_df.head())

# # Step 5: Predict Button
# if st.button("Predict PCOS"):
#     if input_df.empty:
#         st.warning("Please provide input data!")
#     else:
#         # Scale numeric features same as training
#         # numeric_cols = ['Age (yrs)', 'Weight (Kg)', 'Height(Cm)', 'BMI', 'Cycle length(days)']
#         # scaler = StandardScaler()
#         # input_df[numeric_cols] = scaler.fit_transform(input_df[numeric_cols])  # For simplicity, fit here
        
       

#         # Load the scaler used during training
#         scaler = joblib.load("scaler.pkl")

#         # Scale numeric features using the same scaler
#         numeric_cols = ['Age (yrs)', 'Weight (Kg)', 'Height(Cm)', 'BMI', 'Cycle length(days)']
#         input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])
#         # Predict
#         preds = tabnet_model.predict(input_df.values)
#         preds_proba = tabnet_model.predict_proba(input_df.values)
        
#         # # Display results
#         # for i in range(len(preds)):
#         #     st.subheader(f"Prediction for Sample {i+1}:")
#         #     result = "PCOS Positive" if preds[i]==1 else "PCOS Negative"
#         #     probability = preds_proba[i][1]*100 if preds[i]==1 else preds_proba[i][0]*100
#         #     st.write(f"**Result:** {result}")
#         #     st.write(f"**Probability:** {probability:.2f}%")
#         preds_proba = tabnet_model.predict_proba(input_df.values)
#         # threshold = st.sidebar.slider("Prediction Threshold", 0.3, 0.7, 0.5, 0.01)

#         # preds = (preds_proba[:,1] >= threshold).astype(int)

#         for i in range(len(preds)):
#             result = "PCOS Positive" if preds[i]==1 else "PCOS Negative"
#             probability = preds_proba[i][1]*100
#             st.write(f"Prediction: {result} | Probability: {probability:.2f}%")
            
#         # Optional: save history
#         save_history = st.checkbox("Save prediction history")
#         if save_history:
#             input_df['Prediction'] = preds
#             input_df.to_csv("pcos_prediction_history.csv", mode='a', index=False, header=False)
#             st.success("Prediction history saved!")



# Step 1: Import libraries
import streamlit as st
import pandas as pd
import numpy as np
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.preprocessing import StandardScaler
import joblib

# Step 2: Load trained TabNet model
tabnet_model = TabNetClassifier()
tabnet_model.load_model("tabnet_pcos_model.zip")  # Ensure this file is in the same folder

# Step 3: Streamlit title
st.title("PCOS Prediction Dashboard")
st.markdown("Predict whether a user may have PCOS based on 10 pre-doctor parameters.")

# Step 4: Sidebar: Manual User Input
st.sidebar.header("Enter Your Details:")

age = st.sidebar.number_input("Age (yrs)", min_value=10, max_value=60, value=25)
weight = st.sidebar.number_input("Weight (Kg)", min_value=30, max_value=150, value=60)
height = st.sidebar.number_input("Height (Cm)", min_value=100, max_value=220, value=160)
bmi = st.sidebar.number_input("BMI", min_value=15.0, max_value=50.0, value=23.0)

cycle = st.sidebar.radio("Cycle Regularity", ["Regular", "Irregular"])
cycle_length = st.sidebar.number_input("Cycle length (days)", min_value=15, max_value=50, value=28)

weight_gain = st.sidebar.radio("Weight gain?", ["Yes", "No"])
hair_loss = st.sidebar.radio("Hair loss?", ["Yes", "No"])
pimples = st.sidebar.radio("Pimples?", ["Yes", "No"])
exercise = st.sidebar.radio("Regular Exercise?", ["Yes", "No"])

# Convert categorical inputs to numeric
cycle = 1 if cycle == "Regular" else 0
weight_gain = 1 if weight_gain == "Yes" else 0
hair_loss = 1 if hair_loss == "Yes" else 0
pimples = 1 if pimples == "Yes" else 0
exercise = 1 if exercise == "Yes" else 0

# Create input DataFrame
input_df = pd.DataFrame({
    "Age (yrs)": [age],
    "Weight (Kg)": [weight],
    "Height(Cm)": [height],
    "BMI": [bmi],
    "Cycle(R/I)": [cycle],
    "Cycle length(days)": [cycle_length],
    "Weight gain(Y/N)": [weight_gain],
    "Hair loss(Y/N)": [hair_loss],
    "Pimples(Y/N)": [pimples],
    "Reg.Exercise(Y/N)": [exercise]
})

# Step 5: Predict Button
if st.button("Predict PCOS"):
    if input_df.empty:
        st.warning("Please provide input data!")
    else:
        # Load the scaler used during training
        scaler = joblib.load("scaler.pkl")

        # Scale numeric features
        numeric_cols = ['Age (yrs)', 'Weight (Kg)', 'Height(Cm)', 'BMI', 'Cycle length(days)']
        input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])

        # Predict
        preds = tabnet_model.predict(input_df.values)
        preds_proba = tabnet_model.predict_proba(input_df.values)
        # for i in range(len(preds)):
        #     result = "PCOS Positive" if preds[i] == 1 else "PCOS Negative"
            
        #     # Use probability of PCOS class
        #     probability = preds_proba[i][1] * 100  # PCOS risk %
            
        #     # Cap max at 95% and min at 5% for user-friendly display
        #     probability = min(max(probability, 5), 95)
            
        #     st.subheader(f"Prediction: {result}")
        #     st.write(f"Probability (Risk of PCOS): {probability:.2f}%")
        # Display results
        for i in range(len(preds)):
            result = "PCOS Positive" if preds[i] == 1 else "PCOS Negative"
            probability = preds_proba[i][1] * 100
            st.subheader(f"Prediction: {result}")
            st.write(f"Probability: {probability:.2f}%")

        # Optional: save history
        # save_history = st.checkbox("Save prediction history")
        # if save_history:
        #     input_df['Prediction'] = preds
        #     input_df.to_csv("pcos_prediction_history.csv", mode='a', index=False, header=False)
        #     st.success("Prediction history saved!")