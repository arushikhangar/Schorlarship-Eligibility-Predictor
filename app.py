import joblib
import pandas as pd
import streamlit as st

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')
columns = joblib.load('columns.pkl')

st.set_page_config(
    page_title = 'Scholarship Eligibilty Predictor',
    layout = 'centered'
)

st.title('Scholarship Eligibilty Predictor')
st.write('Enter student details below to predict Scholarship Eligibilty')

#Age,Gender,Family_Income,Study_Hours_per_Day,Attendance_Rate,Assignment_Delay_Days,Assignment_Delay_Days,Scholarship,CGPA,Semester
#17.5,Male,25000,2.94,75,1,No,0,1.72,Year 2
age = st.number_input(
    'Age',
    min_value = 15,
    max_value = 35,
    value = 17
)

gender = st.selectbox(
    'Gender',
    [ 'Male', 'Female']
)

income = st.number_input(
    'Family_Income',
    min_value = 20000,
    max_value = 200000,
    value = 25000
)

studyhours = st.number_input(
    'Study_Hours_per_Day',
    min_value = 0,
    max_value = 10,
    value = 3
)

attendancerate = st.number_input(
    'Attendance_Rate',
    min_value = 50,
    max_value = 100,
    value = 75
)

delaydays = st.number_input(
    'Assignment_Delay_Days',
    min_value = 0,
    max_value = 10,
    value = 1
)

job = st.selectbox(
    'Part_Time_Job',
    ['No', 'Yes']
)

cgpa = st.number_input(
    'CGPA',
    min_value = 0,
    max_value = 4,
    value = 2
)

semester = st.selectbox(
    'Semester',
    ['Year 1', 'Year 2', 'Year 3', 'Year 4']
)

if st.button('Predict'):
    input_data = pd.DataFrame({
        'Age' : [age],
        'Gender' : [gender],
        'Family_Income' : [income],
        'Study_Hours_per_Day' : [studyhours],
        'Attendance_Rate' : [attendancerate],
        'Assignment_Delay_Days' : [delaydays],
        'Part_Time_Job' : [job],
        'CGPA' : [cgpa],
        'Semester' : [semester]
    })

    input_data = pd.get_dummies(input_data)
    input_data = input_data.reindex(columns=columns, fill_value=0)

    numeric_col = ["Age",	"Family_Income",	"Study_Hours_per_Day",	"Attendance_Rate",	"Assignment_Delay_Days",	"CGPA"]
    input_data[numeric_col] = scaler.transform(input_data[numeric_col])

    prediction = model.predict(input_data)
    if prediction[0] == 1:
        st.success("Scholarship Eligibility: Yes")
    else:
        st.error("Scholarship Eligibility: No")