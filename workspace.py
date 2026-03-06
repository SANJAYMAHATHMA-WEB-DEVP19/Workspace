# ================================
# 1. Import Libraries
# ================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ================================
# 2. Load CSV Files
# ================================

students = pd.read_csv("students.csv")
attendance = pd.read_csv("attendance.csv")
performance = pd.read_csv("performance.csv")
homework = pd.read_csv("homework.csv")
communication = pd.read_csv("teacher_parent_communication.csv")

# ================================
# 3. Clean Attendance Data
# ================================

attendance["Attendance_Status"] = attendance["Attendance_Status"].str.strip().str.lower()

attendance["Present"] = attendance["Attendance_Status"].apply(
    lambda x: 1 if x == "present" else 0
)

attendance_rate = attendance.groupby("Student_ID")["Present"].mean().reset_index()
attendance_rate.rename(columns={"Present": "Attendance_Rate"}, inplace=True)

# ================================
# 4. Process Performance Data
# ================================

performance_avg = performance.groupby("Student_ID").agg({
    "Exam_Score":"mean",
    "Homework_Completion_%":"mean"
}).reset_index()

# ================================
# 5. Process Homework Data
# ================================

homework["Submitted"] = homework["Status"].apply(
    lambda x: 1 if str(x).lower() == "submitted" else 0
)

homework_rate = homework.groupby("Student_ID")["Submitted"].mean().reset_index()
homework_rate.rename(columns={"Submitted":"Homework_Submission_Rate"}, inplace=True)

# ================================
# 6. Communication Frequency
# ================================

communication_count = communication.groupby("Student_ID").size().reset_index(name="Communication_Count")

# ================================
# 7. Merge All Data
# ================================

data = performance_avg.merge(attendance_rate, on="Student_ID", how="left")
data = data.merge(homework_rate, on="Student_ID", how="left")
data = data.merge(communication_count, on="Student_ID", how="left")

data.fillna(0, inplace=True)

# ================================
# 8. Create Target Variable
# ================================

def performance_level(score):
    if score >= 80:
        return 2   # High
    elif score >= 50:
        return 1   # Medium
    else:
        return 0   # Low

data["Performance_Level"] = data["Exam_Score"].apply(performance_level)

# ================================
# 9. Select Features
# ================================

features = data[[
    "Exam_Score",
    "Homework_Completion_%",
    "Attendance_Rate",
    "Homework_Submission_Rate",
    "Communication_Count"
]]

target = data["Performance_Level"]

# ================================
# 10. Train Test Split
# ================================

X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42
)

# ================================
# 11. Train Model
# ================================

model = RandomForestClassifier(n_estimators=100)

model.fit(X_train, y_train)

# ================================
# 12. Predict
# ================================

predictions = model.predict(X_test)

# ================================
# 13. Model Accuracy
# ================================

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

print("\nClassification Report\n")
print(classification_report(y_test, predictions))

# ================================
# 14. Test With New Data
# ================================

sample_student = [[85, 90, 0.95, 0.8, 5]]

result = model.predict(sample_student)

levels = ["Low Performance", "Medium Performance", "High Performance"]

print("\nPredicted Student Level:", levels[result[0]])
