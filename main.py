from sklearn.ensemble import IsolationForest
import pandas as pd
import pickle

features = [
        'height_above_takeoff(feet)',
        'height_sonar(feet)',
        'speed(mph)', 
        'satellites',
        'gpslevel',
        'voltage(v)'
]

def clean_data(data):
    # remove lines with NULL values
    cleaned_data = data.dropna()
    return cleaned_data

def train_model(data):
    model = IsolationForest()
    model.fit(data[features]) # fill in with data I want to use
    return model

def save_model(model, filename='uav_anomaly_detection.pkl'):
    with open(filename, 'wb') as file:
        pickle.dump(model, file)

train_data = pd.read_csv('MaineRoadRoundTripClean.csv') # add file name here
cleaned_data = clean_data(train_data)
model = train_model(cleaned_data)

predictions = model.predict(cleaned_data[features]) 
scores = model.decision_function(cleaned_data[features]) 

cleaned_data['anomaly'] = predictions
cleaned_data['anomaly_score'] = scores

save_model(model)

# need to do a for loop to do an anomaly detection on a seperate dataset
test_data = pd.read_csv('MaineTestingDataClean.csv')
cleaned_test_data = clean_data(test_data)

prediction = model.predict(cleaned_test_data[features])
score = model.decision_function(cleaned_test_data[features])

cleaned_test_data['anomaly'] = prediction
cleaned_test_data['score'] = score

# print the dataset
anomalies = cleaned_test_data[cleaned_test_data['anomaly'] == -1]

# Check if any anomalies were found
if not anomalies.empty:
    print(f"ATTACK DETECTED! Found {len(anomalies)} anomalous records:")
    # Print the anomalous rows
    print(anomalies)
else:
    print("No anomalies detected. All data appears NORMAL.")