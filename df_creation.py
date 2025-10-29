import os
import pickle
import pandas as pd

directory_path = "/Users/claudiosaponaro/Projects/networkingProject/toy_dataset"   # merged directory

# Create an empty dictionary to store the loaded objects from a pkl format
loaded_objects = {}

# Loop through each file in the directory and store it in a dictionary
for filename in os.listdir(directory_path):
    if filename.endswith(".pkl"):
        file_path = os.path.join(directory_path, filename)
        with open(file_path, "rb") as file:
            # Load the pickle object
            loaded_objects[filename] = pickle.load(file)

rows = []
# After building rows, include simulation ID:
for sim in loaded_objects.keys():
    for i in range(len(loaded_objects[sim]['arrival_times'])):
        row = {
            "simulation_id": sim,  # new identifier column
            "arrival_rate": loaded_objects[sim]['arrival_rate'],
            "arrival_time": loaded_objects[sim]['arrival_times'][i],
            "queue_delay": loaded_objects[sim]['queue_delays'][i]
        }
        rows.append(row)
df = pd.DataFrame(rows)
df.to_csv("merged_queue_simulations_toy.csv", index=False)

num_uniques = df['simulation_id'].nunique()
print("Numero di elementi unici in 'csv':", num_uniques)






