import tkinter as tk
from tkinter import ttk
import json
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
from Perceptron_Training import MLP, train
from Test_Accuracy import evaluate
# Load attributes from JSON file
with open("data/attributes.json", "r") as f:
    attributes = json.load(f)

# Load trained model
model_path = "models/mushroom_classifier.pth"
f = open("data/size.txt", "r")
model = MLP(int(f.read()))  # Ensure input_size matches model requirements
model.load_state_dict(torch.load(model_path))
model.eval()

def classify():
    inputs = []
    for key, combo in combos.items():
        value = combo.get()
        inputs.append(value)
    
    # Preprocess inputs (use corresponding DataProcessor logic)
    encoder = OneHotEncoder(sparse_output=False)
    encoded = encoder.fit_transform(inputs)

    # Standardize the features
    scaler = StandardScaler()
    processed_input = scaler.fit_transform(encoded)
    
    # Make prediction
    with torch.no_grad():
        input_tensor = torch.tensor([processed_input], dtype=torch.float32)
        output = model(input_tensor)
        probability = output.item()

    probability_label.config(text=f"Probability: {probability:.2%}")

# Create the main application window
root = tk.Tk()
root.title("Mushroom Classifier")
combos = {}

attributes_frame = tk.Frame(root)
attributes_frame.pack(padx=10, pady=10)

for i, (key, values) in enumerate(attributes.items()):
    label = tk.Label(attributes_frame, text=key.replace("_", " ").capitalize() + ":")
    label.grid(row=i, column=0, sticky="w", padx=5, pady=2)
    
    combo = ttk.Combobox(attributes_frame, values=list(values.values()))
    combo.grid(row=i, column=1, padx=5, pady=2)
    combo.set(list(values.values())[0])
    combos[key] = combo

bottom_frame = tk.Frame(root)
bottom_frame.pack(padx=10, pady=10)

probability_label = tk.Label(bottom_frame, text="Probability: Unknown", font=("Arial", 12, "bold"))
probability_label.grid(row=0, column=0, columnspan=2, pady=(0, 10))

classify_button = tk.Button(bottom_frame, text="Classify", command=classify)
classify_button.grid(row=1, column=0, padx=10, pady=5)

train_button = tk.Button(bottom_frame, text="Train", command=train)
train_button.grid(row=1, column=1, padx=10, pady=5)

eval_button = tk.Button(bottom_frame, text="evaluate", command=evaluate)
eval_button.grid(row=1, column=2, padx=10, pady=5)

exit_button = tk.Button(bottom_frame, text="Exit", command=root.quit)
exit_button.grid(row=1, column=3, padx=10, pady=5)

root.mainloop()
