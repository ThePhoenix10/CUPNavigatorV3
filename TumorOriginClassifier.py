import tensorflow as tf
import pandas as pd
import numpy as np

# Load model
model = tf.keras.models.load_model("final_model.h5")
df = pd.read_csv("MSK-MetTropism.csv")

gene_list = df.columns[1:].tolist()
cancer_types = sorted(df["CANCER_TYPE"].unique().tolist())

def predict_origin(input_str: str) -> str:
    n_genes = len(gene_list)
    input_vector = np.zeros(n_genes)
    mutated = [g.strip().upper() for g in input_str.split(",") if g.strip()]

    for gene in mutated:
        if gene in gene_list:
            input_vector[gene_list.index(gene)] = 1

    input_vector = input_vector.reshape(1, -1)
    pred = model.predict(input_vector)
    predicted = cancer_types[np.argmax(pred)]
    return predicted
