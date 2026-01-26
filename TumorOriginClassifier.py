import tensorflow as tf
import pandas as pd
import numpy as np
import os

try:
    model = tf.keras.models.load_model("final_model.h5", compile=False)
except Exception as e:
    model = None
    model_error = str(e)
else:
    model_error = None

try:
    df = pd.read_csv("MSK-MetTropism.csv")
    gene_list = df.columns[1:].tolist()
    cancer_types = sorted(df["CANCER_TYPE"].unique().tolist())
except Exception as e:
    df = None
    gene_list = []
    cancer_types = []
    data_error = str(e)
else:
    data_error = None


def predict_tumor_origin(genes):
    """
    Predicts tumor origin given a list of mutated genes.
    Returns dict: {predicted_class, confidence, input_genes} or {error: str}
    If no valid genes are detected, returns {no_results: True, input_genes: ...}
    """
    if model is None:
        return {"error": f"Model could not be loaded: {model_error}"}
    if not gene_list or not cancer_types:
        return {"error": f"Gene data not loaded: {data_error}"}

    try:
        if isinstance(genes, str):
            genes = [g.strip().upper() for g in genes.split(",") if g.strip()]
        else:
            genes = [str(g).strip().upper() for g in genes if str(g).strip()]

        n_genes = len(gene_list)
        input_vector = np.zeros(n_genes)

        valid_gene_count = 0

        for gene in genes:
            if gene in gene_list:
                idx = gene_list.index(gene)
                input_vector[idx] = 1
                valid_gene_count += 1

        if valid_gene_count == 0:
            return {
                "no_results": True,
                "input_genes": ", ".join(genes)
            }

        input_vector = input_vector.reshape(1, -1)

        preds = model.predict(input_vector)
        pred_idx = int(np.argmax(preds))
        confidence = float(np.max(preds))
        predicted_class = cancer_types[pred_idx]

        return {
            "predicted_class": predicted_class,
            "confidence": round(confidence, 4),
            "input_genes": ", ".join(genes)
        }

    except Exception as e:
        return {"error": str(e)}
