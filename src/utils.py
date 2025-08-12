# src/utils.py
import numpy as np

def sample_with_temperature(preds, temperature=1.0):
    """
    preds: 1D array of probabilities (softmax)
    temperature: float > 0. lower -> more deterministic, higher -> more random
    """
    preds = np.asarray(preds).astype('float64')
    if temperature <= 0:
        temperature = 1e-6
    preds = np.log(preds + 1e-12) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)
