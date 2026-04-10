import numpy as np

def flatten_state(state_dict):
    flat = []

    for key, value in state_dict.items():

        if isinstance(value, list):
            for v in value:
                if isinstance(v, dict):
                    continue  # skip workloads
                flat.append(v)

        elif isinstance(value, (int, float, bool)):
            flat.append(float(value))

    return np.array(flat, dtype=np.float32)