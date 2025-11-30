import torch

def regular_grid_interp(query, x_min, x_max, values):
    """
    Differentiable linear interpolation on a regular grid.

    Parameters:
    """
    # --- 1. Step size and constants ---
    n_grid = values.shape[0]
    step = (x_max - x_min) / (n_grid - 1)

    # --- 2. Normalize to index space ---
    pos = (query - x_min) / step
    pos = torch.clamp(pos, 0, n_grid - 1.001)

    # --- 3. Find indices ---
    idx_low = pos.floor().long()
    idx_high = idx_low + 1

    # --- 4. Calculate weights ---
    weight_high = pos - idx_low
    weight_low = 1.0 - weight_high

    # --- 5. Gather values ---
    val_low = values[idx_low]
    val_high = values[idx_high]

    return val_low * weight_low + val_high * weight_high