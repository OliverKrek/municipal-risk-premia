import torch
from omegaconf import DictConfig

class EconomicContext(torch.nn.Module):
    """
    Module that holds all deep economic parametrs of the module.
    """

    def __init__(self, econ_cfg: DictConfig, gh_dict: dict):
        super().__init__()
        # Load the raw parameters
        self._load_section(econ_cfg.rep, prefix="REP")
        self._load_section(econ_cfg.state, prefix="STATE")
        self._load_section(econ_cfg.process)
        self._load_section(econ_cfg.default)
        self._load_section(econ_cfg.gov)
        self._load_section(econ_cfg.costs)
        
        # Register gauss-hermite nodes in the buffer
        for key, value in gh_dict.items():
            name = key.upper()
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))
        
        # Register derived parameters
        self.register_buffer('Y_STAR', torch.tensor(1, dtype=torch.float32))
    
    def _load_section(self, cfg_section, prefix: str | None = None):
        "Helper to itertate over nested dicts in hydra configs"
        for key, value in cfg_section.items():
            if prefix is not None:
                name = f"{prefix}_{key.upper()}"
            else:
                name = key.upper()

            if isinstance(value, (list, tuple)):
                tensor_val = torch.tensor(value, dtype=torch.float32)
            else:
                tensor_val = torch.tensor(float(value), dtype=torch.float32)

            self.register_buffer(name, tensor_val)
    
    def forward(self):
        pass
