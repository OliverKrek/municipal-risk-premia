import torch


def simstep(state_init: torch.Tensor, params: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.ops.extension_cpp.simstep(state_init, params)

def simstep_paths(state_init: torch.Tensor, params: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.ops.extension_cpp.simstep_paths(state_init, params)

def simstep_ptr(state_init: torch.Tensor, params: dict[str, torch.Tensor], out: torch.Tensor) -> None:
    torch.ops.extension_cpp.simstep_ptr(state_init, params, out)

def monteCarloSimulation(state_init: torch.Tensor, params: dict[str, torch.Tensor], out: torch.Tensor) -> None:
    torch.ops.extension_cpp.monteCarloSimulation(state_init, params, out)