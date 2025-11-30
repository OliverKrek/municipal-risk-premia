import torch
import torch.nn.functional as F

class TransformActivation(torch.nn.Module):
    """
    A custom activation layer that combines softplus with tanh.

    Attributes:
        max_val (float): upper bound for the tanh function.
        slope (float): slope parameter of the softplus function.
    """
    def __init__(self, max_val: float, slope: float):
        """
        Initialize a TransformActivation layer.

        Parameters:
            max_val (float): upper bound for the tanh function.
            slope (float): slope parameter of the softplus function.
        """
        super().__init__()
        self.register_buffer('slope', torch.tensor(slope))
        self.register_buffer('max_val', torch.tensor(max_val))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Custom implementation of the layer call method.

        Parameters: 
            x (torch.tensor): Tensor object the should be transformed

        Returns: 

        """
        positive_x = F.softplus(x * self.slope)
        return self.max_val * torch.tanh(positive_x / self.max_val)
    
    def extra_repr(self):
        """
        string representation of the layer
        """
        return f'max_val: {self.max_val}, slope: {self.slope}'