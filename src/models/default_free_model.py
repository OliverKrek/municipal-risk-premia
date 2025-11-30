import torch
from models.logistic_activation import TransformActivation
from utils.torch_helpers import regular_grid_interp

class defaultFreeModel(torch.nn.Module):

    def __init__(self, econ_context: torch.nn.Module):
        super().__init__()
        self.ctx = econ_context

        # Use torch.nn.Sequential to keep the two paths (debt, value function) cleanly seperated
        self.debt_stack = torch.nn.Sequential(
            torch.nn.Linear(4, 200),
            #torch.nn.BatchNorm1d(200),
            torch.nn.ReLU(),
            torch.nn.Linear(200, 200),
            #torch.nn.BatchNorm1d(200),
            torch.nn.ReLU(),
            torch.nn.Linear(200,1),
            TransformActivation(1.0, 1)
        )

        self.value_function_stack = torch.nn.Sequential(
            torch.nn.Linear(4, 200),
            #torch.nn.BatchNorm1d(200),
            torch.nn.ReLU(),
            torch.nn.Linear(200, 200),
            #torch.nn.BatchNorm1d(200),
            torch.nn.ReLU(),
            torch.nn.Linear(200,1),
            torch.nn.Softplus()
        )
        
    def forward(self, xi: torch.Tensor) -> torch.Tensor:  
        """
        This function calculates the forward pass of the deep neural network for a given input xi. Approximates the policy function.

        Paramters:
            xi (torch.Tensor): Neural network input
        
        Returns:
            [debt, val] (torch. Tensor): Returns the policy function predictions for debt and the state value function.

        """
        #normalized_input = (xi - self.data_mean) / self.data_volatility
        normalized_input = xi
        val = self.value_function_stack(normalized_input)
        debt = self.debt_stack(normalized_input)
        return torch.cat((debt,val), dim=1)

    @torch.compile()
    def get_residuals(self, x_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        This function calculates the residuals for a given state. The residuals correspond to the Euler Errors.
        
        Parameters:
            x_batch (torch.Tensor): Tensor of dimension (batch_size, state_size) for which to calculate residuals
        
        Returns:
            [loss_value, predictions] (torch.Tensor, torch.Tensor): Tuple of tensors, where the first entry corresponds to the 
                                                                    loss and the second to the predictions from the model
        """

        # Avoids issues in the backward pass when calculating gradients for the pricing kernel components
        def safe_log(x, eps=1e-8):
            return torch.log(torch.clamp(x, min=eps))
        
        # Values are needed later to reshape tensors for the gauss-hermite interpolation
        batch_size = x_batch.shape[0]
        size_gh = len(self.ctx.POINTSXZ[:,0])

        # --- 1. Derivation of time t variables ---
        policy_t = self(x_batch)
        b_t, v_t = policy_t[:, 0], policy_t[:, 1]
        b_t_1, tau_t_1, x_t, z_t = x_batch.unbind(dim=1)

        y_t = torch.exp(z_t)
        tau_t = (1 - self.ctx.RHO_TAU) * self.ctx.TAU_STAR + self.ctx.RHO_TAU * tau_t_1 \
             + self.ctx.KAPPA * (b_t_1 - self.ctx.DEBT_STAR) + self.ctx.VARPHI * (z_t)
        growth_adjustment_factor_t = torch.exp(self.ctx.XBAR + self.ctx.PHI * x_t)
        
        q_t = torch.clamp(self.bond_price_rf(x_t), min=0.0, max=1.0)
        savings_t = q_t * b_t * growth_adjustment_factor_t - b_t_1
        adjustment_costs_debt_t = (self.ctx.LARGEPHI / 2) * torch.pow(b_t * growth_adjustment_factor_t / y_t - self.ctx.DEBT_STAR, 2) * y_t
        derivative_adjustment_costs_debt_t = self.ctx.LARGEPHI  * (b_t * growth_adjustment_factor_t / y_t - self.ctx.DEBT_STAR)
        
        g_t = tau_t * y_t + savings_t - adjustment_costs_debt_t
        g_t = torch.where(g_t < 0, 0.0005 * torch.ones_like(g_t), g_t)

        # --- 2. Set up GH nodes for t+1 ---
        z_1_t = self.ctx.RHOZ * z_t.unsqueeze(1) + self.ctx.POINTSXZ[:, 1]
        epsX_1_t = self.ctx.POINTSXZ[:, 0].unsqueeze(0).repeat(batch_size, 1)
        x_1_t = self.ctx.RHOX * x_t.unsqueeze(1) + epsX_1_t
        tau_t_gh = tau_t.unsqueeze(1).repeat(1, size_gh)
        b_t_gh = b_t.unsqueeze(1).repeat(1,size_gh)       

        state_t = torch.stack([
            b_t_gh.reshape(-1), tau_t_gh.reshape(-1),
            x_1_t.reshape(-1), z_1_t.reshape(-1)
        ], dim=1)

        # --- 3. Derivation of time t+1 variables ---
        policy_1_t = self(state_t)
        b_1_t, v_1_t = policy_1_t.view(batch_size, size_gh, 2).unbind(dim=2)

        EVG_t = torch.sum(torch.pow(v_1_t, 1 - self.ctx.STATE_GAMMA) * self.ctx.WEIGHTSXZ, dim=1)
        
        y_1_t = torch.exp(z_1_t)
        tau_1_t = (1 - self.ctx.RHO_TAU) * self.ctx.TAU_STAR + self.ctx.RHO_TAU * tau_t_gh \
            + self.ctx.KAPPA * (b_t_gh - self.ctx.DEBT_STAR) + self.ctx.VARPHI * (z_1_t)     
        x_1_flat = x_1_t.reshape(-1)

        q_1_t = torch.clamp(self.bond_price_rf(x_1_flat), min=0.0, max=1.0).reshape(batch_size, size_gh)
        growth_adjustment_factor_1_t = torch.exp(self.ctx.XBAR + self.ctx.PHI * x_1_t)
        savings_1_t = growth_adjustment_factor_1_t * q_1_t * b_1_t - b_t_gh
        adjustment_costs_debt_1_t = (self.ctx.LARGEPHI / 2) * torch.pow(b_1_t * growth_adjustment_factor_1_t / y_1_t - self.ctx.DEBT_STAR, 2) * y_1_t

        g_1_t = tau_1_t * y_1_t + savings_1_t - adjustment_costs_debt_1_t
        g_1_t = torch.where(g_1_t < 0, 0.0005 * torch.ones_like(g_1_t), g_1_t)

        EVG_t_pow = torch.pow(EVG_t, 1 / (1 - self.ctx.STATE_GAMMA)).unsqueeze(1)

        # The pricing kernel is first calulated in log-terms to prevent NaN values appearing in the backpropagation
        integrandsEG_log = torch.log(self.ctx.STATE_BETA) - (1 / self.ctx.STATE_PSI) * (safe_log(g_1_t) + safe_log(growth_adjustment_factor_t.unsqueeze(1)) - \
                                                                                        safe_log(g_t.unsqueeze(1))) + (1 / self.ctx.STATE_PSI - self.ctx.STATE_GAMMA) * \
                                                                                        (safe_log(v_1_t) - safe_log(EVG_t_pow))
        integrandsEG = torch.exp(integrandsEG_log)
        EG = torch.sum(integrandsEG * self.ctx.WEIGHTSXZ, dim=1)
        
        PSI_tmp = 1 - 1 / self.ctx.STATE_PSI
        v_implied_tmp = (1 - self.ctx.STATE_BETA) * torch.pow(g_t, PSI_tmp) + self.ctx.STATE_BETA \
            * torch.exp((self.ctx.XBAR + self.ctx.PHI * x_t )* PSI_tmp) * torch.pow(EVG_t, PSI_tmp / (1 - self.ctx.STATE_GAMMA))
        v_implied_t = torch.pow(v_implied_tmp, 1 / PSI_tmp)

        # --- 4. Calculate Euler Errors ---
        EEB_t = (EG + derivative_adjustment_costs_debt_t) / q_t - 1
        EEV_t = v_implied_t / v_t - 1

        errors = torch.stack([EEB_t, EEV_t], dim=1)

        loss_value = torch.nn.functional.mse_loss(errors, torch.zeros_like(errors))
        return loss_value, errors
    
    def bond_price_rf(self, state: torch.Tensor) -> torch.Tensor:
        """
        This function calulates the risk-free bond price for a given state x_t. The method uses the stored states in self.ctx.
        
        Paramters:
            state (torch.Tensor): State (batch_size, 1) for which to calculate the risk free bond price.
        
        Returns:
            bond_price (torch.Tensor): Risk-free bond price (batch_size, 1)
        """
        # --- 1. Unpack parameters ---
        gamma = self.ctx.REP_GAMMA
        psi = self.ctx.REP_PSI
        beta = self.ctx.REP_BETA

        x_bar = self.ctx.XBAR
        rho_x = self.ctx.RHOX
        sig_c = self.ctx.SIGC

        points = self.ctx.POINTSBP
        weights = self.ctx.WEIGHTSBP
        x_min = self.ctx.XMIN
        x_max = self.ctx.XMAX

        # --- 2. Broadcasting setup ---
        state_expanded = state.unsqueeze(1)
        shock_x = points[:, 0].unsqueeze(0)
        shock_c = points[:, 1].unsqueeze(0)
        weights_expanded = weights.unsqueeze(0)

        # --- 3. Future state ---
        x_next = rho_x * state_expanded + shock_x

        # --- 4. Interpolate utility ---
        uc_next = regular_grid_interp(x_next, x_min, x_max, self.ctx.UCVALUES)

        # --- 5. Calculate expected continuation ---
        inner_exp = torch.sum(weights_expanded * torch.pow(uc_next, 1 - gamma), dim=1)
        certainty_equiv = torch.pow(inner_exp, 1.0 / (1.0 - gamma)).unsqueeze(1)

        # --- 6. Calculate pricing kernel ---
        term_a = beta * torch.exp((-1.0 / psi) * (x_bar + state_expanded)) * \
            torch.exp(-gamma * shock_c) * \
            torch.exp((gamma - 1.0 / psi) * 0.5 * (1 - gamma) * (sig_c ** 2))
        
        term_b = torch.pow(uc_next / certainty_equiv, (1.0 / psi) - gamma)

        # --- 7. Integration
        integrand = weights_expanded * term_a * term_b
        bond_price = torch.sum(integrand, dim=1)
        return bond_price
    
    def register_normalization(self, mean: torch.Tensor, volatility: torch.Tensor, replace=False) -> None:
        """
        This function registers and updates the mean and volatility to normalize input variables.

        Parameters:
            mean (torch.Tensor): Mean of the state Tensor
            volatility (torch.Tensor): Volatility of the state Tensor
        """
        if replace:
            self.data_mean.copy_(mean)
            self.data_volatility.copy_(volatility)
        else:
            self.register_buffer('data_mean', mean)
            self.register_buffer('data_volatility', volatility)



