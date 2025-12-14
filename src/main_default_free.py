""""
This file contains the runtime code to solve a default free model using neural networks. 

"""

#########################
# Import libraries
#########################
import os

import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math

import hydra
import time
from omegaconf import DictConfig, OmegaConf
import wandb

from utils.arOne import autoregressiveOne
from utils.agents import RepAgent
import utils.gauss_hermite as GHfuncs
from models.default_free_model import defaultFreeModel
from models.economic_context import EconomicContext
import extension_cpp

@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:

    # --- 0. Setup PyTorch ---
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.autograd.set_detect_anomaly(cfg.train.logging.debug)
    torch.set_float32_matmul_precision('high')
    print(f"Using device: {device}")

    np.random.seed(cfg.train.training.seed)
    torch.manual_seed(cfg.train.training.seed)

    #wb_config = {
    #        "learning_rate": cfg.train.optimizer.lr,
    #        "epochs": cfg.train.training.epochs,
    #    }

    # --- 1. Solve the representative agent problem ---
    print(f"Solving for the representative agent dynamics...")
    sigX = cfg.econ.process.phiE * cfg.econ.process.sigC
    xProcess = autoregressiveOne(sigX, cfg.econ.process.rhoX, 0)
    cProcess = autoregressiveOne(cfg.econ.process.sigC, 1.0, cfg.econ.process.xBar)
    zProcess = autoregressiveOne(cfg.econ.process.sigZ, cfg.econ.process.rhoZ, 0)

    rep_Investor = RepAgent(gamma=cfg.econ.rep.gamma, psi=cfg.econ.rep.psi, beta=cfg.econ.rep.beta)
    rep_Investor.setup(cProcess, xProcess, 1000, np.ones(1000), gh_deg=10)

    start_time = time.time()
    uc_vals, iters = rep_Investor.solve_uc()
    end_time = time.time()

    # print(f"Solver has converged. Time: {end_time - start_time}")   

    # Initialize and setup gauss hermite, the dictionary has to be passed to the model context
    pointsXZ_, weightsXZ_ = GHfuncs.gaussHermiteMultivariate(10, [xProcess, zProcess], np.array([[1, 0], [0, 1]])) 
    pointsBP_, weightsBP_ = GHfuncs.gaussHermiteMultivariate(10, [xProcess, cProcess], np.array([[1, 0], [0, 1]]))

    GHDict = {}
    GHDict['pointsXZ'] = pointsXZ_
    GHDict['weightsXZ'] = weightsXZ_
    GHDict['pointsBP'] = pointsBP_
    GHDict['weightsBP'] = weightsBP_
    GHDict['xMin'] = rep_Investor.x_grid[0]
    GHDict['xMax'] = rep_Investor.x_grid[-1]
    GHDict['ucValues'] = rep_Investor.uc_values
    GHDict['xGrid'] = rep_Investor.x_grid

    # --- 2. Setup model ---
    econ_ctx = EconomicContext(econ_cfg=cfg.econ, gh_dict=GHDict)
    model = defaultFreeModel(econ_context=econ_ctx)

    sim_length = cfg.train.training.simulation_size
    stdX = (sigX / math.sqrt(1 - 0.982 ** 2))

    random_states_uniform = torch.rand(sim_length, cfg.train.training.input_dim - 2)
    random_states_normal = torch.randn(sim_length, 2)
    random_states = torch.cat([random_states_uniform, random_states_normal], dim=1)
    state_scaler = torch.tensor([[cfg.train.state_init.debt, cfg.train.state_init.taxes, stdX, cfg.econ.process.sigZ]])
    state_init = random_states * state_scaler

    model.to(device)
    dataset = torch.utils.data.TensorDataset(state_init, torch.zeros_like(state_init))
    data_loader = torch.utils.data.DataLoader(dataset,
                                              batch_size=cfg.train.training.batch_size,
                                              shuffle=True, pin_memory=True)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.train.optimizer.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=[1000, 3000], gamma=0.1)

    torch.save({
        "epoch": 0,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict()
    }, f"./data/default_free/ckpt_{0}.pth")

    wandb_config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    # --- 3. Train model ---
    with wandb.init(project="municipal_risk_premia", config=wandb_config, mode=cfg.train.logging.wandb) as run:
        
        for i in range(cfg.train.training.epochs):
            running_loss = 0.0

            for batch_X, batch_y in data_loader:
                batch_X = batch_X.to(device)
                loss, residuals = model.get_residuals(batch_X)
                if bool(torch.isnan(loss)):
                    break
                optimizer.zero_grad()
                loss.backward()

                optimizer.step()
                running_loss += loss

            scheduler.step()

            run_loss = running_loss / len(data_loader.dataset)
            run.log({"loss": run_loss})

            if (i % 2 == 0):
                print(f"Step: {i}, loss: {running_loss / len(data_loader.dataset)}")
            
            if (i > 0 and i % 200 == 0 and i < 4100):
                model.eval()

                simulation_start = torch.tensor([cfg.econ.gov.debt_star, cfg.econ.gov.tau_star, 0, 0]).to(device)
                output_tensor = torch.empty((10000, 100, 4)).to(device)
                extension_cpp.ops.monteCarloSimulation(simulation_start, model.state_dict(), output_tensor)
                sample = output_tensor.reshape((10000*100, 4)).to("cpu")
                print()
                sample_idx = torch.randperm(100 * 10000)[:sim_length]
                sample = sample[sample_idx]
                dataset = torch.utils.data.TensorDataset(sample, torch.zeros_like(sample))
                data_loader = torch.utils.data.DataLoader(dataset,
                                                            batch_size=cfg.train.training.batch_size,
                                                            shuffle=True,
                                                            pin_memory=True)
                model.train()

            """
            if (i > 0 and i % 200 == 0 and i < 4100):
                model.eval()

                shocksX = np.random.normal(scale=sigX, size=sim_length)
                shocksZ = np.random.normal(scale=cfg.econ.process.sigZ, size=sim_length)

                states_sim = np.zeros([sim_length, 4])
                states_sim[0, :] = [cfg.econ.gov.debt_star, cfg.econ.gov.tau_star, 0, 0]
                for j in range(sim_length - 1):
                    state_j_np = states_sim[[j], :]

                    state_j_tensor = torch.from_numpy(state_j_np).float().to(device)

                    with torch.no_grad():
                        policy_next_tensor = model(state_j_tensor)

                    policy_next = policy_next_tensor.cpu().numpy()

                    b_j = states_sim[j, 0]
                    tau_j = states_sim[j, 1]
                    x_j = states_sim[j, 2]
                    z_j = states_sim[j, 3]              

                    b_next = policy_next[0, 0]
                    x_next = cfg.econ.process.rhoX * x_j + shocksX[j]
                    z_next = cfg.econ.process.rhoZ * z_j + shocksZ[j]

                    tau_next = (
                        (1 - cfg.econ.gov.rho_tau) * cfg.econ.gov.tau_star + \
                        cfg.econ.gov.rho_tau * tau_j + \
                        cfg.econ.gov.kappa * (b_j - cfg.econ.gov.debt_star) + \
                        cfg.econ.gov.varphi * (z_j)
                    )
                    
                    states_sim[j + 1, :] = np.stack([
                        b_next,
                        tau_next,
                        x_next,
                        z_next,
                    ])

                print(f"Last state: {states_sim[[-1], :]}")
                state_tensor = torch.from_numpy(states_sim).float()
                dataset = torch.utils.data.TensorDataset(state_tensor, torch.zeros_like(state_tensor))
                data_loader = torch.utils.data.DataLoader(dataset,
                                                            batch_size=cfg.train.training.batch_size,
                                                            shuffle=True,
                                                            pin_memory=True)
                model.train()
            """                

            if (i != 0 and i % 500 == 0):
                torch.save({
                    "epoch": i,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict()
                }, f"./data/default_free/ckpt_{i}.pth")
    print(f"Step: {i}, loss: {running_loss / len(data_loader.dataset)}")

    torch.save(model.state_dict(), "./data/default_free/model_new.pth")
    states_sim = sample.detach().clone()
    print(residuals)
    plt.plot(range(len(states_sim[:500, 0])), states_sim[:500, 0])
    plt.xlabel("debt")
    plt.savefig('sample.png')
    plt.close

if __name__ == "__main__":
    wandb.login()
    main()