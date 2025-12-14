#include <torch/library.h>
#include <torch/extension.h>
#include <ATen/Operators.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <ATen/core/TensorAccessor.h>
#include <ATen/cuda/CUDAContext.h>

namespace extension_cpp {

__global__ void monte_carlo_step(
    at::PackedTensorAccessor<float, 3, at::RestrictPtrTraits, int32_t> out,
    const at::PackedTensorAccessor<float, 3, at::RestrictPtrTraits, int32_t> random_accessor,
    const at::PackedTensorAccessor<float, 2, at::RestrictPtrTraits, int32_t> period_state_accessor,
    const int step,
    const float rho_x,
    const float sig_c,
    const float phie,
    const float rho_z,
    const float sig_z,
    const float rho_tau,
    const float kappa,
    const float debt_star,
    const float varphi,
    const float tauTarget)
    {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // ranges from 0 to 99
    float b_j = out[step - 1][idx][0];
    float tau_j = out[step - 1][idx][1];

    float x_next = rho_x * out[step - 1][idx][2] + sig_c * phie * random_accessor[step][idx][0];
    float z_next = rho_z * out[step - 1][idx][3] + sig_z * random_accessor[step][idx][1];
    float tau_next = tauTarget + rho_tau * tau_j + kappa * (b_j - 0.12) +  varphi * out[step - 1][idx][3];

    // Write values to the pointer
    out[step][idx][0] = period_state_accessor[idx][0];
    out[step][idx][1] = tau_next;
    out[step][idx][2] = x_next;
    out[step][idx][3] = z_next;
}

struct TransformActivationImpl : torch::nn::Module {
    TransformActivationImpl(double max, double slope) {
        _max = register_buffer("_max", torch::tensor(max, torch::kFloat32));
        _slope = register_buffer("_slope", torch::tensor(slope, torch::kFloat32));
    }
    torch::Tensor forward(torch::Tensor input) {
        torch::Tensor positive_x = torch::nn::functional::softplus(_slope * input);
        return _max * torch::tanh(positive_x / _max);
    }
    torch::Tensor _max, _slope;
};

TORCH_MODULE(TransformActivation);

struct DebtModuleImpl : torch::nn::Module {
    torch::nn::Linear hidden1{nullptr}, hidden2{nullptr}, hidden3{nullptr};
    TransformActivation output{nullptr};

    DebtModuleImpl(){
        hidden1 = register_module("hidden1", torch::nn::Linear(4, 200));
        hidden2 = register_module("hidden2",torch::nn::Linear(200, 200));
        hidden3 = register_module("hidden3", torch::nn::Linear(200, 1));
        output = register_module("output", TransformActivation(1.0 , 1));
    };

    torch::Tensor forward(const torch::Tensor& state){
        auto h = torch::relu(hidden1->forward(state));
        h = torch::relu(hidden2->forward(h));
        h = hidden3->forward(h);
        return output->forward(h);
    };
};

TORCH_MODULE(DebtModule);

void monteCarloSimulation(const at::Tensor& state_init, const c10::Dict<std::string, torch::Tensor>& params, torch::Tensor& out){
    // Check if all the tensors are on the GPU
    TORCH_INTERNAL_ASSERT(state_init.device().type() == at::DeviceType::CUDA);
    TORCH_INTERNAL_ASSERT(out.device().type() == at::DeviceType::CUDA);

    torch::Device device(torch::kCPU);

    if (torch::cuda::is_available()){
        device = torch::Device(torch::kCUDA);
    }
    
    // Pre-fetch constants for quick access
    const float rho_x = params.at("ctx.RHOX").item<float>();
    const float sig_c = params.at("ctx.SIGC").item<float>();
    const float phie = params.at("ctx.PHIE").item<float>();
    const float rho_z = params.at("ctx.RHOZ").item<float>();
    const float sig_z = params.at("ctx.SIGZ").item<float>();
    const float rho_tau = params.at("ctx.RHO_TAU").item<float>();
    const float kappa = params.at("ctx.KAPPA").item<float>();
    const float debt_star = params.at("ctx.DEBT_STAR").item<float>();
    const float varphi = params.at("ctx.VARPHI").item<float>();
    const float tauTarget = (1.0 - rho_tau) * params.at("ctx.TAU_STAR").item<float>();  

    // Create the Neural network object
    auto model = DebtModule();
    model->to(device);
    {
        torch::NoGradGuard no_grad;

        auto load_params = [&](torch::Tensor& target,const std::string& key){
            if (params.contains(key)){
                target.copy_(params.at(key));
            } else {
                std::cerr << "Warning: Missing key in state_dict: " << key << std::endl;
            }
        };

        load_params(model->hidden1->weight, "debt_stack.0.weight");
        load_params(model->hidden1->bias, "debt_stack.0.bias");
        load_params(model->hidden2->weight, "debt_stack.2.weight");
        load_params(model->hidden2->bias, "debt_stack.2.bias");
        load_params(model->hidden3->weight, "debt_stack.4.weight");
        load_params(model->hidden3->bias, "debt_stack.4.bias");
    }
    //model->to(device);

    // Create random data on the device and create opts for device and float
    auto opts = torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA);

    at::Tensor random_data = torch::randn({10000, 100, 4}, opts);

    // Create accessor for gpu
    auto result_accessor = out.packed_accessor32<float, 3, at::RestrictPtrTraits>();
    auto random_accessor = random_data.packed_accessor32<float, 3, at::RestrictPtrTraits>();

    //  Loop
    for (int64_t i{1}; i < out.size(0); i++){

        // do batched forward call
        torch::Tensor last_state_tensor = out.select(0, i-1); // Shape (paths, 4)
        torch::Tensor period_state = model->forward(last_state_tensor); // Shape (paths, 2)

        auto period_state_accessor = period_state.packed_accessor32<float, 2, at::RestrictPtrTraits>();
        // launch kernel
        auto stream = at::cuda::getCurrentCUDAStream();

        monte_carlo_step<<<1, 100, 0, stream>>>(result_accessor, random_accessor, period_state_accessor, i,
            rho_x,
            sig_c,
            phie,
            rho_z,
            sig_z,
            rho_tau,
            kappa,
            debt_star,
            varphi,
            tauTarget);
        
    }

}

}

