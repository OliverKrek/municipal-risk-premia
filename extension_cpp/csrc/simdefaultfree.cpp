//#include <Python.h>
#include <ATen/Operators.h>
#include <torch/extension.h>
#include <torch/library.h>
#include <cuda_ops.h>

namespace extension_cpp {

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


at::Tensor simstep_cpu(const at::Tensor& state_init, const c10::Dict<std::string, torch::Tensor>& params){
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);

    // Allocate memory
    at::Tensor result = torch::empty({100000, 4}, opts);
    result[0] = state_init;
    at::Tensor random_draws = torch::randn({100000, 2}, opts);

    auto model = DebtModule();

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

    // Accessors
    auto result_acc = result.accessor<float, 2>();
    auto draws_acc = random_draws.accessor<float, 2>();

    // Create a network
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


    for (int64_t i = 1; i < result.size(0); i++){        
        
        float b_j = result_acc[i-1][0];
        float tau_j = result_acc[i-1][1];
        float x_j = result_acc[i-1][2];
        float z_j = result_acc[i-1][3];

        torch::Tensor last_state_tensor = result.select(0, i-1); // Shape (paths, 4)
        torch::Tensor period_state = model->forward(last_state_tensor);

        float b_next = period_state[0].item<float>();
        float x_next = rho_x * x_j + sig_c * phie * draws_acc[i][0];
        float z_next = rho_z * z_j + sig_z * draws_acc[i][1];

        float tau_next = tauTarget + rho_tau * tau_j + kappa * (b_j - debt_star) + varphi * z_j;

        result_acc[i][0] = b_next;
        result_acc[i][1] = tau_next;
        result_acc[i][2] = x_next;
        result_acc[i][3] = z_next;
    }

    // Make a cuda kernel to simulate the data
    return result.clone();
}


at::Tensor simstep_paths_cpu(const at::Tensor& state_init, const c10::Dict<std::string, torch::Tensor>& params){
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);

    // Allocate memory
    at::Tensor result = torch::empty({500, 100, 4}, opts);
    result.select(0,0).copy_(state_init);
    //at::Tensor random_draws = torch::randn({500, 100, 2}, opts);
    at::Tensor random_draws = torch::randn({500, 2, 100}, opts);
    at::Tensor checkSize = torch::empty({100, 1}, opts);

    auto model = DebtModule();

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

    // Create a network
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


    for (int64_t i = 1; i < result.size(0); i++){        

        at::Tensor b_j = result.select(0, i - 1).narrow(1, 0, 1); // Shape (paths, 4)
        TORCH_CHECK(b_j.sizes() == checkSize.sizes());
        at::Tensor tau_j = result.select(0, i - 1).narrow(1, 1, 1); // Shape (paths, 1)
        TORCH_CHECK(tau_j.sizes() == checkSize.sizes());
        at::Tensor x_j = result.select(0, i - 1).narrow(1, 2, 1);
        TORCH_CHECK(x_j.sizes() == checkSize.sizes());
        at::Tensor z_j = result.select(0, i - 1).narrow(1, 3, 1);
        TORCH_CHECK(z_j.sizes() == checkSize.sizes());



        torch::Tensor last_state_tensor = result.select(0, i-1); // Shape (paths, 4)
        torch::Tensor period_state = model->forward(last_state_tensor); // Shape (paths, 2)

        torch::Tensor b_next = period_state.select(1, 0);
        //torch::Tensor x_next = rho_x * x_j + sig_c * phie * random_draws.select(0, i).narrow(1, 0, 1); // (2, paths)
        torch::Tensor x_next = rho_x * x_j + sig_c * phie * random_draws.select(0, i).narrow(0, 0, 1).reshape({100,1});
        //torch::Tensor z_next = rho_z * z_j + sig_z * random_draws.select(0, i).narrow(1, 1, 1);
        torch::Tensor z_next = rho_z * z_j + sig_z * random_draws.select(0, i).narrow(0, 1, 1).reshape({100, 1});

        torch::Tensor tau_next = tauTarget + rho_tau * tau_j + kappa * (b_j - debt_star) + varphi * z_j;

        result.select(0, i).select(1, 0).copy_(b_next);
        result.select(0, i).select(1, 1).copy_(tau_next.squeeze());
        result.select(0, i).select(1, 2).copy_(x_next.squeeze());
        result.select(0, i).select(1, 3).copy_(z_next.squeeze());
        
    }
    std::cout << "Finished MC" << std::endl;
    // Make a cuda kernel to simulate the data
    return result.clone();
}


void simstep_paths_ptr(const at::Tensor& state_init, const c10::Dict<std::string, torch::Tensor>& params, torch::Tensor& out){
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);

    int64_t num_steps = 10000;
    int64_t num_feat = 4;
    int64_t num_paths = 100;

    // Allocate memory
    //at::Tensor result = torch::empty({num_steps, num_paths, num_feat}, opts);
    at::Tensor random_draws = torch::randn({num_steps, num_feat, num_paths}, opts);
    auto state_acc = state_init.accessor<float, 1>();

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

    // Create a network
    auto model = DebtModule();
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

    //auto result_acc = result.accessor<float,3>();
    auto result_acc = out.accessor<float, 3>();
    auto draws_acc = random_draws.accessor<float,3>();
    #pragma omp parallel for
    for (int64_t i = 1; i < out.size(0); i++){
        torch::Tensor last_state_tensor = out.select(0, i-1); // Shape (paths, 4)
        torch::Tensor period_state = model->forward(last_state_tensor); // Shape (paths, 2)

        auto period_acc = period_state.accessor<float, 2>();

        for (int64_t j = 0; j < out.size(1); j++){
            if (i==1){
                result_acc[i][j][0] = state_acc[0];
                result_acc[i][j][1] = state_acc[1];
                result_acc[i][j][2] = state_acc[2];
                result_acc[i][j][3] = state_acc[3];
            }
            float b_j = result_acc[i-1][j][1];
            float tau_j = result_acc[i-1][j][2];
            float x_j = result_acc[i-1][j][2];
            float z_j = result_acc[i-1][j][3];

            float b_next = period_acc[j][0];

            float x_next = rho_x * x_j + sig_c * phie * draws_acc[i][0][j];
            float z_next = rho_z * z_j + sig_z * draws_acc[i][1][j];
            float tau_next = tauTarget + rho_tau * tau_j + kappa * (b_j - debt_star) + varphi * z_j;

            result_acc[i][j][0] = b_next;
            result_acc[i][j][1] = tau_next;
            result_acc[i][j][2] = x_next;
            result_acc[i][j][3] = z_next;
        }        
    }
    // Make a cuda kernel to simulate the data
    //return result.clone();
}

TORCH_LIBRARY(extension_cpp, m) {
    m.def("simstep(Tensor state_init, Dict(str, Tensor) params) -> Tensor");
    m.def("simstep_paths(Tensor state_init, Dict(str, Tensor) params) -> Tensor");
    m.def("simstep_ptr(Tensor state_init, Dict(str, Tensor) params, Tensor(a!) out) -> ()");
    m.def("monteCarloSimulation(Tensor state_init, Dict(str, Tensor) params, Tensor(a!) out) -> ()");
}

TORCH_LIBRARY_IMPL(extension_cpp, CPU, m) {
    m.impl("simstep", &simstep_cpu);
    m.impl("simstep_paths", &simstep_paths_cpu);
    m.impl("simstep_ptr", &simstep_paths_ptr);
}

TORCH_LIBRARY_IMPL(extension_cpp, CUDA, m) {
    m.impl("monteCarloSimulation", &monteCarloSimulation);
}

}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { };