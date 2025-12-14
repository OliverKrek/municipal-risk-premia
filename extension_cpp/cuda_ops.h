#include <torch/extension.h>

namespace extension_cpp {

void monteCarloSimulation(const at::Tensor& state_init, const c10::Dict<std::string, torch::Tensor>& params, torch::Tensor& out);

}