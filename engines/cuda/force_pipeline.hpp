#pragma once

#include "device_model.hpp"
#include "device_workspace.hpp"
#include "force_request.hpp"
#include "model_protocol.hpp"
#include "simulation_box.hpp"

#include <cuda_runtime.h>

namespace nep_adapters::cuda_backend {

struct ForcePipelineTimings {
  float center_force_ms = 0.0f;
  float descriptor_ann_ms = 0.0f;
  float radial_force_ms = 0.0f;
  float angular_force_ms = 0.0f;
  float zbl_force_ms = 0.0f;
  float spin_onsite_ms = 0.0f;
  float spin_density_ms = 0.0f;
  float spin_density_pull_ms = 0.0f;
  float spin_density_edge_ms = 0.0f;
  float spin_chiral_ms = 0.0f;
};

void compute_center_forces(
    const ModelProtocol& protocol,
    const ForceEvaluationRequest& request,
    int atom_count,
    const DeviceModelView& model,
    const DeviceWorkspaceView& workspace,
    cudaStream_t stream);

// Runs the complete CUDA force dataflow for the model encoded by protocol.
// Callers specify topology and observable outputs; model-family dispatch,
// ZBL composition, virial placement, and kernel selection stay private.
// Charge models remain on their existing dedicated path until that extension
// can satisfy this same interface without widening it.
void run_force_pipeline(
    const ModelProtocol& protocol,
    const ForceEvaluationRequest& request,
    int atom_count,
    const SimulationBox& box,
    const DeviceModel& model,
    DeviceWorkspace& workspace,
    ForcePipelineTimings* timings = nullptr,
    cudaStream_t stream = nullptr);

}  // namespace nep_adapters::cuda_backend
