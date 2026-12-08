#include "tensor_buffer.hpp"
#include <windows.ai.machinelearning.native.h>
#include <cstring>
#include "command_recorder.hpp"
#include "d3d12_helpers.hpp"

namespace FaceRuntime::Gpu
{
    TensorBuffer::TensorBuffer(
        GpuContext &gpu,
        std::array<std::int64_t, 4> shapeNchw) : shape(shapeNchw)
    {
        std::uint64_t elements = 1;
        for (std::int64_t dim : shape)
        {
            elements *= dim;
        }
        bytes = elements * sizeof(float);

        // DEFAULT heap (VRAM) + izin UAV (shader boleh menulis).
        // Dibuat langsung dalam state UNORDERED_ACCESS dan SELALU dikembalikan ke state ini.
        buffer = CreateBuffer(
            gpu.device(),
            bytes,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

        // Bungkus buffer D3D12 itu menjadi TensorFloat milik WinML (tanpa salinan).
        auto factory = winrt::get_activation_factory<winrt::Windows::AI::MachineLearning::TensorFloat,
                                                     ITensorStaticsNative>();
        winrt::com_ptr<::IUnknown> unknownTensor;
        winrt::check_hresult(
            factory->CreateFromD3D12Resource(
                buffer.get(),
                shape.data(),                             // {N, C, H, W}
                static_cast<std::uint32_t>(shape.size()), // 4 dimensi
                unknownTensor.put()));
        winmlTensor = unknownTensor.as<winrt::Windows::AI::MachineLearning::TensorFloat>();
    }
}