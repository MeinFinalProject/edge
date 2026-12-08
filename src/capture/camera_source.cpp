#include "camera_source.hpp"
#include <chrono>

namespace FaceRuntime::Capture
{
    namespace
    {
        // Pipeline butuh frame berupa tekstur GPU, jadi cpuFrames selalu dipaksa false di sini.
        CameraConfig GpuFrames(CameraConfig config)
        {
            config.cpuFrames = false;
            return config;
        }
    }

    CameraSource::CameraSource(Gpu::GpuContext &gpu,
                               CameraConfig config)
        : gpu(gpu),
          config(GpuFrames(config)),
          camera(this->config), // urutan anggota di .hpp: config dibuat sebelum camera
          bridge(gpu.deviceRef())
    {
        camera.start();
    }

    CameraSource::~CameraSource()
    {
        camera.stop();
    }

    bool CameraSource::next(Frame &out)
    {
        using namespace std::chrono_literals;

        out = Frame{}; // kembalikan frame sebelumnya ke kamera dulu (kalau pemanggil belum melepasnya)

        auto reference = camera.waitForFrame(2000ms);
        if (!reference)
        {
            return false; // timeout: kamera tidak mengirim frame
        }

        try
        {
            auto texture = TextureOf(reference);
            Gpu::Nv12Frame nv12 = bridge.acquire(texture);

            // Tiket frame kamera baru boleh ditutup setelah GPU selesai membacanya;
            // itu dikerjakan destruktor Frame (waitIdle lalu release).
            out = Frame(gpu, nv12, [reference]() mutable
                        { reference.Close(); });
        }
        catch (...)
        {
            reference.Close(); // jangan sampai tiket bocor kalau impor tekstur gagal
            throw;
        }
        return true;
    }

    Preprocess::FrameSize CameraSource::size() const
    {
        return {config.width, config.height};
    }
}
