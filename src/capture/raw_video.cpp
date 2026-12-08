#include "raw_video.hpp"
#include <cstring>
#include <stdexcept>
#include <string>
#include <MemoryBuffer.h> // IMemoryBufferByteAccess: akses byte mentah SoftwareBitmap
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.Imaging.h>
#include "gpu/d3d12_helpers.hpp"

namespace FaceRuntime::Capture
{
    namespace
    {
        std::size_t FrameBytes(std::uint32_t width, std::uint32_t height)
        {
            return static_cast<std::size_t>(width) * height * 3 / 2;
        }
    }

    // ======================================================================
    // RawVideoWriter (mode rekam)
    // ======================================================================
    RawVideoWriter::RawVideoWriter(std::filesystem::path const &path, std::uint32_t width, std::uint32_t height)
        : width(width),
          height(height),
          streamBuffer(4 * 1024 * 1024),
          pixels(FrameBytes(width, height))
    {
        if (width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0)
        {
            throw std::invalid_argument("RawVideoWriter: lebar dan tinggi harus genap dan lebih dari nol.");
        }
        // pubsetbuf harus dipanggil SEBELUM open supaya pasti dipakai.
        file.rdbuf()->pubsetbuf(
            streamBuffer.data(),
            static_cast<std::streamsize>(streamBuffer.size()));
        file.open(path, std::ios::binary | std::ios::trunc);
        if (!file.is_open())
        {
            throw std::runtime_error("RawVideoWriter: gagal membuka " + path.string());
        }
        file.write(kRawVideoMagic, sizeof(kRawVideoMagic));
        file.write(reinterpret_cast<char const *>(&width), sizeof(width));
        file.write(reinterpret_cast<char const *>(&height), sizeof(height));
        bytes = kRawVideoHeaderBytes;
    }

    void RawVideoWriter::write(winrt::Windows::Media::Capture::Frames::MediaFrameReference const &frame)
    {
        using namespace winrt::Windows::Graphics::Imaging;

        const auto video = frame.VideoMediaFrame();
        if (!video)
        {
            throw std::runtime_error("RawVideoWriter: frame kamera bukan frame video.");
        }
        SoftwareBitmap bitmap = video.SoftwareBitmap();
        if (!bitmap)
        {
            throw std::runtime_error("RawVideoWriter: frame tidak punya SoftwareBitmap (kamera tidak dibuka dengan cpuFrames = true?).");
        }

        try
        {
            if (bitmap.BitmapPixelFormat() != BitmapPixelFormat::Nv12)
            {
                throw std::runtime_error("RawVideoWriter: format frame bukan NV12.");
            }
            if (static_cast<std::uint32_t>(bitmap.PixelWidth()) != width ||
                static_cast<std::uint32_t>(bitmap.PixelHeight()) != height)
            {
                throw std::runtime_error("RawVideoWriter: ukuran frame tidak sama dengan header file.");
            }

            // Kunci buffer bitmap untuk dibaca, lalu ambil pointer ke byte mentahnya.
            BitmapBuffer buffer = bitmap.LockBuffer(BitmapBufferAccessMode::Read);
            auto reference = buffer.CreateReference();
            auto access = reference.as<::Windows::Foundation::IMemoryBufferByteAccess>();
            std::uint8_t *data = nullptr;
            UINT32 capacity = 0;
            winrt::check_hresult(access->GetBuffer(&data, &capacity));

            // Plane 0 = Y (tinggi = height), plane 1 = UV berselang-seling (tinggi = height/2).
            // Tiap baris di memori bisa lebih panjang dari `width` (Stride, ada padding); yang disalin
            // hanya `width` byte pertama tiap baris, jadi file selalu tanpa padding.
            std::uint8_t *write = pixels.data();
            const std::uint32_t planeRows[2] = {height, height / 2};
            for (int plane = 0; plane < 2; ++plane)
            {
                const BitmapPlaneDescription desc = buffer.GetPlaneDescription(plane);
                if (desc.Stride < static_cast<std::int32_t>(width) ||
                    static_cast<std::uint64_t>(desc.StartIndex) +
                            static_cast<std::uint64_t>(desc.Stride) * (planeRows[plane] - 1) + width >
                        capacity)
                {
                    throw std::runtime_error("RawVideoWriter: tata letak plane NV12 tidak terduga.");
                }
                const std::uint8_t *read = data + desc.StartIndex;
                for (std::uint32_t row = 0; row < planeRows[plane]; ++row)
                {
                    std::memcpy(write, read, width);
                    write += width;
                    read += desc.Stride;
                }
            }
            reference.Close();
            buffer.Close();
        }
        catch (...)
        {
            bitmap.Close();
            throw;
        }
        // Dokumentasi MediaFrameReference: SoftwareBitmap yang diambil dari frame wajib ditutup sendiri.
        bitmap.Close();

        file.write(reinterpret_cast<char const *>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
        if (!file)
        {
            throw std::runtime_error("RawVideoWriter: gagal menulis ke disk (penuh?).");
        }
        ++frames;
        bytes += pixels.size();
    }

    void RawVideoWriter::close()
    {
        if (file.is_open())
        {
            file.flush();
            const bool ok = static_cast<bool>(file);
            file.close();
            if (!ok)
            {
                throw std::runtime_error("RawVideoWriter: gagal menyelesaikan penulisan file.");
            }
        }
    }

    // ======================================================================
    // RawVideoSource (mode replay)
    // ======================================================================
    RawVideoSource::RawVideoSource(Gpu::GpuContext &gpu, std::filesystem::path const &path)
        : gpu(gpu),
          bridge(gpu.deviceRef()),
          recorder(gpu),
          file(path, std::ios::binary)
    {
        if (!file.is_open())
        {
            throw std::runtime_error("RawVideoSource: gagal membuka " + path.string());
        }

        char magic[8]{};
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        file.read(magic, sizeof(magic));
        file.read(reinterpret_cast<char *>(&width), sizeof(width));
        file.read(reinterpret_cast<char *>(&height), sizeof(height));
        if (!file || std::memcmp(magic, kRawVideoMagic, sizeof(kRawVideoMagic)) != 0)
        {
            throw std::runtime_error("RawVideoSource: bukan file NV12RAW1: " + path.string());
        }
        if (width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0)
        {
            throw std::runtime_error("RawVideoSource: lebar dan tinggi harus genap dan lebih dari nol.");
        }
        frameSize = {width, height};
        pixels.resize(FrameBytes(width, height));
        const auto fileBytes = std::filesystem::file_size(path);
        totalFrames = (fileBytes - kRawVideoHeaderBytes) / pixels.size();

        // Texture NV12 di GPU: dibuat sekali, ditimpa tiap frame. Awalnya berstatus NON_PIXEL_SHADER_RESOURCE
        // (status baca untuk compute shader); next() memindahkannya ke COPY_DEST lalu mengembalikannya.
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = width;
        desc.Height = height;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.Format = DXGI_FORMAT_NV12;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        desc.Flags = D3D12_RESOURCE_FLAG_NONE;

        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;

        ID3D12Device *device = gpu.device();
        winrt::check_hresult(device->CreateCommittedResource(
            &heap, D3D12_HEAP_FLAG_NONE, &desc,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
            IID_PPV_ARGS(texture.put())));

        // Footprint tiap plane di dalam buffer upload (baris diratakan ke kelipatan 256 byte).
        UINT64 total = 0;
        device->GetCopyableFootprints(&desc, 0, 2, 0, layouts, numRows, rowBytes, &total);
        upload = Gpu::CreateBuffer(device, total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);

        // SRV plane Y (R8) dan plane UV (R8G8): sama persis dengan yang dibuat untuk tekstur kamera.
        bridge.createSrvHeap(texture.get(), srvHeap);
    }

    bool RawVideoSource::next(Frame &out)
    {
        out = Frame{}; // lepaskan frame sebelumnya dulu: texture yang sama akan ditimpa

        file.read(reinterpret_cast<char *>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
        if (file.gcount() != static_cast<std::streamsize>(pixels.size()))
        {
            return false; // habis (atau file terpotong di frame terakhir)
        }

        // 1) CPU -> buffer upload, tiap baris diberi padding sesuai RowPitch.
        std::uint8_t *mapped = nullptr;
        const D3D12_RANGE noRead{0, 0};
        winrt::check_hresult(upload->Map(0, &noRead, reinterpret_cast<void **>(&mapped)));
        const std::uint8_t *read = pixels.data();
        for (UINT plane = 0; plane < 2; ++plane)
        {
            for (UINT row = 0; row < numRows[plane]; ++row)
            {
                std::memcpy(mapped + layouts[plane].Offset + static_cast<std::size_t>(row) * layouts[plane].Footprint.RowPitch,
                            read, static_cast<std::size_t>(rowBytes[plane]));
                read += rowBytes[plane];
            }
        }
        upload->Unmap(0, nullptr); // nullptr = seluruh isi ditulis

        // 2) buffer upload -> texture NV12, per plane.
        auto *commandList = recorder.begin();
        D3D12_RESOURCE_BARRIER toCopy = Gpu::TransitionBarrier(
            texture.get(),
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST);
        commandList->ResourceBarrier(1, &toCopy);

        for (UINT plane = 0; plane < 2; ++plane)
        {
            D3D12_TEXTURE_COPY_LOCATION dst{};
            dst.pResource = texture.get();
            dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            dst.SubresourceIndex = plane;

            D3D12_TEXTURE_COPY_LOCATION src{};
            src.pResource = upload.get();
            src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            src.PlacedFootprint = layouts[plane];

            commandList->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        }

        D3D12_RESOURCE_BARRIER toRead = Gpu::TransitionBarrier(
            texture.get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        commandList->ResourceBarrier(1, &toRead);
        recorder.submitAndWait();

        out = Frame(gpu, Gpu::Nv12Frame{texture.get(), srvHeap.get()}, [] {});
        return true;
    }
}
