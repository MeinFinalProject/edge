#include "image_io.hpp"
#include <windows.h>
#include <objidl.h>
#include <wincodec.h>
#include <stdexcept>
#include <winrt/base.h>

namespace FaceRuntime::Common
{
    namespace
    {
        winrt::com_ptr<IWICImagingFactory> CreateFactory()
        {
            winrt::com_ptr<IWICImagingFactory> factory;
            winrt::check_hresult(::CoCreateInstance(CLSID_WICImagingFactory,
                                                    nullptr,
                                                    CLSCTX_INPROC_SERVER,
                                                    IID_PPV_ARGS(factory.put())));
            return factory;
        }

        // WIC menulis piksel dalam urutan B, G, R; ImageRgb8 berurutan R, G, B. Tukar R dan B.
        std::vector<std::uint8_t> ToBgr(ImageRgb8 const &image)
        {
            std::vector<std::uint8_t> bgr(image.pixels.size());
            for (std::size_t i = 0; i + 2 < image.pixels.size(); i += 3)
            {
                bgr[i + 0] = image.pixels[i + 2];
                bgr[i + 1] = image.pixels[i + 1];
                bgr[i + 2] = image.pixels[i + 0];
            }
            return bgr;
        }

        // Inti encoder. container = GUID_ContainerFormatPng atau GUID_ContainerFormatJpeg.
        // jpegQuality < 0 berarti tidak mengatur kualitas (PNG).
        void Encode(IWICImagingFactory *factory,
                    IStream *stream,
                    GUID const &container,
                    ImageRgb8 const &image,
                    float jpegQuality)
        {
            if (image.empty())
            {
                throw std::invalid_argument("image_io: gambar kosong atau ukurannya tidak konsisten.");
            }

            winrt::com_ptr<IWICBitmapEncoder> encoder;
            winrt::check_hresult(factory->CreateEncoder(container,
                                                        nullptr,
                                                        encoder.put()));
            winrt::check_hresult(encoder->Initialize(stream,
                                                     WICBitmapEncoderNoCache));

            winrt::com_ptr<IWICBitmapFrameEncode> frame;
            winrt::com_ptr<IPropertyBag2> options;
            winrt::check_hresult(encoder->CreateNewFrame(
                frame.put(),
                options.put()));

            if (jpegQuality >= 0.0F)
            {
                PROPBAG2 option{};
                option.pstrName = const_cast<LPOLESTR>(L"ImageQuality");
                VARIANT value;
                ::VariantInit(&value);
                value.vt = VT_R4;
                value.fltVal = jpegQuality;
                winrt::check_hresult(options->Write(1, &option, &value));
            }
            winrt::check_hresult(frame->Initialize(options.get()));
            winrt::check_hresult(frame->SetSize(image.width, image.height));

            WICPixelFormatGUID format = GUID_WICPixelFormat24bppBGR;
            winrt::check_hresult(frame->SetPixelFormat(&format));
            if (format != GUID_WICPixelFormat24bppBGR)
            {
                // Encoder boleh mengganti format kalau tidak mendukungnya. PNG dan JPEG mendukung 24bppBGR,
                // jadi ini seharusnya tidak pernah terjadi; dicek supaya tidak diam-diam menulis gambar rusak.
                throw std::runtime_error("image_io: encoder menolak format 24bppBGR.");
            }

            std::vector<std::uint8_t> bgr = ToBgr(image);
            const UINT stride = image.width * 3;
            winrt::check_hresult(frame->WritePixels(image.height, stride, static_cast<UINT>(bgr.size()), bgr.data()));
            winrt::check_hresult(frame->Commit());
            winrt::check_hresult(encoder->Commit());
        }

        void SaveToFile(std::filesystem::path const &path,
                        GUID const &container,
                        ImageRgb8 const &image,
                        float jpegQuality)
        {
            auto factory = CreateFactory();
            winrt::com_ptr<IWICStream> stream;
            winrt::check_hresult(factory->CreateStream(stream.put()));
            winrt::check_hresult(stream->InitializeFromFilename(path.c_str(),
                                                                GENERIC_WRITE));
            Encode(factory.get(),
                   stream.get(),
                   container,
                   image,
                   jpegQuality);
        }
    }

    void SavePng(std::filesystem::path const &path,
                 ImageRgb8 const &image)
    {
        SaveToFile(path, GUID_ContainerFormatPng, image, -1.0F);
    }

    void SaveJpeg(std::filesystem::path const &path,
                  ImageRgb8 const &image,
                  float quality)
    {
        SaveToFile(path, GUID_ContainerFormatJpeg, image, quality);
    }

    std::vector<std::uint8_t> EncodeJpeg(ImageRgb8 const &image,
                                         float quality)
    {
        auto factory = CreateFactory();

        // Stream di memori (HGLOBAL) yang membesar sendiri; TRUE = dibebaskan saat stream dilepas.
        winrt::com_ptr<IStream> stream;
        winrt::check_hresult(::CreateStreamOnHGlobal(nullptr, TRUE, stream.put()));
        Encode(factory.get(),
               stream.get(),
               GUID_ContainerFormatJpeg,
               image,
               quality);

        // Ukuran = posisi akhir stream. Lalu kembali ke awal dan baca semuanya.
        LARGE_INTEGER zero{};
        ULARGE_INTEGER size{};
        winrt::check_hresult(stream->Seek(zero, STREAM_SEEK_END, &size));
        winrt::check_hresult(stream->Seek(zero, STREAM_SEEK_SET, nullptr));

        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size.QuadPart));
        ULONG read = 0;
        winrt::check_hresult(stream->Read(bytes.data(), static_cast<ULONG>(bytes.size()), &read));
        bytes.resize(read);
        return bytes;
    }
}
