#pragma once
// Urutan pose saat daftar wajah: 5 pose, satu pengambilan per pose (total 5 embedding per orang).
// Tidak menyentuh kamera, GPU, atau konsol: hanya "sekarang pose ke berapa dan sudah terkumpul apa",
// jadi versi konsol sekarang dan versi UI nanti memakai kelas yang sama.
#include <array>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>
#include "storage/enrollment_store.hpp"

namespace FaceRuntime::App
{
    struct PoseInfo
    {
        char const *key;         // nama pose di file dan (nanti) di backend
        char const *instruction; // perintah untuk orang yang didaftarkan
    };

    // "Kanan/kiri" menurut ORANG YANG DIDAFTAR (bukan menurut layar). Cukup sekitar 20-30 derajat:
    // tujuannya variasi pose seperti saat orang berjalan melewati kamera, bukan profil samping.
    inline constexpr std::array<PoseInfo, 5> kPoses{{
        {"frontal", "LURUS menghadap kamera"},
        {"right", "MENOLEH KE KANAN sedikit (sekitar 30 derajat)"},
        {"left", "MENOLEH KE KIRI sedikit (sekitar 30 derajat)"},
        {"up", "MENDONGAK sedikit"},
        {"down", "MENUNDUK sedikit"},
    }};

    class EnrollSession
    {
    public:
        explicit EnrollSession(std::string nrp) : nrp_(std::move(nrp)) {}

        [[nodiscard]] std::string const &nrp() const
        {
            return nrp_;
        }
        [[nodiscard]] bool done() const
        {
            return samples_.size() >= kPoses.size();
        }
        [[nodiscard]] std::size_t poseIndex() const
        {
            return samples_.size();
        } // 0..4, 5 = selesai
        [[nodiscard]] PoseInfo const &currentPose() const
        {
            return kPoses.at(poseIndex());
        }

        // Contoh: "Pose 2/5 [right] MENOLEH KE KANAN sedikit (sekitar 30 derajat)."
        [[nodiscard]] std::string prompt() const
        {
            if (done())
            {
                return "Semua pose sudah diambil.";
            }
            return "Pose " + std::to_string(poseIndex() + 1) + "/" + std::to_string(kPoses.size()) +
                   " [" + currentPose().key + "] " + currentPose().instruction + ".";
        }

        // Terima hasil pengambilan untuk pose SAAT INI, lalu maju ke pose berikutnya.
        void accept(Storage::EnrollSample sample)
        {
            if (done())
            {
                return;
            }
            sample.pose = currentPose().key;
            samples_.push_back(std::move(sample));
        }

        // Ulangi dari pose pertama (semua hasil dibuang).
        void restart() { samples_.clear(); }

        [[nodiscard]] std::vector<Storage::EnrollSample> const &samples() const { return samples_; }

    private:
        std::string nrp_;
        std::vector<Storage::EnrollSample> samples_;
    };
}
