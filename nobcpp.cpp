// Standalone build script for ozaki2-bench (AMD HIP / NVIDIA CUDA).
//
// Bootstrap once (rebuilds itself automatically whenever nobcpp.cpp changes):
//   c++ -std=c++20 -O2 -o nobcpp nobcpp.cpp
//
// Examples:
//   ./nobcpp release --gpu hip  --gpu-arch gfx1201 run ozaki2_bench -- --out-prefix results/rx9070xt
//   ./nobcpp release --gpu cuda --gpu-arch sm_80   run ozaki2_bench -- --out-prefix results/a30
//   ./nobcpp release --gpu cuda --gpu-arch sm_61   run ozaki2_bench -- --out-prefix results/gtx1080ti
//   ./nobcpp release --gpu cuda --gpu-arch sm_89   # e.g. RTX 4090 / L40S
//   ./nobcpp release --gpu cuda --gpu-arch sm_90   # e.g. H100
//   ./nobcpp --help                                # list all build options
#include "nobcpp.hpp"

#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::string detect_cuda_path() {
    for (const char* env : {"CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"}) {
        if (const char* v = std::getenv(env); v && *v && fs::exists(std::string(v) + "/bin/nvcc"))
            return v;
    }
    for (const char* cand : {"/usr/local/cuda", "/opt/cuda"}) {
        if (fs::exists(std::string(cand) + "/bin/nvcc"))
            return cand;
    }
    return "/usr/local/cuda";
}

static std::string detect_rocm_path() {
    if (const char* v = std::getenv("ROCM_PATH"); v && *v && fs::exists(std::string(v) + "/bin/hipcc"))
        return v;
    return "/opt/rocm";
}

static std::string detect_default_gpu() {
    if (fs::exists(detect_rocm_path() + "/bin/hipcc"))
        return "hip";
    if (fs::exists(detect_cuda_path() + "/bin/nvcc"))
        return "cuda";
    return "hip";
}

static std::vector<std::string> split_words(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream iss(s);
    for (std::string w; iss >> w;)
        out.push_back(w);
    return out;
}

int main(int argc, char** argv) {
    nob::rebuild_self(__FILE__, argc, argv, {"nobcpp.hpp"});

    nob::Build b(argc, argv);
    b.flags.std = 20;
    b.flags.warnings = nob::Warnings::Extra;

    const std::string gpu       = b.option("gpu", detect_default_gpu(), "GPU backend: hip or cuda", true);
    const std::string arch      = b.option("gpu-arch", "", "Target arch (default: gfx1201 for hip, sm_80 for cuda)");
    const std::string rocm      = b.option("rocm-path", detect_rocm_path(), "ROCm installation root");
    const std::string cuda      = b.option("cuda-path", detect_cuda_path(), "CUDA installation root");
    const std::string gpu_flags = b.option("gpu-flags", "", "Extra space-separated flags for hipcc/nvcc");

    auto extra = split_words(gpu_flags);
    auto append_extra = [&](std::vector<std::string> flags) {
        flags.insert(flags.end(), extra.begin(), extra.end());
        return flags;
    };

    auto app = b.executable("ozaki2_bench");
    app->add_source("ozaki2_bench.cu");

    if (gpu == "hip") {
        const std::string a = arch.empty() ? "gfx1201" : arch;
        const bool has_lt = fs::exists(rocm + "/include/hipblaslt/hipblaslt.h");

        std::vector<std::string> flags = {"-x", "hip", "--offload-arch=" + a, "-DOZ2_GPU_HIP"};
        if (has_lt) flags.push_back("-DOZ2_HAS_HIPBLASLT");

        b.add_language({.extensions = {".cu"}, .compiler = {rocm + "/bin/hipcc"}, .flags = append_extra(flags)});
        app->flags.link_flags.push_back("-L" + rocm + "/lib");
        app->flags.link_flags.push_back("-Wl,-rpath," + rocm + "/lib");
        app->link_lib("amdhip64");
        app->link_lib("rocblas");
        if (has_lt) app->link_lib("hipblaslt");
        app->link_lib("pthread");
    } else if (gpu == "cuda") {
        const std::string a = arch.empty() ? "sm_80" : arch;
        const std::string target_inc = cuda + "/targets/x86_64-linux/include";
        const std::string target_lib = cuda + "/targets/x86_64-linux/lib";
        const std::string cuda_lib = fs::exists(cuda + "/lib64") ? (cuda + "/lib64") : target_lib;

        std::vector<std::string> flags = {"-arch=" + a, "-DOZ2_GPU_CUDA", "-Xcompiler", "-fPIC"};
        if (fs::exists(target_inc)) flags.push_back("-I" + target_inc);

        b.add_language({
            .extensions = {".cu"},
            .compiler = {cuda + "/bin/nvcc"},
            .flags = append_extra(flags),
        });
        app->flags.link_flags.push_back("-L" + cuda_lib);
        app->flags.link_flags.push_back("-Wl,-rpath," + cuda_lib);
        app->link_lib("cudart");
        app->link_lib("cublas");
        app->link_lib("pthread");
    } else {
        throw std::runtime_error("Unsupported --gpu '" + gpu + "' (expected 'hip' or 'cuda')");
    }

    return b.run();
}
