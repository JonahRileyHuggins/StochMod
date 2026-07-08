#include "ModelLibrary.hpp"

#include <stdexcept>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace stochmod {

ModelLibrary::~ModelLibrary() {
#if defined(_WIN32)
    if (handle_ != nullptr) {
        FreeLibrary(static_cast<HMODULE>(handle_));
    }
#else
    if (handle_ != nullptr) {
        dlclose(handle_);
    }
#endif
}

void ModelLibrary::load(const std::string &cache_dir) {
#if defined(_WIN32)
    const std::string path = cache_dir + "\\libmodel.dll";
    HMODULE mod = LoadLibraryA(path.c_str());
    if (mod == nullptr) {
        throw std::runtime_error("Failed to load model library: " + path);
    }
    handle_ = mod;
    auto *fn = reinterpret_cast<PropensityFn>(GetProcAddress(mod, "compute_propensities"));
    if (fn == nullptr) {
        throw std::runtime_error("compute_propensities not found in: " + path);
    }
    propensity_fn_ = fn;
#else
    std::string path = cache_dir + "/libmodel.so";
#if defined(__APPLE__)
    if (access(path.c_str(), F_OK) != 0) {
        path = cache_dir + "/libmodel.dylib";
    }
#endif
    void *handle = dlopen(path.c_str(), RTLD_NOW);
    if (handle == nullptr) {
        throw std::runtime_error(std::string("Failed to load model library: ") + dlerror());
    }
    handle_ = handle;
    auto *fn = reinterpret_cast<PropensityFn>(dlsym(handle, "compute_propensities"));
    if (fn == nullptr) {
        throw std::runtime_error(std::string("compute_propensities not found: ") + dlerror());
    }
    propensity_fn_ = fn;
#endif
}

} // namespace stochmod
