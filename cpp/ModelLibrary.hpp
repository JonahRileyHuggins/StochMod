#pragma once

#include <functional>
#include <string>

namespace stochmod {

using PropensityFn = void (*)(const double *, const double *, const double *, double *);

class ModelLibrary {
  public:
    ModelLibrary() = default;
    ~ModelLibrary();

    ModelLibrary(const ModelLibrary &) = delete;
    ModelLibrary &operator=(const ModelLibrary &) = delete;

    void load(const std::string &cache_dir);
    PropensityFn propensity_fn() const { return propensity_fn_; }

  private:
    void *handle_ = nullptr;
    PropensityFn propensity_fn_ = nullptr;
};

} // namespace stochmod
