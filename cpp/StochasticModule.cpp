#include "StochasticModule.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace stochmod {

namespace {

// std::poisson_distribution uses an O(lambda) algorithm that stalls for large means.
int draw_poisson(double lambda, std::mt19937 &generator) {
    if (lambda <= 0.0) {
        return 0;
    }
    if (lambda < 50.0) {
        std::poisson_distribution<int> dist(lambda);
        return dist(generator);
    }
    std::normal_distribution<double> dist(lambda, std::sqrt(lambda));
    return std::max(0, static_cast<int>(std::lround(dist(generator))));
}

} // namespace

StochasticModule::StochasticModule(
    const std::string &cache_dir,
    const std::vector<std::string> &species_ids,
    const std::vector<std::string> &parameter_ids,
    const std::vector<std::string> &compartment_ids,
    const Eigen::VectorXd &initial_state,
    const Eigen::VectorXd &parameter_values,
    const Eigen::VectorXd &compartment_sizes,
    const Eigen::MatrixXd &stoich_matrix)
    : cache_dir_(cache_dir),
      species_ids_(species_ids),
      parameter_ids_(parameter_ids),
      compartment_ids_(compartment_ids),
      initial_state_(initial_state),
      parameter_values_(parameter_values),
      compartment_sizes_(compartment_sizes),
      stoich_matrix_(stoich_matrix) {
    if (initial_state.size() != static_cast<Eigen::Index>(species_ids.size())) {
        throw std::invalid_argument("initial_state size must match species_ids");
    }
    if (parameter_values.size() != static_cast<Eigen::Index>(parameter_ids.size())) {
        throw std::invalid_argument("parameter_values size must match parameter_ids");
    }
    if (compartment_sizes.size() != static_cast<Eigen::Index>(compartment_ids.size())) {
        throw std::invalid_argument("compartment_sizes size must match compartment_ids");
    }
    if (stoich_matrix.rows() != static_cast<Eigen::Index>(species_ids.size())) {
        throw std::invalid_argument("stoich_matrix row count must match species count");
    }

    state_ = initial_state_;
    propensities_.resize(stoich_matrix_.cols());
    realizations_.resize(stoich_matrix_.cols());

    for (int i = 0; i < static_cast<int>(species_ids_.size()); ++i) {
        entity_lookup_[species_ids_[i]] = {EntityType::Species, i};
    }
    for (int i = 0; i < static_cast<int>(parameter_ids_.size()); ++i) {
        entity_lookup_[parameter_ids_[i]] = {EntityType::Parameter, i};
    }
    for (int i = 0; i < static_cast<int>(compartment_ids_.size()); ++i) {
        entity_lookup_[compartment_ids_[i]] = {EntityType::Compartment, i};
    }

    std::random_device rd;
    generator_.seed(rd());

    library_.load(cache_dir_);
}

Eigen::VectorXd StochasticModule::make_timepoints(double start, double stop, double step) {
    if (step <= 0.0) {
        throw std::invalid_argument("step must be positive");
    }
    const int n_steps = static_cast<int>(std::floor((stop - start) / step)) + 1;
    Eigen::VectorXd timepoints(n_steps);
    for (int i = 0; i < n_steps; ++i) {
        timepoints(i) = start + i * step;
    }
    return timepoints;
}

void StochasticModule::set_simulation_settings(double start, double stop, double step) {
    delta_t_ = step;
    timesteps_ = make_timepoints(start, stop, step);
    results_matrix_.resize(timesteps_.size(), species_ids_.size());
    state_ = initial_state_;
    record_step_result(state_, 0);
}

void StochasticModule::compute_reactions() {
    auto *fn = library_.propensity_fn();
    fn(state_.data(), parameter_values_.data(), compartment_sizes_.data(), propensities_.data());
}

void StochasticModule::sample_poisson() {
    for (Eigen::Index i = 0; i < propensities_.size(); ++i) {
        realizations_(i) = draw_poisson(propensities_(i) * delta_t_, generator_);
    }
}

void StochasticModule::constrain_tau(const Eigen::VectorXd &last_state) {
    const int num_cols = static_cast<int>(stoich_matrix_.cols());
    Eigen::ArrayXd tmp(realizations_.size());

    for (int j = 0; j < num_cols; ++j) {
        tmp = (last_state.array() * stoich_matrix_.col(j).array()).abs();
        const double masked_min = (tmp > 0.0).select(tmp, inf_).minCoeff();
        const double r_mi = std::isfinite(masked_min) ? masked_min : realizations_(j);
        realizations_(j) = std::min(realizations_(j), r_mi);
    }
}

Eigen::VectorXd StochasticModule::compute_new_state(const Eigen::VectorXd &last_state) {
    Eigen::VectorXd new_state = last_state;
    new_state.noalias() += stoich_matrix_ * realizations_;
    return new_state.array().round().matrix();
}

void StochasticModule::record_step_result(const Eigen::VectorXd &state_vector, int timepoint) {
    results_matrix_.row(timepoint) = state_vector.transpose();
}

Eigen::VectorXd StochasticModule::get_last_step_result(int step_index) const {
    const int t = (step_index > 0) ? step_index - 1 : step_index;
    return results_matrix_.row(t).transpose();
}

void StochasticModule::step(int step_index) {
    Eigen::VectorXd last_state = get_last_step_result(step_index);
    state_ = last_state;

    compute_reactions();
    sample_poisson();

    Eigen::VectorXd new_state = compute_new_state(last_state);
    if (new_state.minCoeff() < 0.0) {
        constrain_tau(last_state);
        new_state = compute_new_state(last_state);
    }

    state_ = new_state;
    record_step_result(new_state, step_index);
}

Eigen::MatrixXd StochasticModule::run(double start, double stop, double step_size) {
    set_simulation_settings(start, stop, step_size);
    for (int t = 1; t < timesteps_.size(); ++t) {
        this->step(t);
    }
    return results_matrix_;
}

void StochasticModule::update(const std::string &key, double value) {
    const auto it = entity_lookup_.find(key);
    if (it == entity_lookup_.end()) {
        throw std::invalid_argument("Unknown entity id: " + key);
    }
    switch (it->second.first) {
    case EntityType::Species:
        state_(it->second.second) = value;
        initial_state_(it->second.second) = value;
        break;
    case EntityType::Parameter:
        parameter_values_(it->second.second) = value;
        break;
    case EntityType::Compartment:
        compartment_sizes_(it->second.second) = value;
        break;
    }
}

void StochasticModule::set_state(const Eigen::VectorXd &values) {
    if (values.size() != state_.size()) {
        throw std::invalid_argument("set_state vector size mismatch");
    }
    state_ = values;
    initial_state_ = values;
}

void StochasticModule::set_parameters(const Eigen::VectorXd &values) {
    if (values.size() != parameter_values_.size()) {
        throw std::invalid_argument("set_parameters vector size mismatch");
    }
    parameter_values_ = values;
}

} // namespace stochmod
