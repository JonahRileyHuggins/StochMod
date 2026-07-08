#pragma once

#include "ModelLibrary.hpp"

#include <Eigen/Dense>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace stochmod {

enum class EntityType { Species, Parameter, Compartment };

class StochasticModule {
  public:
    StochasticModule(
        const std::string &cache_dir,
        const std::vector<std::string> &species_ids,
        const std::vector<std::string> &parameter_ids,
        const std::vector<std::string> &compartment_ids,
        const Eigen::VectorXd &initial_state,
        const Eigen::VectorXd &parameter_values,
        const Eigen::VectorXd &compartment_sizes,
        const Eigen::MatrixXd &stoich_matrix);

    Eigen::MatrixXd run(double start, double stop, double step_size);

    void update(const std::string &key, double value);
    void set_state(const Eigen::VectorXd &values);
    void set_parameters(const Eigen::VectorXd &values);

    const std::vector<std::string> &species_names() const { return species_ids_; }
    const std::vector<std::string> &parameter_ids() const { return parameter_ids_; }
    Eigen::VectorXd initial_state() const { return initial_state_; }
    Eigen::VectorXd parameter_values() const { return parameter_values_; }

  private:
    static Eigen::VectorXd make_timepoints(double start, double stop, double step);
    void set_simulation_settings(double start, double stop, double step);
    void step(int step_index);

    void compute_reactions();
    void sample_poisson();
    void constrain_tau(const Eigen::VectorXd &last_state);
    Eigen::VectorXd compute_new_state(const Eigen::VectorXd &last_state);
    Eigen::VectorXd get_last_step_result(int step_index) const;
    void record_step_result(const Eigen::VectorXd &state_vector, int timepoint);

    std::string cache_dir_;
    ModelLibrary library_;

    std::vector<std::string> species_ids_;
    std::vector<std::string> parameter_ids_;
    std::vector<std::string> compartment_ids_;
    std::unordered_map<std::string, std::pair<EntityType, int>> entity_lookup_;

    Eigen::VectorXd state_;
    Eigen::VectorXd initial_state_;
    Eigen::VectorXd parameter_values_;
    Eigen::VectorXd compartment_sizes_;
    Eigen::MatrixXd stoich_matrix_;

    Eigen::VectorXd propensities_;
    Eigen::VectorXd realizations_;
    Eigen::MatrixXd results_matrix_;
    Eigen::VectorXd timesteps_;

    double delta_t_ = 0.0;
    std::mt19937 generator_;
    const double inf_ = std::numeric_limits<double>::infinity();
};

} // namespace stochmod
