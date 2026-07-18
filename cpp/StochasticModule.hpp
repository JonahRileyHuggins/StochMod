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
        const Eigen::VectorXd &stoich_data,
        const Eigen::VectorXi &stoich_indices,
        const Eigen::VectorXi &stoich_indptr,
        int n_species,
        int n_reactions);

    Eigen::MatrixXd run(double start, double stop, double step_size);

    void update(const std::string &key, double value);
    void set_state(const Eigen::VectorXd &values);
    void set_parameters(const Eigen::VectorXd &values);

    /** Live species amounts (copy of internal state_). */
    Eigen::VectorXd get_state() const;

    /**
     * Advance one constrained tau-leap step of size dt without resetting
     * to initial_state_. Returns the new live state (copy).
     */
    Eigen::VectorXd advance(double dt);

    const std::vector<std::string> &species_names() const { return species_ids_; }
    const std::vector<std::string> &parameter_ids() const { return parameter_ids_; }
    Eigen::VectorXd initial_state() const { return initial_state_; }
    Eigen::VectorXd parameter_values() const { return parameter_values_; }

  private:
    static Eigen::VectorXd make_timepoints(double start, double stop, double step);
    void set_simulation_settings(double start, double stop, double step);
    void step(int step_index);
    void leap_once();

    void compute_reactions();
    void sample_poisson();
    /** SingleCell-aligned per-reaction copy-number cap on realizations. */
    void constrain_tau(const Eigen::VectorXd &last_state);
    /** Extra pass when multiple reactions share a reactant pool. */
    void constrain_tau_shared_reactants(const Eigen::VectorXd &last_state);
    Eigen::VectorXd compute_new_state(const Eigen::VectorXd &last_state) const;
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

    // CSC stoichiometry: column j occupies [indptr[j], indptr[j+1]).
    Eigen::VectorXd stoich_data_;
    Eigen::VectorXi stoich_indices_;
    Eigen::VectorXi stoich_indptr_;
    int n_species_ = 0;
    int n_reactions_ = 0;

    Eigen::VectorXd propensities_;
    Eigen::VectorXd realizations_;
    Eigen::MatrixXd results_matrix_;
    Eigen::VectorXd timesteps_;

    double delta_t_ = 0.0;
    std::mt19937 generator_;
    const double inf_ = std::numeric_limits<double>::infinity();
};

} // namespace stochmod
