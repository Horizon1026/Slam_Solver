#include "solver_gd.h"

#include "slam_log_reporter.h"
#include "slam_operations.h"

namespace slam_solver {

/* Specialized Template Class Declaration. */
template class SolverGd<float>;
template class SolverGd<double>;

/* Class Gradient Descent Solver Definition. */
template <typename Scalar>
void SolverGd<Scalar>::InitializeSolver() {
    learning_rate_ = sub_options_.kInitLearningRate;
    this->cost_at_linearized_point() = this->cost_at_latest_step();

    // Report information of initialize state if enabled.
    if (this->options().kEnableReportEachIteration) {
        ReportInfo("[GD] Init learning rate is " << learning_rate_ << ", cost is " << this->cost_at_latest_step() << "/" << this->cost_at_linearized_point()
                                                 << "(" << this->problem()->prior_residual().squaredNorm() << "), dx_norm is " << this->dx().norm());
    }
}

template <typename Scalar>
void SolverGd<Scalar>::SolveIncrementalFunction() {
    // Read the model bias and diagonal.
    TVec<Scalar> bias;
    this->incremental_function_valid() = this->problem()->ComputeLinearizedBias(bias);
    RETURN_IF(!this->incremental_function_valid());
    const auto &diagonal = this->problem()->linearization_diagonal();
    this->dx().resize(bias.rows());

    // Compute the preconditioned gradient step.
    for (int32_t i = 0; i < bias.rows(); ++i) {
        this->dx()(i) = diagonal(i) > std::numeric_limits<Scalar>::epsilon() ? learning_rate_ * bias(i) / diagonal(i) : learning_rate_ * bias(i);
    }
    this->incremental_function_valid() = this->dx().allFinite();
}

// Check if one update step is valid.
template <typename Scalar>
bool SolverGd<Scalar>::IsUpdateValid(Scalar min_allowed_gain_rate) {
    const Scalar cost_ratio = this->cost_at_linearized_point() - this->cost_at_latest_step();

    // Report information of this iteration if enabled.
    if (this->options().kEnableReportEachIteration) {
        ReportInfo("[GD] learning rate is " << learning_rate_ << ", cost_reduction is " << cost_ratio << ", cost is " << this->cost_at_latest_step() << "/"
                                            << this->cost_at_linearized_point() << "(" << this->problem()->prior_residual().squaredNorm() << "), dx_norm is "
                                            << this->dx().norm());
    }

    if (cost_ratio > min_allowed_gain_rate && std::isfinite(this->cost_at_latest_step())) {
        // Cost decreased: accept step and slightly increase learning rate (speed up convergence).
        learning_rate_ *= sub_options_.kLearningRateIncreaseFactor;
        learning_rate_ = std::min(learning_rate_, sub_options_.kMaxLearningRate);
        this->cost_at_linearized_point() = this->cost_at_latest_step();
        return true;
    } else {
        // Cost increased: reduce learning rate and reject step.
        learning_rate_ *= sub_options_.kLearningRateDecreaseFactor;
        learning_rate_ = std::max(learning_rate_, sub_options_.kMinLearningRate);
        return false;
    }
}

}  // namespace slam_solver
