#include "solver_gn.h"

#include "slam_log_reporter.h"
#include "slam_operations.h"

namespace slam_solver {

/* Specialized Template Class Declaration. */
template class SolverGn<float>;
template class SolverGn<double>;

/* Class Gauss-Newton Solver Definition. */
template <typename Scalar>
void SolverGn<Scalar>::InitializeSolver() {
    step_scale_ = static_cast<Scalar>(1);
    // GN's linear system (H*dx = b) benefits from a direct solver for well-conditioned convergence.
    this->options().kLinearFunctionSolverType = Solver<Scalar>::LinearFunctionSolverType::kCholeskySolver;
    this->cost_at_linearized_point() = this->cost_at_latest_step();

    // Report information of initialize state if enabled.
    if (this->options().kEnableReportEachIteration) {
        ReportInfo("[GN] Init step scale is " << step_scale_ << ", cost is " << this->cost_at_latest_step() << "/" << this->cost_at_linearized_point() << "("
                                              << this->problem()->prior_residual().squaredNorm() << "), dx_norm is " << this->dx().norm());
    }
}

template <typename Scalar>
void SolverGn<Scalar>::SolveIncrementalFunction() {
    // Compute the Gauss-Newton increment.
    this->incremental_function_valid() = this->ComputeLinearlizedIncrementalFunction(Scalar(0), dx_gn_);
    RETURN_IF(!this->incremental_function_valid());

    // Apply step scale (for backtracking line search).
    this->dx() = step_scale_ * dx_gn_;
}

// Check if one update step is valid.
template <typename Scalar>
bool SolverGn<Scalar>::IsUpdateValid(Scalar min_allowed_gain_rate) {
    const Scalar cost_ratio = this->cost_at_linearized_point() - this->cost_at_latest_step();

    // Report information of this iteration if enabled.
    const Scalar delta_x_norm = this->dx().norm();
    if (this->options().kEnableReportEachIteration) {
        ReportInfo("[GN] step_scale is " << step_scale_ << ", cost_reduction is " << cost_ratio << ", cost is " << this->cost_at_latest_step() << "/"
                                         << this->cost_at_linearized_point() << "(" << this->problem()->prior_residual().squaredNorm() << "), dx_norm is "
                                         << delta_x_norm);
    }

    if (cost_ratio > min_allowed_gain_rate && std::isfinite(this->cost_at_latest_step())) {
        // Cost decreased: accept step, reset step scale for next iteration.
        step_scale_ = static_cast<Scalar>(1);
        this->cost_at_linearized_point() = this->cost_at_latest_step();
        return true;
    } else {
        // Cost increased: reduce step scale via backtracking, reject step.
        step_scale_ *= sub_options_.kStepScaleDecreaseFactor;
        step_scale_ = std::max(step_scale_, sub_options_.kMinStepScale);
        return false;
    }
}

}  // namespace slam_solver
