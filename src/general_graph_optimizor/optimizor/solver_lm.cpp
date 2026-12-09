#include "solver_lm.h"

#include "algorithm"
#include "cmath"

#include "slam_log_reporter.h"
#include "slam_operations.h"

namespace slam_solver {

/* Specialized Template Class Declaration. */
template class SolverLm<float>;
template class SolverLm<double>;

/* Class LM Solver Definition. */
template <typename Scalar>
void SolverLm<Scalar>::InitializeSolver() {
    // Validate damping limits.
    this->incremental_function_valid() = std::isfinite(sub_options_.kInitLambda) && std::isfinite(sub_options_.kMinLambda) &&
                                         std::isfinite(sub_options_.kMaxLambda) && sub_options_.kInitLambda >= Scalar(0) &&
                                         sub_options_.kMinLambda >= Scalar(0) && sub_options_.kMaxLambda >= sub_options_.kMinLambda &&
                                         sub_options_.kMaxLinearSolveRetries >= 0;
    RETURN_IF(!this->incremental_function_valid());

    // Use 'this->' to run function definded in basis class.
    const auto &diagonal = this->problem()->linearization_diagonal();
    lambda_ = sub_options_.kInitLambda * (diagonal.rows() > 0 ? diagonal.maxCoeff() : Scalar(0));
    lambda_ = std::max(sub_options_.kMinLambda, std::min(sub_options_.kMaxLambda, std::min(lambda_, sub_options_.kInitLambda)));
    this->cost_at_linearized_point() = this->cost_at_latest_step();
    v_ = static_cast<Scalar>(2);
    gain_ratio_ = Scalar(0);

    // Report information of initialize state if enabled.
    if (this->options().kEnableReportEachIteration) {
        ReportInfo("[LM] Init lambda is " << lambda_ << ", cost is " << this->cost_at_latest_step() << "/" << this->cost_at_linearized_point() << "("
                                          << this->problem()->prior_residual().squaredNorm() << "), dx_norm is " << this->dx().norm());
    }
}

// Compute the damped increment.
template <typename Scalar>
void SolverLm<Scalar>::SolveIncrementalFunction() {
    // Retry only recoverable numerical failures within the configured bounds.
    for (int32_t retry = 0;; ++retry) {
        this->incremental_function_valid() = this->ComputeLinearlizedIncrementalFunction(lambda_, this->dx());
        RETURN_IF(this->incremental_function_valid());
        if (!this->linear_solve_retryable() || retry >= sub_options_.kMaxLinearSolveRetries || !IncreaseLambda()) {
            ReportWarn("[LM] Linear solve failed after " << retry << " retries, lambda=" << lambda_ << ", retryable=" << this->linear_solve_retryable()
                                                         << ", workspace_valid=" << this->problem()->damped_system().valid);
            return;
        }
    }
}

template <typename Scalar>
bool SolverLm<Scalar>::IncreaseLambda() {
    const Scalar next_lambda =
        std::min(sub_options_.kMaxLambda, lambda_ > Scalar(0) ? lambda_ * v_ : std::max(sub_options_.kMinLambda, Eigen::NumTraits<Scalar>::epsilon()));
    RETURN_FALSE_IF(next_lambda <= lambda_);
    lambda_ = next_lambda;
    v_ *= Scalar(2);
    return true;
}

// Check if one update step is valid.
template <typename Scalar>
bool SolverLm<Scalar>::IsUpdateValid(Scalar min_allowed_gain_rate) {
    // Reference: The Levenberg-Marquardt method for nonlinear least squares curve-fitting problems.pdf
    // Cost is the full squared residual norm, and bias is -J.transpose() * W * r.
    auto &graph = *this->problem();
    const Scalar scale = graph.ComputeLinearizedCostReduction(this->dx());
    const bool valid_scale = scale > static_cast<Scalar>(0) && std::isfinite(scale);
    const Scalar rho = valid_scale ? (this->cost_at_linearized_point() - this->cost_at_latest_step()) / scale : static_cast<Scalar>(0);
    gain_ratio_ = rho;

    // Report information of this iteration if enabled.
    if (this->options().kEnableReportEachIteration) {
        ReportInfo("[LM] lambda is " << lambda_ << ", rho is " << rho << ", cost is " << this->cost_at_latest_step() << "/" << this->cost_at_linearized_point()
                                     << "(" << this->problem()->prior_residual().squaredNorm() << "), dx_norm is " << this->dx().norm());
    }

    // Update damping from the gain ratio.
    bool result = true;
    if (valid_scale && std::isfinite(rho) && rho > min_allowed_gain_rate && std::isfinite(this->cost_at_latest_step())) {
        lambda_ *= std::max(static_cast<Scalar>(0.33333), static_cast<Scalar>((1.0 - std::pow(2.0 * rho - 1.0, 3))));
        v_ = static_cast<Scalar>(2);
        result = true;
    } else {
        IncreaseLambda();
        result = false;
    }

    // Clamp damping.
    lambda_ = std::max(sub_options_.kMinLambda, std::min(sub_options_.kMaxLambda, lambda_));

    return result;
}

}  // namespace slam_solver
