#include "solver_dogleg.h"

#include "slam_log_reporter.h"
#include "slam_operations.h"

namespace slam_solver {

/* Specialized Template Class Declaration. */
template class SolverDogleg<float>;
template class SolverDogleg<double>;

/* Class Dogleg Solver Definition. */
template <typename Scalar>
void SolverDogleg<Scalar>::InitializeSolver() {
    // Use 'this->' to run function definded in basis class.
    radius_ = sub_options_.kInitRadius;
    this->cost_at_linearized_point() = this->cost_at_latest_step();

    // Set the initial trust-region radius.
    const auto &diagonal = this->problem()->linearization_diagonal();
    if (diagonal.rows() > 0) {
        radius_ = std::max(radius_, diagonal.maxCoeff());
    }
    radius_ = std::min(radius_, sub_options_.kMaxRadius);

    // Report information of this iteration if enabled.
    const Scalar delta_x_norm = this->dx().norm();
    if (this->options().kEnableReportEachIteration) {
        ReportInfo("[Dogleg] Init radius is " << radius_ << ", cost is " << this->cost_at_latest_step() << "/" << this->cost_at_linearized_point() << "("
                                              << this->problem()->prior_residual().squaredNorm() << "), dx_norm is " << delta_x_norm);
    }
}

template <typename Scalar>
void SolverDogleg<Scalar>::SolveIncrementalFunction() {
    // Compute the model bias.
    auto &graph = *this->problem();
    this->incremental_function_valid() = graph.ComputeLinearizedBias(bias_);
    RETURN_IF(!this->incremental_function_valid());

    // Compute the steepest-descent step.
    const Scalar curvature = graph.ComputeLinearizedQuadraticForm(bias_);
    alpha_ = curvature > Scalar(0) ? bias_.squaredNorm() / curvature : Scalar(0);
    dx_sd_ = alpha_ * bias_;

    // Compute the Gauss-Newton step.
    this->incremental_function_valid() = this->ComputeLinearlizedIncrementalFunction(Scalar(0), dx_gn_);
    RETURN_IF(!this->incremental_function_valid());

    // Combine two incremantal parameters with trust radius.
    const Scalar norm_sd = dx_sd_.norm();
    const Scalar norm_gn = dx_gn_.norm();
    if (std::isnan(norm_gn)) {
        const Scalar scale = radius_ > norm_sd ? static_cast<Scalar>(1) : radius_ / norm_sd;
        this->dx() = dx_sd_ * scale;
    } else {
        if (norm_gn <= radius_ && norm_sd <= radius_) {
            this->dx() = dx_gn_;
        } else if (norm_gn >= radius_ && norm_sd >= radius_) {
            this->dx() = dx_sd_ * radius_ / norm_sd;
        } else {
            diff_dx_sd_gn_ = dx_gn_ - dx_sd_;
            const Scalar a = diff_dx_sd_gn_.dot(diff_dx_sd_gn_);
            const Scalar b = static_cast<Scalar>(2) * dx_sd_.dot(diff_dx_sd_gn_);
            const Scalar c = norm_sd * norm_sd - radius_ * radius_;
            const Scalar w = (std::sqrt(b * b - static_cast<Scalar>(4) * a * c) - b) / (static_cast<Scalar>(2) * a);
            this->dx() = dx_sd_ + w * diff_dx_sd_gn_;
        }
    }
}

// Check if one update step is valid.
template <typename Scalar>
bool SolverDogleg<Scalar>::IsUpdateValid(Scalar min_allowed_gain_rate) {
    // Reference: The Levenberg-Marquardt method for nonlinear least squares curve-fitting problems.pdf
    // Compute the trust-region gain ratio.
    const Scalar scale = this->problem()->ComputeLinearizedCostReduction(this->dx());
    const bool valid_scale = scale > Scalar(0) && std::isfinite(scale);
    const Scalar rho = valid_scale ? (this->cost_at_linearized_point() - this->cost_at_latest_step()) / scale : Scalar(0);

    // Report information of this iteration if enabled.
    const Scalar delta_x_norm = this->dx().norm();
    if (this->options().kEnableReportEachIteration) {
        ReportInfo("[Dogleg] radius is " << radius_ << ", rho is " << rho << ", cost is " << this->cost_at_latest_step() << "/"
                                         << this->cost_at_linearized_point() << "(" << this->problem()->prior_residual().squaredNorm() << "), dx_norm is "
                                         << delta_x_norm);
    }

    // Adjust the trust region.
    if (valid_scale && std::isfinite(rho) && rho > min_allowed_gain_rate && std::isfinite(this->cost_at_latest_step())) {
        if (rho > static_cast<Scalar>(0.75)) {
            radius_ = std::max(radius_, static_cast<Scalar>(3) * delta_x_norm);
        } else if (rho < static_cast<Scalar>(0.25)) {
            radius_ *= static_cast<Scalar>(0.5);
        }
        this->cost_at_linearized_point() = this->cost_at_latest_step();
        return true;
    } else {
        radius_ *= static_cast<Scalar>(0.25);
        return false;
    }
}

}  // namespace slam_solver
