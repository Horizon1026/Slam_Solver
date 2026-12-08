#include "solver_lm.h"

#include "algorithm"
#include "cmath"

#include "slam_log_reporter.h"

namespace slam_solver {

/* Specialized Template Class Declaration. */
template class SolverLm<float>;
template class SolverLm<double>;

/* Class LM Solver Definition. */
template <typename Scalar>
void SolverLm<Scalar>::ConstructIncrementalFunction() {
    this->incremental_function_valid_ = this->problem()->ConstructIncrementalFunction();
}

template <typename Scalar>
void SolverLm<Scalar>::InitializeSolver() {
    this->incremental_function_valid_ = std::isfinite(sub_options_.kInitLambda) && std::isfinite(sub_options_.kMinLambda) &&
        std::isfinite(sub_options_.kMaxLambda) && sub_options_.kInitLambda >= Scalar(0) && sub_options_.kMinLambda >= Scalar(0) &&
        sub_options_.kMaxLambda >= sub_options_.kMinLambda;
    if (!this->incremental_function_valid_) {
        return;
    }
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

template <typename Scalar>
void SolverLm<Scalar>::SolveIncrementalFunction() {
    auto &graph = *this->problem();
    this->incremental_function_valid_ = graph.PrepareDampedSystem(lambda_);
    if (!this->incremental_function_valid_) {
        return;
    }
    const auto &work = graph.damped_system();
    const int32_t dense_size = graph.full_size_of_dense_vertices();
    const int32_t sparse_size = graph.full_size_of_sparse_vertices();
    if (work.type == Graph<Scalar>::LinearSystemType::kHessianBias) {
        // Firstly solve dense parameters.
        this->SolveLinearlizedFunction(work.hessian, work.bias, reverse_dx_);
        this->dx().resize(dense_size + sparse_size);
        this->dx().head(dense_size) = reverse_dx_;
        // Secondly solve sparse parameters.
        if (sparse_size > 0) {
            marg_bias_ = graph.bias().tail(sparse_size) - graph.hessian().bottomLeftCorner(sparse_size, dense_size) * reverse_dx_;
            for (uint32_t i = 0; i < graph.sparse_vertices().size(); ++i) {
                const auto vertex = graph.sparse_vertices()[i];
                const int32_t index = vertex->ColIndex();
                const int32_t dim = vertex->GetIncrementDimension();
                this->SolveLinearlizedFunction(work.sparse_hessians[i], marg_bias_.segment(index - dense_size, dim), marg_dx_);
                this->dx().segment(index, dim) = marg_dx_;
            }
        }
    } else {
        if (dense_size == 0 || work.jacobian.rows() == 0) {
            reverse_dx_.setZero(dense_size);
        } else {
            TVec<Scalar> scaling = TVec<Scalar>::Ones(dense_size);
            if (this->options().kEnableJacobianScaling) {
                for (int32_t i = 0; i < dense_size; ++i) {
                    const Scalar norm = work.jacobian.col(i).norm();
                    if (norm > Scalar(0)) {
                        scaling(i) = Scalar(1) / norm;
                    }
                }
            }
            const TMat<Scalar> scaled_jacobian = work.jacobian * scaling.asDiagonal();
            if (this->options().kLinearFunctionSolverType == Solver<Scalar>::LinearFunctionSolverType::kSvdSolver) {
                Eigen::JacobiSVD<TMat<Scalar>> svd(scaled_jacobian, Eigen::ComputeThinU | Eigen::ComputeThinV);
                svd.setThreshold(graph.options().kJacobianResidualRankTolerance);
                reverse_dx_ = svd.solve(-work.residual);
            } else {
                Eigen::ColPivHouseholderQR<TMat<Scalar>> qr;
                qr.setThreshold(graph.options().kJacobianResidualRankTolerance);
                qr.compute(scaled_jacobian);
                reverse_dx_ = qr.solve(-work.residual);
            }
            reverse_dx_.array() *= scaling.array();
            EliminateJacobianDegeneracy(work.jacobian, reverse_dx_);
        }
        this->incremental_function_valid_ = graph.BackSubstituteSparseVertices(reverse_dx_, this->dx());
        if (!this->incremental_function_valid_) {
            return;
        }
        for (const auto &block: graph.jacobian_residual_system().sparse_blocks) {
            marg_dx_ = this->dx().segment(block.vertex->ColIndex(), block.vertex->GetIncrementDimension());
            EliminateJacobianDegeneracy(block.working_jacobian, marg_dx_);
            this->dx().segment(block.vertex->ColIndex(), block.vertex->GetIncrementDimension()) = marg_dx_;
        }
    }
    this->incremental_function_valid_ = this->dx().allFinite();
}

template <typename Scalar>
void SolverLm<Scalar>::EliminateJacobianDegeneracy(const TMat<Scalar> &jacobian, TVec<Scalar> &increment) const {
    if (!this->options().kEnableDegenerateElimination || increment.rows() == 0) {
        return;
    }
    if (jacobian.rows() == 0) {
        increment.setZero();
        return;
    }
    Eigen::JacobiSVD<TMat<Scalar>> svd(jacobian, Eigen::ComputeThinV);
    const auto &singular_values = svd.singularValues();
    const Scalar threshold = this->options().kMinEigenValueThresholdForDegenerateElimination;
    if (singular_values.rows() == increment.rows() && singular_values.tail(1)(0) * singular_values.tail(1)(0) > threshold) {
        return;
    }
    TVec<Scalar> coefficients = svd.matrixV().transpose() * increment;
    for (int32_t i = 0; i < singular_values.rows(); ++i) {
        if (singular_values(i) * singular_values(i) <= threshold) {
            coefficients(i) = Scalar(0);
        }
    }
    increment.noalias() = svd.matrixV() * coefficients;
}

// Check if one update step is valid.
template <typename Scalar>
bool SolverLm<Scalar>::IsUpdateValid(Scalar min_allowed_gain_rate) {
    // Reference: The Levenberg-Marquardt method for nonlinear least squares curve-fitting problems.pdf
    // Cost is the full squared residual norm, and bias is -J.transpose() * W * r.
    auto &graph = *this->problem();
    Scalar scale = Scalar(0);
    if (graph.options().kLinearSystemType == Graph<Scalar>::LinearSystemType::kHessianBias) {
        scale = Scalar(2) * graph.bias().dot(this->dx()) - this->dx().dot(graph.hessian() * this->dx());
    } else {
        TVec<Scalar> projected = graph.jacobian() * this->dx().head(graph.full_size_of_dense_vertices());
        for (const auto &block: graph.jacobian_residual_system().sparse_blocks) {
            const int32_t dim = block.vertex->GetIncrementDimension();
            const TVec<Scalar> local = block.factor.leftCols(dim) * this->dx().segment(block.vertex->ColIndex(), dim);
            for (uint32_t i = 0; i < block.residual_rows.size(); ++i) {
                projected(block.residual_rows[i]) += local(i);
            }
        }
        scale = -Scalar(2) * graph.residual().dot(projected) - projected.squaredNorm();
    }
    const bool valid_scale = scale > static_cast<Scalar>(0) && std::isfinite(scale);
    const Scalar rho = valid_scale ? (this->cost_at_linearized_point() - this->cost_at_latest_step()) / scale : static_cast<Scalar>(0);
    gain_ratio_ = rho;

    // Report information of this iteration if enabled.
    if (this->options().kEnableReportEachIteration) {
        ReportInfo("[LM] lambda is " << lambda_ << ", rho is " << rho << ", cost is " << this->cost_at_latest_step() << "/" << this->cost_at_linearized_point()
                                     << "(" << this->problem()->prior_residual().squaredNorm() << "), dx_norm is " << this->dx().norm());
    }

    bool result = true;
    if (valid_scale && std::isfinite(rho) && rho > min_allowed_gain_rate && std::isfinite(this->cost_at_latest_step())) {
        lambda_ *= std::max(static_cast<Scalar>(0.33333), static_cast<Scalar>((1.0 - std::pow(2.0 * rho - 1.0, 3))));
        v_ = static_cast<Scalar>(2);
        result = true;
    } else {
        lambda_ *= v_;
        v_ *= static_cast<Scalar>(2);
        result = false;
    }

    lambda_ = std::max(sub_options_.kMinLambda, std::min(sub_options_.kMaxLambda, lambda_));

    return result;
}

}  // namespace slam_solver
