#include "solver.h"

#include "slam_basic_math.h"
#include "slam_log_reporter.h"
#include "slam_operations.h"
#include "tick_tock.h"

#include "algorithm"
#include "cmath"

namespace slam_solver {

/* Specialized Template Class Declaration. */
template class Solver<float>;
template class Solver<double>;

/* Class Solver Definition. */
template <typename Scalar>
bool Solver<Scalar>::Solve() {
    termination_type_ = TerminationType::kFailure;
    RETURN_FALSE_IF(problem_ == nullptr);
    incremental_function_valid_ = true;
    float time_cost = 0.0f;
    slam_utility::TickTock timer;
    timer.TockTickInSecond();

    // Sort all vertices, determine their location in incremental function.
    problem_->SortVertices(false);
    // Linearize the non-linear problem, construct incremental function.
    cost_at_latest_step_ = problem_->ComputeResidualForAllEdges();
    problem_->ComputeJacobiansForAllEdges();
    ConstructIncrementalFunction();
    RETURN_FALSE_IF(!incremental_function_valid_);
    // Initialize solver.
    InitializeSolver();
    RETURN_FALSE_IF(!incremental_function_valid_);

    for (int32_t iter = 0; iter < options_.kMaxIteration; ++iter) {
        // Solve function to get increment of all parameters.
        SolveIncrementalFunction();
        RETURN_FALSE_IF(!incremental_function_valid_);
        // Update all parameters.
        UpdateParameters();
        // Recompute residual after update.
        cost_at_latest_step_ = problem_->ComputeResidualForAllEdges();
        // If this step is valid, perpare for next iteration.
        if (IsUpdateValid()) {
            cost_at_linearized_point_ = cost_at_latest_step_;
            if (!options_.kOnlyUseFirstEstimatedJacobian) {
                problem_->ComputeJacobiansForAllEdges();
            }
            ConstructIncrementalFunction();
            RETURN_FALSE_IF(!incremental_function_valid_);
        } else {
            const bool finite_candidate_cost = std::isfinite(cost_at_latest_step_);
            RollBackParameters();
            cost_at_latest_step_ = cost_at_linearized_point_;
            // A rejected step below cost resolution is stagnation, not convergence.
            const Scalar predicted_decrease = problem_->ComputeLinearizedCostReduction(dx_);
            const Scalar cost_resolution = Eigen::NumTraits<Scalar>::epsilon() * std::max(Scalar(1), std::abs(cost_at_linearized_point_));
            if (finite_candidate_cost && dx_.squaredNorm() < options_.kMaxConvergedSquaredStepLength && std::isfinite(predicted_decrease) &&
                predicted_decrease >= Scalar(0) && predicted_decrease <= cost_resolution) {
                termination_type_ = TerminationType::kNoProgress;
                return true;
            }
        }

        // If converged, the iteration can be stopped now.
        if (IsConvergedAfterUpdate(iter)) {
            termination_type_ = TerminationType::kConverged;
            return true;
        }
        // If not converged, check for timeout.
        const float time_cost_this_step = timer.TockInSecond() - time_cost;
        time_cost = timer.TockInSecond();
        if (time_cost + time_cost_this_step > options_.kMaxCostTimeInSecond) {
            termination_type_ = TerminationType::kTimeLimit;
            return true;
        }
    }

    termination_type_ = TerminationType::kMaxIterations;
    return true;
}

// Construct incremental function, Hx = b or Jx = -r.
template <typename Scalar>
void Solver<Scalar>::ConstructIncrementalFunction() {
    incremental_function_valid_ = problem_->ConstructIncrementalFunction();
}

// Update or rollback all vertices and prior.
template <typename Scalar>
void Solver<Scalar>::UpdateParameters() {
    // Update and backup all vertices.
    problem_->UpdateAllVertices(dx_);

    // Update and backup prior information.
    if (problem_->options().kUsePrior && (problem_->prior_jacobian().rows() > 0 || problem_->prior_hessian().rows() > 0)) {
        prior_bias_backup_ = problem_->prior_bias();
        prior_residual_backup_ = problem_->prior_residual();

        // Shift the prior to the trial state.
        if (problem_->prior_hessian().rows() > 0) {
            problem_->prior_bias() -= problem_->prior_hessian() * dx_.head(problem_->prior_hessian().cols());
        }
        if (problem_->prior_jacobian().rows() > 0) {
            problem_->prior_residual() += problem_->prior_jacobian() * dx_.head(problem_->prior_jacobian().cols());
        } else {
            problem_->prior_residual() = -problem_->prior_jacobian_t_inv() * problem_->prior_bias();
        }
    }
}

template <typename Scalar>
void Solver<Scalar>::RollBackParameters() {
    // Roll back all vertices.
    problem_->RollBackAllVertices();

    // Roll back prior information.
    if (problem_->options().kUsePrior && (problem_->prior_jacobian().rows() > 0 || problem_->prior_hessian().rows() > 0)) {
        problem_->prior_bias() = prior_bias_backup_;
        problem_->prior_residual() = prior_residual_backup_;
    }
}

// Check if the iteration converged.
template <typename Scalar>
bool Solver<Scalar>::IsConvergedAfterUpdate(int32_t iter) {
    if (Eigen::isnan(dx_.array()).any()) {
        ReportError("[Solver] Incremental param is nan. Not converged.");
        return false;
    }

    RETURN_FALSE_IF(dx_.squaredNorm() >= options_.kMaxConvergedSquaredStepLength);

    // Check the undamped, diagonally scaled gradient.
    TVec<Scalar> scaled_bias;
    RETURN_FALSE_IF(!problem_->ComputeLinearizedBias(scaled_bias));
    const auto &diagonal = problem_->linearization_diagonal();
    for (int32_t i = 0; i < scaled_bias.rows(); ++i) {
        if (diagonal(i) > Scalar(0)) {
            scaled_bias(i) /= diagonal(i);
        }
    }
    return scaled_bias.squaredNorm() < options_.kMaxConvergedSquaredStepLength;
}

// Solve one linear system.
template <typename Scalar>
bool Solver<Scalar>::SolveLinearSystem(const TMat<Scalar> &A, const TVec<Scalar> &b, TVec<Scalar> &x) {
    // Initialize the solution.
    linear_solve_retryable_ = false;
    const int32_t size = A.cols();
    x.setZero(size);
    RETURN_FALSE_IF(A.rows() != b.rows() || !A.allFinite() || !b.allFinite());
    RETURN_TRUE_IF(size == 0 || A.rows() == 0 || b.isZero(Scalar(0)));

    // Distinguish square Jacobians from normal equations.
    const bool normal_equation =
        A.rows() == A.cols() && (problem_ == nullptr || problem_->options().kLinearSystemType == Graph<Scalar>::LinearSystemType::kHessianBias);
    const TMat<Scalar> *matrix = &A;
    const TVec<Scalar> *rhs = &b;
    TVec<Scalar> scaling = TVec<Scalar>::Ones(size);
    TMat<Scalar> scaled_matrix;
    TVec<Scalar> scaled_rhs;

    // Scale columns and, for H/b, rows.
    if (options_.kEnableJacobianScaling) {
        for (int32_t i = 0; i < size; ++i) {
            const Scalar norm = normal_equation ? std::sqrt(std::max(Scalar(0), A(i, i))) : A.col(i).norm();
            if (norm > Scalar(0)) {
                scaling(i) = Scalar(1) / norm;
            }
        }
        scaled_matrix = A * scaling.asDiagonal();
        if (normal_equation) {
            scaled_matrix = (scaling.asDiagonal() * scaled_matrix).eval();
            scaled_rhs = scaling.array() * b.array();
            rhs = &scaled_rhs;
        }
        matrix = &scaled_matrix;
    }

    // Solve and restore parameter coordinates.
    if (!matrix->allFinite() || !rhs->allFinite()) {
        linear_solve_retryable_ = true;
        return false;
    }
    RETURN_FALSE_IF(!SolveLinearSystemByMethod(*matrix, *rhs, x, normal_equation));
    x.array() *= scaling.array();

    // Remove degenerate directions.
    EliminateDegeneracy(A, x, normal_equation);
    linear_solve_retryable_ = !x.allFinite();
    return !linear_solve_retryable_;
}

// Solve with the selected numerical method.
template <typename Scalar>
bool Solver<Scalar>::SolveLinearSystemByMethod(const TMat<Scalar> &A, const TVec<Scalar> &b, TVec<Scalar> &x, bool normal_equation, bool preserve_rank) {
    // Select a compatible solver.
    linear_solve_retryable_ = false;
    auto solver_type = options_.kLinearFunctionSolverType;
    if (!normal_equation && (solver_type == LinearFunctionSolverType::kPcgSolver || solver_type == LinearFunctionSolverType::kCholeskySolver)) {
        solver_type = LinearFunctionSolverType::kQrSolver;
    }
    const Scalar rank_tolerance =
        preserve_rank ? Scalar(0) : (problem_ != nullptr ? problem_->options().kJacobianResidualRankTolerance : Eigen::NumTraits<Scalar>::dummy_precision());
    RETURN_FALSE_IF(!normal_equation && (!std::isfinite(rank_tolerance) || rank_tolerance < Scalar(0) || rank_tolerance >= Scalar(1)));

    // Execute the selected method.
    switch (solver_type) {
        case LinearFunctionSolverType::kPcgSolver:
            linear_solve_retryable_ = !SolvePcg(A, b, x);
            RETURN_FALSE_IF(linear_solve_retryable_);
            break;
        case LinearFunctionSolverType::kCholeskySolver: {
            const auto ldlt = A.ldlt();
            if (ldlt.info() != Eigen::Success) {
                linear_solve_retryable_ = true;
                return false;
            }
            x = ldlt.solve(b);
            break;
        }
        case LinearFunctionSolverType::kQrSolver: {
            Eigen::ColPivHouseholderQR<TMat<Scalar>> qr;
            if (!normal_equation) {
                qr.setThreshold(rank_tolerance);
            }
            qr.compute(A);
            if (!normal_equation && qr.rank() < A.cols()) {
                // Complete rank-deficient solves with COD.
                Eigen::CompleteOrthogonalDecomposition<TMat<Scalar>> cod;
                cod.setThreshold(rank_tolerance);
                cod.compute(A);
                x = cod.solve(b);
            } else {
                x = qr.solve(b);
            }
            break;
        }
        case LinearFunctionSolverType::kSvdSolver: {
            Eigen::JacobiSVD<TMat<Scalar>> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
            if (!normal_equation) {
                svd.setThreshold(rank_tolerance);
            }
            x = svd.solve(b);
            break;
        }
        default:
            ReportError("[Solver] Linear function solver type not supported.");
            return false;
    }
    linear_solve_retryable_ = !x.allFinite();
    return !linear_solve_retryable_;
}

// Compute dense and sparse increments.
template <typename Scalar>
bool Solver<Scalar>::ComputeLinearlizedIncrementalFunction(Scalar damp_lambda, TVec<Scalar> &increment) {
    // Dampen and eliminate sparse variables.
    linear_solve_retryable_ = false;
    if (!problem_->PrepareDampedSystem(damp_lambda)) {
        linear_solve_retryable_ = problem_->damped_system().numerical_failure;
        return false;
    }
    const auto &work = problem_->damped_system();

    // Solve dense variables and clear fixed increments.
    RETURN_FALSE_IF(!SolveLinearSystem(work.reduced_matrix, work.reduced_rhs, dense_dx_));
    for (const auto vertex: problem_->dense_vertices()) {
        if (vertex->IsFixed()) {
            dense_dx_.segment(vertex->ColIndex(), vertex->GetIncrementDimension()).setZero();
        }
    }

    // Initialize the full increment.
    increment.setZero(problem_->full_size_of_dense_vertices() + problem_->full_size_of_sparse_vertices());
    increment.head(dense_dx_.rows()) = dense_dx_;

    // Back-substitute sparse variables.
    for (uint32_t i = 0; i < problem_->sparse_vertices().size(); ++i) {
        const auto vertex = problem_->sparse_vertices()[i];
        CONTINUE_IF(vertex->IsFixed());
        RETURN_FALSE_IF(!problem_->ComputeSparseLinearRhs(i, dense_dx_, sparse_rhs_));
        // Preserve the subspace selected by sparse elimination.
        const auto &matrix = problem_->SparseLinearMatrix(i);
        sparse_dx_.setZero(matrix.cols());
        if (matrix.rows() > 0 && !sparse_rhs_.isZero(Scalar(0))) {
            if (problem_->options().kLinearSystemType == Graph<Scalar>::LinearSystemType::kHessianBias) {
                sparse_dx_.noalias() = work.all_damped_Hmm_inv[i] * sparse_rhs_;
            } else {
                RETURN_FALSE_IF(!SolveLinearSystemByMethod(matrix, sparse_rhs_, sparse_dx_, false, true));
            }
        }
        increment.segment(vertex->ColIndex(), vertex->GetIncrementDimension()) = sparse_dx_;
    }
    linear_solve_retryable_ = !increment.allFinite();
    return !linear_solve_retryable_;
}

template <typename Scalar>
bool Solver<Scalar>::SolvePcg(const TMat<Scalar> &A, const TVec<Scalar> &b, TVec<Scalar> &x) {
    const int32_t size = b.rows();
    const int32_t maxIteration = size;

    // Initial r = b - A*0 = b.
    TVec<Scalar> r0(b);
    for (int32_t row = 0; row < size; ++row) {
        if (A.row(row).cwiseAbs().maxCoeff() == static_cast<Scalar>(0) && A.col(row).cwiseAbs().maxCoeff() == static_cast<Scalar>(0)) {
            r0(row) = static_cast<Scalar>(0);
        }
    }
    RETURN_TRUE_IF(r0.norm() < options_.kMaxPcgSolverConvergedResidual);

    // Compute precondition matrix.
    TVec<Scalar> M_inv_diag = TVec<Scalar>::Zero(size);
    for (int32_t i = 0; i < size; ++i) {
        if (A(i, i) != static_cast<Scalar>(0) && std::isfinite(A(i, i))) {
            M_inv_diag(i) = static_cast<Scalar>(1) / A(i, i);
        }
    }
    TVec<Scalar> z0 = M_inv_diag.array() * r0.array();  // solve M * z0 = r0

    // Get first basis vector, compute weight alpha, update x.
    TVec<Scalar> p(z0);
    TVec<Scalar> w = A * p;
    Scalar r0z0 = r0.dot(z0);
    Scalar pAw = p.dot(w);
    RETURN_FALSE_IF(r0z0 <= Scalar(0) || pAw <= Scalar(0) || !std::isfinite(r0z0) || !std::isfinite(pAw));
    Scalar alpha = r0z0 / pAw;
    RETURN_FALSE_IF(!std::isfinite(alpha));
    x += alpha * p;
    TVec<Scalar> r1 = r0 - alpha * w;
    for (int32_t row = 0; row < size; ++row) {
        if (M_inv_diag(row) == static_cast<Scalar>(0)) {
            r1(row) = static_cast<Scalar>(0);
        }
    }

    // Set threshold to check if converged.
    const Scalar threshold = options_.kMaxPcgSolverCostDecreaseRate * r0.norm();

    int32_t i = 0;
    TVec<Scalar> z1;
    while (r1.norm() > threshold && i < maxIteration) {
        i++;
        z1 = M_inv_diag.array() * r1.array();
        const Scalar r1z1 = r1.dot(z1);
        RETURN_FALSE_IF(r0z0 <= Scalar(0) || r1z1 <= Scalar(0) || !std::isfinite(r0z0) || !std::isfinite(r1z1));
        const Scalar belta = r1z1 / r0z0;
        RETURN_FALSE_IF(!std::isfinite(belta));
        z0 = z1;
        r0z0 = r1z1;
        r0 = r1;
        p = belta * p + z1;
        w = A * p;
        pAw = p.dot(w);
        RETURN_FALSE_IF(pAw <= Scalar(0) || !std::isfinite(pAw));
        alpha = r1z1 / pAw;
        RETURN_FALSE_IF(!std::isfinite(alpha));
        x += alpha * p;
        r1 -= alpha * w;
        for (int32_t row = 0; row < size; ++row) {
            if (M_inv_diag(row) == static_cast<Scalar>(0)) {
                r1(row) = static_cast<Scalar>(0);
            }
        }
    }

    return x.allFinite() && r1.allFinite();
}

template <typename Scalar>
void Solver<Scalar>::EliminateDegeneracy(const TMat<Scalar> &A, TVec<Scalar> &x, bool normal_equation) {
    RETURN_IF(!options_.kEnableDegenerateElimination || x.rows() == 0);

    // Project onto observable Jacobian directions.
    if (!normal_equation) {
        Eigen::JacobiSVD<TMat<Scalar>> svd(A, Eigen::ComputeThinV);
        const auto &values = svd.singularValues();
        const Scalar threshold = options_.kMinEigenValueThresholdForDegenerateElimination;
        RETURN_IF(values.rows() == x.rows() && values.tail(1)(0) * values.tail(1)(0) > threshold);

        // Remove weak singular directions.
        TVec<Scalar> coefficients = svd.matrixV().transpose() * x;
        for (int32_t i = 0; i < values.rows(); ++i) {
            if (values(i) * values(i) <= threshold) {
                coefficients(i) = Scalar(0);
            }
        }
        x.noalias() = svd.matrixV() * coefficients;
        return;
    }

    // Reference: On Degeneracy of Optimization-based State Estimation Problems.pdf (There is typo in this paper.)
    // For Hx = b, which can be written as J.transpose() * J * dx = -J.transpose() * r. Actually we solve J * dx = -r.
    // Compute eigen value and vector of A.
    Eigen::SelfAdjointEigenSolver<TMat<Scalar>> solver(A);
    RETURN_IF(solver.info() != Eigen::Success);
    // Eigen values are sorted in increasing order. The smallest eigen value is at the first position.
    const auto &eigen_values = solver.eigenvalues();
    RETURN_IF(eigen_values(0) > options_.kMinEigenValueThresholdForDegenerateElimination);
    // Eigen vectors are sorted by eigen values as columns.
    const auto &eigen_vectors = solver.eigenvectors();
    const auto &matrix_f_inv = eigen_vectors;  // For eigen vectors matrix, transpose is equal to inverse.
    // Matrix f and matrix u are both rows of eigen vectors. So the inverse of them are cols of eigen vectors.
    // Select the directions of full-conditioned subspace.
    TMat<Scalar> matrix_u_inv = eigen_vectors;
    for (int32_t i = 0; i < matrix_u_inv.cols(); ++i) {
        if (eigen_values(i) < options_.kMinEigenValueThresholdForDegenerateElimination) {
            matrix_u_inv.col(i).setZero();
        }
    }
    // Compute the result projected into full-conditioned subspace.
    x = matrix_f_inv * matrix_u_inv.transpose() * x;
}

}  // namespace slam_solver
