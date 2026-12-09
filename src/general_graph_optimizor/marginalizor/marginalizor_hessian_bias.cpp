#include "marginalizor.h"

#include "slam_log_reporter.h"
#include "slam_operations.h"

namespace slam_solver {

template <typename Scalar>
bool Marginalizor<Scalar>::MarginalizeHessianAndBias(const std::vector<Vertex<Scalar> *> &vertices) {
    reverse_jacobian_.resize(0, 0);
    reverse_residual_.resize(0);

    // Marginalize sparse vertices in information.
    reverse_hessian_ = problem_->hessian();
    reverse_bias_ = problem_->bias();
    RETURN_FALSE_IF(!problem_->MarginalizeSparseVerticesInHessianAndBias(Scalar(0), reverse_hessian_, reverse_bias_));

    // Move the matrix block which needs to be marginalized to the bound of hessian.
    for (const auto vertex: vertices) {
        RETURN_FALSE_IF(!MoveMatrixBlocksNeedMarginalization(reverse_hessian_, reverse_bias_, vertex->ColIndex(), vertex->GetIncrementDimension()));
    }
    // Create information by schur complement.
    const int32_t reverse = problem_->full_size_of_dense_vertices() - size_of_vertices_need_marge_;
    CreatePriorInformation(reverse, size_of_vertices_need_marge_);
    return true;
}

template <typename Scalar>
bool Marginalizor<Scalar>::Marginalize(TMat<Scalar> &hessian, TVec<Scalar> &bias, uint32_t row_index, uint32_t dimension) {
    RETURN_FALSE_IF(hessian.rows() != hessian.cols() || hessian.rows() != bias.rows());

    // Move the matrix block which needs to be marginalized to the bound of hessian.
    RETURN_FALSE_IF(!MoveMatrixBlocksNeedMarginalization(hessian, bias, row_index, dimension));

    // Only create prior hessian and bias. Store them in reverse_hessian/bias.
    const int32_t reverse = hessian.rows() - dimension;
    const int32_t marg = dimension;
    CreatePriorInformationOnlyHessianAndBias(hessian, bias, reverse, marg);

    // Generate output.
    hessian = reverse_hessian_;
    bias = reverse_bias_;

    return true;
}

// Create prior information, and store them in graph problem.
template <typename Scalar>
void Marginalizor<Scalar>::CreatePriorInformation(int32_t reverse_size, int32_t marge_size) {
    switch (options_.kSortDirection) {
        // [ Hrr Hrm ] [ br ]
        // [ Hmr Hmm ] [ bm ]
        case SortMargedVerticesDirection::kSortAtBack: {
            const auto Hrr = reverse_hessian_.block(0, 0, reverse_size, reverse_size);
            const auto Hrm = reverse_hessian_.block(0, reverse_size, reverse_size, marge_size);
            const auto Hmr = reverse_hessian_.block(reverse_size, 0, marge_size, reverse_size);
            const TMat<Scalar> Hmm = 0.5 * (reverse_hessian_.block(reverse_size, reverse_size, marge_size, marge_size) +
                                            reverse_hessian_.block(reverse_size, reverse_size, marge_size, marge_size).transpose());
            const auto br = reverse_bias_.head(reverse_size);
            const auto bm = reverse_bias_.tail(marge_size);

            ComputePriorBySchurComplement(Hrr, Hrm, Hmr, Hmm, br, bm);
            break;
        }

        // [ Hmm Hmr ] [ bm ]
        // [ Hrm Hrr ] [ br ]
        case SortMargedVerticesDirection::kSortAtFront:
        default: {
            const auto Hrr = reverse_hessian_.block(marge_size, marge_size, reverse_size, reverse_size);
            const auto Hrm = reverse_hessian_.block(marge_size, 0, reverse_size, marge_size);
            const auto Hmr = reverse_hessian_.block(0, marge_size, marge_size, reverse_size);
            const TMat<Scalar> Hmm =
                0.5 * (reverse_hessian_.block(0, 0, marge_size, marge_size) + reverse_hessian_.block(0, 0, marge_size, marge_size).transpose());
            const auto br = reverse_bias_.tail(reverse_size);
            const auto bm = reverse_bias_.head(marge_size);

            ComputePriorBySchurComplement(Hrr, Hrm, Hmr, Hmm, br, bm);
            break;
        }
    }
}

// Create prior information, but only hessian and bias.
template <typename Scalar>
void Marginalizor<Scalar>::CreatePriorInformationOnlyHessianAndBias(const TMat<Scalar> &hessian, const TVec<Scalar> &bias, int32_t reverse_size,
                                                                    int32_t marge_size) {
    switch (options_.kSortDirection) {
        // [ Hrr Hrm ] [ br ]
        // [ Hmr Hmm ] [ bm ]
        case SortMargedVerticesDirection::kSortAtBack: {
            const auto Hrr = hessian.block(0, 0, reverse_size, reverse_size);
            const auto Hrm = hessian.block(0, reverse_size, reverse_size, marge_size);
            const auto Hmr = hessian.block(reverse_size, 0, marge_size, reverse_size);
            const TMat<Scalar> Hmm = 0.5 * (hessian.block(reverse_size, reverse_size, marge_size, marge_size) +
                                            hessian.block(reverse_size, reverse_size, marge_size, marge_size).transpose());
            const auto br = bias.head(reverse_size);
            const auto bm = bias.tail(marge_size);

            SchurComplement(Hrr, Hrm, Hmr, Hmm, br, bm, reverse_hessian_, reverse_bias_);
            break;
        }

        // [ Hmm Hmr ] [ bm ]
        // [ Hrm Hrr ] [ br ]
        case SortMargedVerticesDirection::kSortAtFront:
        default: {
            const auto Hrr = hessian.block(marge_size, marge_size, reverse_size, reverse_size);
            const auto Hrm = hessian.block(marge_size, 0, reverse_size, marge_size);
            const auto Hmr = hessian.block(0, marge_size, marge_size, reverse_size);
            const TMat<Scalar> Hmm = 0.5 * (hessian.block(0, 0, marge_size, marge_size) + hessian.block(0, 0, marge_size, marge_size).transpose());
            const auto br = bias.tail(reverse_size);
            const auto bm = bias.head(marge_size);

            SchurComplement(Hrr, Hrm, Hmr, Hmm, br, bm, reverse_hessian_, reverse_bias_);
            break;
        }
    }
}

// Compute prior information with schur complement.
template <typename Scalar>
void Marginalizor<Scalar>::ComputePriorBySchurComplement(Eigen::Ref<const TMat<Scalar>> Hrr, Eigen::Ref<const TMat<Scalar>> Hrm,
                                                         Eigen::Ref<const TMat<Scalar>> Hmr, Eigen::Ref<const TMat<Scalar>> Hmm,
                                                         Eigen::Ref<const TVec<Scalar>> br, Eigen::Ref<const TVec<Scalar>> bm) {
    RETURN_IF(this->problem() == nullptr);
    auto &prior_hessian = this->problem()->prior_hessian();
    auto &prior_bias = this->problem()->prior_bias();
    auto &prior_jacobian = this->problem()->prior_jacobian();
    auto &prior_jacobian_t_inv = this->problem()->prior_jacobian_t_inv();
    auto &prior_residual = this->problem()->prior_residual();

    // Compute schur complement.
    SchurComplement(Hrr, Hrm, Hmr, Hmm, br, bm, prior_hessian, prior_bias);

    // Decompose prior hessian matrix and bias vector.
    DecomposeHessianAndBias(prior_hessian, prior_bias, prior_jacobian, prior_residual, prior_jacobian_t_inv);
}

// Eliminate the marginalized Hessian block.
template <typename Scalar>
void Marginalizor<Scalar>::SchurComplement(Eigen::Ref<const TMat<Scalar>> Hrr, Eigen::Ref<const TMat<Scalar>> Hrm, Eigen::Ref<const TMat<Scalar>> Hmr,
                                           Eigen::Ref<const TMat<Scalar>> Hmm, Eigen::Ref<const TVec<Scalar>> br, Eigen::Ref<const TVec<Scalar>> bm,
                                           TMat<Scalar> &hessian, TVec<Scalar> &bias) const {
    // Compute the elimination product.
    TMat<Scalar> Hmm_inv = slam_utility::Utility::Inverse(Hmm);
    TMat<Scalar> Hrm_Hmm_inv = Hrm * Hmm_inv;

    // Evaluate aliased inputs before assignment.
    hessian = (Hrr - Hrm_Hmm_inv * Hmr).eval();
    bias = (br - Hrm_Hmm_inv * bm).eval();
}

// Decompose hessian and bias to be jacobian and residual.
template <typename Scalar>
void Marginalizor<Scalar>::DecomposeHessianAndBias(TMat<Scalar> &hessian, TVec<Scalar> &bias, TMat<Scalar> &jacobian, TVec<Scalar> &residual,
                                                   TMat<Scalar> &jacobian_t_inv) {
    // Decompose prior hessian matrix.
    const auto symmetric_hessian = static_cast<Scalar>(0.5) * (hessian + hessian.transpose());
    Eigen::SelfAdjointEigenSolver<TMat<Scalar>> saes(symmetric_hessian);
    const auto S = (saes.eigenvalues().array() > kZeroFloat).select(saes.eigenvalues().array(), 0).matrix();
    const auto S_inv = (saes.eigenvalues().array() > kZeroFloat).select(saes.eigenvalues().array().inverse(), 0).matrix();

    // Cache eigenvalue square roots.
    const TVec<Scalar> S_sqrt = S.cwiseSqrt();
    const TVec<Scalar> S_inv_sqrt = S_inv.cwiseSqrt();

    // Calculate prior information, store them in graph problem.
    const auto eigen_vectors = saes.eigenvectors().transpose();
    jacobian_t_inv = S_inv_sqrt.asDiagonal() * eigen_vectors;
    residual = -jacobian_t_inv * bias;
    jacobian = S_sqrt.asDiagonal() * eigen_vectors;
    hessian = jacobian.transpose() * jacobian;
    // Project bias onto the same retained eigenspace as the Hessian and residual.
    bias = -jacobian.transpose() * residual;
}

// Discard specified cols and rows of hessian and bias.
template <typename Scalar>
bool Marginalizor<Scalar>::DiscardPriorInformation(TMat<Scalar> &hessian, TVec<Scalar> &bias, uint32_t row_index, uint32_t dimension) {
    RETURN_FALSE_IF(hessian.rows() != hessian.cols() || hessian.rows() != bias.rows());
    RETURN_FALSE_IF(row_index + dimension > hessian.rows());

    // If elements to be discarded is right-bottom rows and cols, resize directly.
    const uint32_t size = hessian.rows() - dimension;
    if (row_index + dimension == hessian.rows()) {
        hessian.conservativeResize(size, size);
        bias.conservativeResize(size, 1);
        return true;
    }

    // Move rows to be discarded to the bottom of hessian matrix.
    const TMat<Scalar> temp_rows = hessian.block(row_index + dimension, 0, hessian.rows() - row_index - dimension, hessian.cols());
    hessian.block(row_index, 0, temp_rows.rows(), temp_rows.cols()) = temp_rows;
    const TMat<Scalar> temp_cols = hessian.block(0, row_index + dimension, hessian.rows(), hessian.cols() - row_index - dimension);
    hessian.block(0, row_index, temp_cols.rows(), temp_cols.cols()) = temp_cols;
    hessian.conservativeResize(size, size);

    // Ditto bias vector.
    const TVec<Scalar> temp_tail = bias.segment(row_index + dimension, bias.rows() - row_index - dimension);
    bias.segment(row_index, temp_tail.rows()) = temp_tail;
    bias.conservativeResize(size, 1);

    return true;
}

// Move the matrix block which needs to be margnalized to the bound of matrix.
template <typename Scalar>
bool Marginalizor<Scalar>::MoveMatrixBlocksNeedMarginalization(TMat<Scalar> &hessian, TVec<Scalar> &bias, uint32_t row_index, uint32_t dimension) {
    RETURN_FALSE_IF(row_index + dimension > hessian.rows());

    const int32_t size = static_cast<int32_t>(hessian.rows());
    const int32_t idx = static_cast<int32_t>(row_index);
    const int32_t dim = static_cast<int32_t>(dimension);

    switch (options_.kSortDirection) {
        // [ Hrr Hrm ] [ br ]
        // [ Hmr Hmm ] [ bm ]
        case SortMargedVerticesDirection::kSortAtBack: {
            // Move rows to be discarded to the bottom of hessian matrix.
            const TMat<Scalar> temp_rows = hessian.block(idx, 0, dim, size);
            const TMat<Scalar> temp_bottom_rows = hessian.block(idx + dim, 0, size - dim - idx, size);
            hessian.block(size - dim, 0, temp_rows.rows(), temp_rows.cols()).noalias() = temp_rows;
            hessian.block(idx, 0, temp_bottom_rows.rows(), temp_bottom_rows.cols()).noalias() = temp_bottom_rows;
            // Move rows to be discarded to the right of hessian matrix.
            const TMat<Scalar> temp_cols = hessian.block(0, idx, size, dim);
            const TMat<Scalar> temp_right_cols = hessian.block(0, idx + dim, size, size - dim - idx);
            hessian.block(0, size - dim, temp_cols.rows(), temp_cols.cols()).noalias() = temp_cols;
            hessian.block(0, idx, temp_right_cols.rows(), temp_right_cols.cols()).noalias() = temp_right_cols;
            // Move rows to be discarded to the bottom of bias vector.
            const TVec<Scalar> temp_bias = bias.segment(idx, dim);
            const TVec<Scalar> temp_bias_tail = bias.segment(idx + dim, size - dim - idx);
            bias.segment(size - dim, temp_bias.rows()).noalias() = temp_bias;
            bias.segment(idx, temp_bias_tail.rows()).noalias() = temp_bias_tail;

            break;
        }

        // [ Hmm Hmr ] [ bm ]
        // [ Hrm Hrr ] [ br ]
        case SortMargedVerticesDirection::kSortAtFront:
        default: {
            // Move rows to be discarded to the top of hessian matrix.
            const TMat<Scalar> temp_rows = hessian.block(idx, 0, dim, size);
            const TMat<Scalar> temp_top_rows = hessian.block(0, 0, idx, size);
            hessian.block(dim, 0, temp_top_rows.rows(), temp_top_rows.cols()).noalias() = temp_top_rows;
            hessian.block(0, 0, temp_rows.rows(), temp_rows.cols()).noalias() = temp_rows;
            // Move rows to be discarded to the left of hessian matrix.
            const TMat<Scalar> temp_cols = hessian.block(0, idx, size, dim);
            const TMat<Scalar> temp_left_cols = hessian.block(0, 0, size, idx);
            hessian.block(0, dim, temp_left_cols.rows(), temp_left_cols.cols()).noalias() = temp_left_cols;
            hessian.block(0, 0, temp_cols.rows(), temp_cols.cols()).noalias() = temp_cols;
            // Move rows to be discarded to the top of bias vector.
            const TVec<Scalar> temp_bias = bias.segment(idx, dim);
            const TVec<Scalar> temp_bias_head = bias.segment(0, idx);
            bias.segment(dim, temp_bias_head.rows()).noalias() = temp_bias_head;
            bias.segment(0, temp_bias.rows()).noalias() = temp_bias;

            break;
        }
    }

    return true;
}

template bool Marginalizor<float>::MarginalizeHessianAndBias(const std::vector<Vertex<float> *> &);
template bool Marginalizor<double>::MarginalizeHessianAndBias(const std::vector<Vertex<double> *> &);
template bool Marginalizor<float>::Marginalize(TMat<float> &, TVec<float> &, uint32_t, uint32_t);
template bool Marginalizor<double>::Marginalize(TMat<double> &, TVec<double> &, uint32_t, uint32_t);
template void Marginalizor<float>::CreatePriorInformation(int32_t, int32_t);
template void Marginalizor<double>::CreatePriorInformation(int32_t, int32_t);
template void Marginalizor<float>::CreatePriorInformationOnlyHessianAndBias(const TMat<float> &, const TVec<float> &, int32_t, int32_t);
template void Marginalizor<double>::CreatePriorInformationOnlyHessianAndBias(const TMat<double> &, const TVec<double> &, int32_t, int32_t);
template void Marginalizor<float>::ComputePriorBySchurComplement(Eigen::Ref<const TMat<float>>, Eigen::Ref<const TMat<float>>, Eigen::Ref<const TMat<float>>,
                                                                 Eigen::Ref<const TMat<float>>, Eigen::Ref<const TVec<float>>, Eigen::Ref<const TVec<float>>);
template void Marginalizor<double>::ComputePriorBySchurComplement(Eigen::Ref<const TMat<double>>, Eigen::Ref<const TMat<double>>,
                                                                  Eigen::Ref<const TMat<double>>, Eigen::Ref<const TMat<double>>,
                                                                  Eigen::Ref<const TVec<double>>, Eigen::Ref<const TVec<double>>);
template void Marginalizor<float>::SchurComplement(Eigen::Ref<const TMat<float>>, Eigen::Ref<const TMat<float>>, Eigen::Ref<const TMat<float>>,
                                                   Eigen::Ref<const TMat<float>>, Eigen::Ref<const TVec<float>>, Eigen::Ref<const TVec<float>>, TMat<float> &,
                                                   TVec<float> &) const;
template void Marginalizor<double>::SchurComplement(Eigen::Ref<const TMat<double>>, Eigen::Ref<const TMat<double>>, Eigen::Ref<const TMat<double>>,
                                                    Eigen::Ref<const TMat<double>>, Eigen::Ref<const TVec<double>>, Eigen::Ref<const TVec<double>>,
                                                    TMat<double> &, TVec<double> &) const;
template void Marginalizor<float>::DecomposeHessianAndBias(TMat<float> &, TVec<float> &, TMat<float> &, TVec<float> &, TMat<float> &);
template void Marginalizor<double>::DecomposeHessianAndBias(TMat<double> &, TVec<double> &, TMat<double> &, TVec<double> &, TMat<double> &);
template bool Marginalizor<float>::DiscardPriorInformation(TMat<float> &, TVec<float> &, uint32_t, uint32_t);
template bool Marginalizor<double>::DiscardPriorInformation(TMat<double> &, TVec<double> &, uint32_t, uint32_t);
template bool Marginalizor<float>::MoveMatrixBlocksNeedMarginalization(TMat<float> &, TVec<float> &, uint32_t, uint32_t);
template bool Marginalizor<double>::MoveMatrixBlocksNeedMarginalization(TMat<double> &, TVec<double> &, uint32_t, uint32_t);

}  // namespace slam_solver
