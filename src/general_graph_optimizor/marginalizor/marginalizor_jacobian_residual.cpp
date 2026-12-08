#include "marginalizor.h"

#include "slam_operations.h"

#include "cmath"

namespace slam_solver {

template <typename Scalar>
bool Marginalizor<Scalar>::MarginalizeJacobianAndResidual(const std::vector<Vertex<Scalar> *> &vertices) {
    reverse_hessian_.resize(0, 0);
    reverse_bias_.resize(0);

    // Marginalize sparse vertices in information.
    RETURN_FALSE_IF(!problem_->MarginalizeSparseVerticesInJacobianAndResidual(reverse_jacobian_, reverse_residual_));
    for (const auto vertex: vertices) {
        RETURN_FALSE_IF(!MoveMatrixColumnsNeedMarginalization(reverse_jacobian_, vertex->ColIndex(), vertex->GetIncrementDimension()));
    }
    const int32_t reverse = problem_->full_size_of_dense_vertices() - size_of_vertices_need_marge_;
    const int32_t marg = size_of_vertices_need_marge_;
    TMat<Scalar> prior_jacobian;
    TVec<Scalar> prior_residual;
    RETURN_FALSE_IF(!CreatePriorInformationByQr(reverse_jacobian_, reverse_residual_, reverse, marg, prior_jacobian, prior_residual));

    // H/b and (J_p^T)^+ are compatibility caches; QR uses only J/r.
    const TMat<Scalar> prior_hessian = prior_jacobian.transpose() * prior_jacobian;
    const TVec<Scalar> prior_bias = -prior_jacobian.transpose() * prior_residual;
    TMat<Scalar> prior_jacobian_t_inv = TMat<Scalar>::Zero(prior_jacobian.rows(), reverse);
    if (reverse > 0) {
        Eigen::CompleteOrthogonalDecomposition<TMat<Scalar>> cod;
        cod.setThreshold(Scalar(0));
        cod.compute(prior_jacobian.transpose());
        prior_jacobian_t_inv = cod.solve(TMat<Scalar>::Identity(reverse, reverse));
    }
    RETURN_FALSE_IF(!prior_hessian.allFinite() || !prior_bias.allFinite() || !prior_jacobian_t_inv.allFinite());
    problem_->prior_hessian() = prior_hessian;
    problem_->prior_bias() = prior_bias;
    problem_->prior_jacobian() = prior_jacobian;
    problem_->prior_jacobian_t_inv() = prior_jacobian_t_inv;
    problem_->prior_residual() = prior_residual;
    return true;
}

template <typename Scalar>
bool Marginalizor<Scalar>::MarginalizeJacobianAndResidual(TMat<Scalar> &jacobian, TVec<Scalar> &residual, uint32_t col_index, uint32_t dimension) {
    if (jacobian.rows() != residual.rows() || !jacobian.allFinite() || !residual.allFinite()) {
        return false;
    }
    TMat<Scalar> sorted_jacobian = jacobian;
    if (!MoveMatrixColumnsNeedMarginalization(sorted_jacobian, col_index, dimension)) {
        return false;
    }
    TMat<Scalar> prior_jacobian;
    TVec<Scalar> prior_residual;
    if (!CreatePriorInformationByQr(sorted_jacobian, residual, jacobian.cols() - dimension, dimension, prior_jacobian, prior_residual)) {
        return false;
    }
    reverse_jacobian_ = prior_jacobian;
    reverse_residual_ = prior_residual;
    jacobian = prior_jacobian;
    residual = prior_residual;
    return true;
}

template <typename Scalar>
bool Marginalizor<Scalar>::CreatePriorInformationByQr(const TMat<Scalar> &jacobian, const TVec<Scalar> &residual, int32_t reverse_size, int32_t marge_size,
                                                      TMat<Scalar> &prior_jacobian, TVec<Scalar> &prior_residual) const {
    const Scalar tolerance = problem_ ? problem_->options().kJacobianResidualRankTolerance : Eigen::NumTraits<Scalar>::dummy_precision();
    if (reverse_size < 0 || marge_size < 0 || reverse_size + marge_size != jacobian.cols() || jacobian.rows() != residual.rows() || !jacobian.allFinite() ||
        !residual.allFinite() || !std::isfinite(tolerance) || tolerance < Scalar(0) || tolerance >= Scalar(1)) {
        return false;
    }
    const bool marg_at_back = options_.kSortDirection == SortMargedVerticesDirection::kSortAtBack;
    const int32_t marg_col = marg_at_back ? reverse_size : 0;
    const int32_t reverse_col = marg_at_back ? 0 : marge_size;
    TMat<Scalar> rhs(jacobian.rows(), reverse_size + 1);
    rhs.leftCols(reverse_size) = jacobian.middleCols(reverse_col, reverse_size);
    rhs.rightCols(1) = residual;

    // Q^T [J_m P | J_r | r] = [R C d; 0 J_p r_p].
    if (marge_size > 0 && jacobian.rows() > 0) {
        Eigen::ColPivHouseholderQR<TMat<Scalar>> qr;
        qr.setThreshold(tolerance);
        qr.compute(jacobian.middleCols(marg_col, marge_size));
        const int32_t rank = qr.rank();
        const TMat<Scalar> transformed = qr.householderQ().adjoint() * rhs;
        rhs = transformed.bottomRows(jacobian.rows() - rank);
    }

    // J_p = [R_r P_r^T; 0], r_p = [d_r; ||e_r||].
    const auto compress_prior = [&]() {
        int32_t rank = 0;
        TMat<Scalar> factor(0, reverse_size);
        TVec<Scalar> transformed_residual = rhs.rightCols(1);
        if (reverse_size > 0 && rhs.rows() > 0) {
            Eigen::ColPivHouseholderQR<TMat<Scalar>> qr;
            qr.setThreshold(tolerance);
            qr.compute(rhs.leftCols(reverse_size));
            rank = qr.rank();
            transformed_residual = qr.householderQ().adjoint() * rhs.rightCols(1);
            factor = TMat<Scalar>(qr.matrixR().template triangularView<Eigen::Upper>()).topRows(rank) * qr.colsPermutation().transpose();
        }
        prior_jacobian.setZero(rank + 1, reverse_size);
        prior_residual.setZero(rank + 1);
        if (rank > 0) {
            prior_jacobian.topRows(rank) = factor;
            prior_residual.head(rank) = transformed_residual.head(rank);
        }
        prior_residual(rank) = transformed_residual.tail(transformed_residual.rows() - rank).stableNorm();
    };
    compress_prior();
    return prior_jacobian.allFinite() && prior_residual.allFinite();
}

template <typename Scalar>
bool Marginalizor<Scalar>::MoveMatrixColumnsNeedMarginalization(TMat<Scalar> &jacobian, uint32_t col_index, uint32_t dimension) {
    if (col_index > jacobian.cols() || dimension > jacobian.cols() - col_index) {
        return false;
    }
    const int32_t index = static_cast<int32_t>(col_index);
    const int32_t dim = static_cast<int32_t>(dimension);
    const int32_t size = jacobian.cols();
    if (dim == 0) {
        return true;
    }
    const TMat<Scalar> moved_cols = jacobian.middleCols(index, dim);
    switch (options_.kSortDirection) {
        // [J_r J_m | r]
        case SortMargedVerticesDirection::kSortAtBack: {
            const TMat<Scalar> shifted_cols = jacobian.rightCols(size - index - dim);
            jacobian.middleCols(index, shifted_cols.cols()) = shifted_cols;
            jacobian.rightCols(dim) = moved_cols;
            break;
        }
        // [J_m J_r | r]
        case SortMargedVerticesDirection::kSortAtFront:
        default: {
            const TMat<Scalar> shifted_cols = jacobian.leftCols(index);
            jacobian.middleCols(dim, index) = shifted_cols;
            jacobian.leftCols(dim) = moved_cols;
            break;
        }
    }
    return true;
}

template <typename Scalar>
bool Marginalizor<Scalar>::DiscardPriorInformationInJacobianAndResidual(TMat<Scalar> &jacobian, TVec<Scalar> &residual, uint32_t col_index,
                                                                        uint32_t dimension) {
    if (jacobian.rows() != residual.rows() || col_index > jacobian.cols() || dimension > jacobian.cols() - col_index || !jacobian.allFinite() ||
        !residual.allFinite()) {
        return false;
    }
    const int32_t index = static_cast<int32_t>(col_index);
    const int32_t dim = static_cast<int32_t>(dimension);
    const TMat<Scalar> tail = jacobian.rightCols(jacobian.cols() - index - dim);
    jacobian.middleCols(index, tail.cols()) = tail;
    jacobian.conservativeResize(jacobian.rows(), jacobian.cols() - dim);
    return true;
}

template bool Marginalizor<float>::MarginalizeJacobianAndResidual(const std::vector<Vertex<float> *> &);
template bool Marginalizor<double>::MarginalizeJacobianAndResidual(const std::vector<Vertex<double> *> &);
template bool Marginalizor<float>::MarginalizeJacobianAndResidual(TMat<float> &, TVec<float> &, uint32_t, uint32_t);
template bool Marginalizor<double>::MarginalizeJacobianAndResidual(TMat<double> &, TVec<double> &, uint32_t, uint32_t);
template bool Marginalizor<float>::CreatePriorInformationByQr(const TMat<float> &, const TVec<float> &, int32_t, int32_t, TMat<float> &, TVec<float> &) const;
template bool Marginalizor<double>::CreatePriorInformationByQr(const TMat<double> &, const TVec<double> &, int32_t, int32_t, TMat<double> &,
                                                               TVec<double> &) const;
template bool Marginalizor<float>::MoveMatrixColumnsNeedMarginalization(TMat<float> &, uint32_t, uint32_t);
template bool Marginalizor<double>::MoveMatrixColumnsNeedMarginalization(TMat<double> &, uint32_t, uint32_t);
template bool Marginalizor<float>::DiscardPriorInformationInJacobianAndResidual(TMat<float> &, TVec<float> &, uint32_t, uint32_t);
template bool Marginalizor<double>::DiscardPriorInformationInJacobianAndResidual(TMat<double> &, TVec<double> &, uint32_t, uint32_t);

}  // namespace slam_solver
