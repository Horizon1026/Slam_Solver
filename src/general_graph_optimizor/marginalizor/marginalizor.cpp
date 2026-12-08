#include "marginalizor.h"

#include "slam_log_reporter.h"
#include "slam_operations.h"

#include "algorithm"

namespace slam_solver {

/* Class Marginalizor Definition. */
template <typename Scalar>
bool Marginalizor<Scalar>::Marginalize(std::vector<Vertex<Scalar> *> &vertices) {
    RETURN_FALSE_IF(problem_ == nullptr);

    std::vector<Vertex<Scalar> *> sorted_vertices = vertices;
    for (uint32_t i = 0; i < sorted_vertices.size(); ++i) {
        const auto vertex = sorted_vertices[i];
        RETURN_FALSE_IF(vertex == nullptr ||
                        std::find(problem_->dense_vertices().begin(), problem_->dense_vertices().end(), vertex) == problem_->dense_vertices().end());
        RETURN_FALSE_IF(std::find(sorted_vertices.begin(), sorted_vertices.begin() + i, vertex) != sorted_vertices.begin() + i);
    }

    // Sort all vertices, determine their location in incremental function.
    problem_->SortVertices(false);
    std::sort(sorted_vertices.begin(), sorted_vertices.end(), [&](const auto lhs, const auto rhs) {
        return options_.kSortDirection == SortMargedVerticesDirection::kSortAtBack ? lhs->ColIndex() > rhs->ColIndex() : lhs->ColIndex() < rhs->ColIndex();
    });

    // Linearize the non-linear problem, construct incremental function.
    RETURN_FALSE_IF(!ConstructInformation());

    // Statis full size of vertices need to be marged.
    size_of_vertices_need_marge_ = 0;
    for (const auto vertex: sorted_vertices) {
        size_of_vertices_need_marge_ += vertex->GetIncrementDimension();
    }
    switch (problem_->options().kLinearSystemType) {
        case Graph<Scalar>::LinearSystemType::kHessianBias:
            return MarginalizeHessianAndBias(sorted_vertices);
        case Graph<Scalar>::LinearSystemType::kJacobianResidual:
            return MarginalizeJacobianAndResidual(sorted_vertices);
        default:
            return false;
    }
}

// Construct information.
template <typename Scalar>
bool Marginalizor<Scalar>::ConstructInformation() {
    cost_of_problem_ = problem_->ComputeResidualForAllEdges();
    problem_->ComputeJacobiansForAllEdges();
    return problem_->ConstructIncrementalFunction();
}

/* Specialized Template Class Declaration. */
template class Marginalizor<float>;
template class Marginalizor<double>;

}  // namespace slam_solver
