#ifndef _GENERAL_GRAPH_OPTIMIZOR_MARGINALIZOR_H_
#define _GENERAL_GRAPH_OPTIMIZOR_MARGINALIZOR_H_

#include "graph.h"
#include "vertex.h"

#include "basic_type.h"
#include "slam_basic_math.h"
#include "slam_log_reporter.h"

#include "vector"

namespace slam_solver {

/* Class Marginalizor Declaration. */
template <typename Scalar>
class Marginalizor {

public:
    enum class SortMargedVerticesDirection : uint8_t {
        kSortAtFront = 0,
        kSortAtBack = 1,
    };

    struct Options {
        SortMargedVerticesDirection kSortDirection = SortMargedVerticesDirection::kSortAtFront;
    };

public:
    Marginalizor() = default;
    virtual ~Marginalizor() = default;

    // Marginalize graph optimization problem.
    bool Marginalize(std::vector<Vertex<Scalar> *> &vertices);
    bool Marginalize(TMat<Scalar> &hessian, TVec<Scalar> &bias, uint32_t row_index, uint32_t dimension);
    bool MarginalizeJacobianAndResidual(TMat<Scalar> &jacobian, TVec<Scalar> &residual, uint32_t col_index, uint32_t dimension);

    // Decompose hessian and bias to be jacobian and residual.
    void DecomposeHessianAndBias(TMat<Scalar> &hessian, TVec<Scalar> &bias, TMat<Scalar> &jacobian, TVec<Scalar> &residual, TMat<Scalar> &jacobian_t_inv);

    // Discard specified cols and rows of hessian and bias.
    bool DiscardPriorInformation(TMat<Scalar> &hessian, TVec<Scalar> &bias, uint32_t row_index, uint32_t dimension);
    bool DiscardPriorInformationInJacobianAndResidual(TMat<Scalar> &jacobian, TVec<Scalar> &residual, uint32_t col_index, uint32_t dimension);

    // Reference for member variables.
    Options &options() { return options_; }
    Graph<Scalar> *&problem() { return problem_; }
    Scalar &cost_of_problem() { return cost_of_problem_; }
    TMat<Scalar> &reverse_hessian() { return reverse_hessian_; }
    TVec<Scalar> &reverse_bias() { return reverse_bias_; }
    TMat<Scalar> &reverse_jacobian() { return reverse_jacobian_; }
    TVec<Scalar> &reverse_residual() { return reverse_residual_; }

    // Const reference for member variables.
    const Options &options() const { return options_; }
    const Graph<Scalar> *problem() const { return problem_; }
    const Scalar &cost_of_problem() const { return cost_of_problem_; }
    const TMat<Scalar> &reverse_hessian() const { return reverse_hessian_; }
    const TVec<Scalar> &reverse_bias() const { return reverse_bias_; }
    const TMat<Scalar> &reverse_jacobian() const { return reverse_jacobian_; }
    const TVec<Scalar> &reverse_residual() const { return reverse_residual_; }

private:
    // Construct information.
    bool ConstructInformation();

    // Marginalize sparse vertices and selected dense vertices.
    bool MarginalizeHessianAndBias(const std::vector<Vertex<Scalar> *> &vertices);
    bool MarginalizeJacobianAndResidual(const std::vector<Vertex<Scalar> *> &vertices);

    // Create prior information, decompose hessian and bias, and store them in graph problem.
    void CreatePriorInformation(int32_t reverse_size, int32_t marge_size);

    // Create prior information, but only hessian and bias.
    void CreatePriorInformationOnlyHessianAndBias(const TMat<Scalar> &hessian, const TVec<Scalar> &bias, int32_t reverse_size, int32_t marge_size);

    // Compute the Schur prior from block views.
    void ComputePriorBySchurComplement(Eigen::Ref<const TMat<Scalar>> Hrr, Eigen::Ref<const TMat<Scalar>> Hrm, Eigen::Ref<const TMat<Scalar>> Hmr,
                                       Eigen::Ref<const TMat<Scalar>> Hmm, Eigen::Ref<const TVec<Scalar>> br, Eigen::Ref<const TVec<Scalar>> bm);

    // Do schur complement.
    void SchurComplement(Eigen::Ref<const TMat<Scalar>> Hrr, Eigen::Ref<const TMat<Scalar>> Hrm, Eigen::Ref<const TMat<Scalar>> Hmr,
                         Eigen::Ref<const TMat<Scalar>> Hmm, Eigen::Ref<const TVec<Scalar>> br, Eigen::Ref<const TVec<Scalar>> bm, TMat<Scalar> &hessian,
                         TVec<Scalar> &bias) const;

    // Move the matrix block which needs to be margnalized to the bound of matrix.
    bool MoveMatrixBlocksNeedMarginalization(TMat<Scalar> &hessian, TVec<Scalar> &bias, uint32_t row_index, uint32_t dimension);
    bool MoveMatrixColumnsNeedMarginalization(TMat<Scalar> &jacobian, uint32_t col_index, uint32_t dimension);

    // Q^T [J_m P | J_r | r] = [R C d; 0 J_p r_p].
    bool CreatePriorInformationByQr(const TMat<Scalar> &jacobian, const TVec<Scalar> &residual, int32_t reverse_size, int32_t marge_size,
                                    TMat<Scalar> &prior_jacobian, TVec<Scalar> &prior_residual) const;

private:
    // General options for marginalizor.
    Options options_;

    // The graph optimization problem to be marged.
    Graph<Scalar> *problem_ = nullptr;
    Scalar cost_of_problem_ = 0.0;

    // The size of vertices needing to be marged.
    int32_t size_of_vertices_need_marge_ = 0;

    // Parameters of schur complement.
    TMat<Scalar> reverse_hessian_;
    TVec<Scalar> reverse_bias_;
    TMat<Scalar> reverse_jacobian_;
    TVec<Scalar> reverse_residual_;
};

}  // namespace slam_solver

#endif  // end of _GENERAL_GRAPH_OPTIMIZOR_MARGINALIZOR_H_
