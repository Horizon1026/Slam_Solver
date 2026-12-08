#ifndef _GENERAL_GRAPH_OPTIMIZOR_SOLVER_LM_H_
#define _GENERAL_GRAPH_OPTIMIZOR_SOLVER_LM_H_

#include "solver.h"

#include "basic_type.h"

namespace slam_solver {

/* Class LM Solver Declaration. */
template <typename Scalar>
class SolverLm: public Solver<Scalar> {

public:
    struct SubOptions {
        Scalar kInitLambda = 1e-7;
        Scalar kMaxLambda = 1e32;
        Scalar kMinLambda = 1e-10;
    };

public:
    SolverLm(): Solver<Scalar>() {}
    virtual ~SolverLm() = default;

    virtual void ConstructIncrementalFunction() override;

    // Initialize solver init value with first incremental function and so on.
    virtual void InitializeSolver() override;

    // Jacobian/residual uses QR, or SVD when selected.
    // Solve Hx=b, or Jx=-r, in order to get delta parameters.
    virtual void SolveIncrementalFunction() override;

    // Check if one update step is valid.
    virtual bool IsUpdateValid(Scalar min_allowed_gain_rate = 0) override;

    // Reference for member variables.
    SubOptions &sub_options() { return sub_options_; }

    // Const reference for member variables.
    const SubOptions &sub_options() const { return sub_options_; }
    const Scalar &lambda() const { return lambda_; }
    const Scalar &gain_ratio() const { return gain_ratio_; }

private:
    void EliminateJacobianDegeneracy(const TMat<Scalar> &jacobian, TVec<Scalar> &increment) const;

    // Options for LM solver.
    SubOptions sub_options_;

    // Parameters of LM solver.
    Scalar lambda_ = 0;
    Scalar v_ = 0;
    Scalar gain_ratio_ = 0;

    // Parameters of schur complement.
    TVec<Scalar> reverse_dx_;
    TVec<Scalar> marg_bias_;
    TVec<Scalar> marg_dx_;
};

}  // namespace slam_solver

#endif  // end of _GENERAL_GRAPH_OPTIMIZOR_SOLVER_LM_H_
