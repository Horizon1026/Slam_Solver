#ifndef _GENERAL_GRAPH_OPTIMIZOR_SOLVER_H_
#define _GENERAL_GRAPH_OPTIMIZOR_SOLVER_H_

#include "graph.h"

#include "basic_type.h"

namespace slam_solver {

/* Class Solver Declaration. */
template <typename Scalar>
class Solver {

public:
    enum class LinearFunctionSolverType {
        kCholeskySolver = 0,
        kPcgSolver = 1,
        kQrSolver = 2,
        kSvdSolver = 3,
    };

    enum class TerminationType {
        kNotStarted = 0,
        kConverged = 1,
        kMaxIterations = 2,
        kTimeLimit = 3,
        kFailure = 4,
        kNoProgress = 5,
    };

    struct Options {
        int32_t kMaxIteration = 30;
        Scalar kMaxConvergedSquaredStepLength = 1e-6;
        Scalar kMaxPcgSolverCostDecreaseRate = 1e-6;
        Scalar kMaxPcgSolverConvergedResidual = 1e-6;
        bool kEnableReportEachIteration = true;
        bool kOnlyUseFirstEstimatedJacobian = false;
        bool kEnableDegenerateElimination = true;
        Scalar kMinEigenValueThresholdForDegenerateElimination = 1e-6;
        float kMaxCostTimeInSecond = 1.0f;
        LinearFunctionSolverType kLinearFunctionSolverType = LinearFunctionSolverType::kPcgSolver;
        bool kEnableJacobianScaling = true;
    };

public:
    Solver() = default;
    virtual ~Solver() = default;

    // Solve graph optimization problem.
    bool Solve();

    // Initialize solver init value with first incremental function and so on.
    virtual void InitializeSolver() = 0;

    // Construct the selected linear system.
    virtual void ConstructIncrementalFunction();

    // Solve Hx=b, or Jx=-r, in order to get delta parameters.
    virtual void SolveIncrementalFunction() = 0;

    // Update or rollback all vertices and prior.
    void UpdateParameters();
    void RollBackParameters();

    // Check if one update step is valid.
    virtual bool IsUpdateValid(Scalar min_allowed_gain_rate = 0) = 0;

    // Check if the iteration converged.
    bool IsConvergedAfterUpdate(int32_t iter);

    // Solve A x = b with scaling and degeneracy handling.
    bool SolveLinearSystem(const TMat<Scalar> &A, const TVec<Scalar> &b, TVec<Scalar> &x);

    // Compute the full increment with optional damping.
    bool ComputeLinearlizedIncrementalFunction(Scalar damp_lambda, TVec<Scalar> &increment);

    // Reference for member variables.
    Options &options() { return options_; }
    bool &incremental_function_valid() { return incremental_function_valid_; }
    Graph<Scalar> *&problem() { return problem_; }

    Scalar &cost_at_linearized_point() { return cost_at_linearized_point_; }
    Scalar &cost_at_latest_step() { return cost_at_latest_step_; }

    TVec<Scalar> &dx() { return dx_; }
    TVec<Scalar> &prior_bias_backup() { return prior_bias_backup_; }
    TVec<Scalar> &prior_residual_backup() { return prior_residual_backup_; }

    // Const reference for member variables.
    const Options &options() const { return options_; }
    const bool &incremental_function_valid() const { return incremental_function_valid_; }
    const bool &linear_solve_retryable() const { return linear_solve_retryable_; }
    TerminationType termination_type() const { return termination_type_; }
    const Graph<Scalar> *problem() const { return problem_; }

    const Scalar &cost_at_linearized_point() const { return cost_at_linearized_point_; }
    const Scalar &cost_at_latest_step() const { return cost_at_latest_step_; }

    const TVec<Scalar> &dx() const { return dx_; }
    const TVec<Scalar> &prior_bias_backup() const { return prior_bias_backup_; }
    const TVec<Scalar> &prior_residual_backup() const { return prior_residual_backup_; }

private:
    // Execute the selected linear solver method.
    bool SolveLinearSystemByMethod(const TMat<Scalar> &A, const TVec<Scalar> &b, TVec<Scalar> &x, bool normal_equation, bool preserve_rank = false);

    // Use PCG solver to solve linear system.
    bool SolvePcg(const TMat<Scalar> &A, const TVec<Scalar> &b, TVec<Scalar> &x);

    // Eliminate degeneracy of the linear system.
    void EliminateDegeneracy(const TMat<Scalar> &A, TVec<Scalar> &x, bool normal_equation);

private:
    bool incremental_function_valid_ = true;
    bool linear_solve_retryable_ = false;

    // General options for solver.
    Options options_;
    TerminationType termination_type_ = TerminationType::kNotStarted;

    // The graph optimization problem to be solved.
    Graph<Scalar> *problem_ = nullptr;

    // The summary of residual at linearized point.
    Scalar cost_at_linearized_point_ = 0;
    Scalar cost_at_latest_step_ = 0;

    // The increment of all parameters.
    TVec<Scalar> dx_;

    // Dense and sparse solve workspace.
    TVec<Scalar> dense_dx_;
    TVec<Scalar> sparse_rhs_;
    TVec<Scalar> sparse_dx_;

    // Backup for prior information.
    TVec<Scalar> prior_bias_backup_ = TVec3<Scalar>::Zero();
    TVec<Scalar> prior_residual_backup_ = TVec3<Scalar>::Zero();
};

}  // namespace slam_solver

#endif  // end of _GENERAL_GRAPH_OPTIMIZOR_SOLVER_H_
