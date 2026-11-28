# Solution sensitivities with PARTIAL_CONDENSING_DAQP against PARTIAL_CONDENSING_HPIPM: the gradient of u_0 w.r.t.
# p_global (the mass), adjoint and forward, at the solution of a Gauss-Newton SQP, with the exact Hessian for the
# sensitivities. DAQP differentiates the KKT system of the working set of the solution: where u_0 is not at its bound
# it agrees with HPIPM, and at the bound it gives the exact (zero) derivative instead of a barrier-smoothed one.
# With tau_min > 0 on the sensitivity solver, DAQP smooths the derivative (not the solution): close to the exact one
# for small tau_min.
import numpy as np
from acados_template import AcadosOcpSolver
from sensitivity_utils import export_parametric_ocp

N_HORIZON = 20
FMAX = 80.0
X0 = np.array([0.0, np.pi / 12, 0.0, 0.0])


TAU_MIN = 1e-2


def create_solvers(qp_solver: str, smoothed: bool = False):
    solvers = []
    for hessian_approx in ['GAUSS_NEWTON', 'EXACT'] + (['EXACT'] if smoothed else []):
        ocp = export_parametric_ocp(x0=X0, N_horizon=N_HORIZON, T_horizon=2.0*N_HORIZON/50, Fmax=FMAX,
                                    hessian_approx=hessian_approx, qp_solver_ric_alg=0,
                                    with_parametric_constraint=True, with_nonlinear_constraint=True)
        ocp.solver_options.qp_solver = qp_solver
        ocp.solver_options.qp_solver_cond_N = N_HORIZON
        ocp.solver_options.tol = 1e-8
        ocp.solver_options.nlp_solver_max_iter = 200
        if len(solvers) == 2:  # (the smoothed sensitivity solver)
            ocp.solver_options.tau_min = TAU_MIN
        ocp.model.name = f"pendulum_{qp_solver.split('_')[-1].lower()}_{hessian_approx.lower()}" + ("_smoothed" if len(solvers) == 2 else "")
        ocp.code_gen_options.code_export_directory = f'c_generated_code_{ocp.model.name}'
        ocp.code_gen_options.json_file = f'{ocp.model.name}.json'
        solvers.append(AcadosOcpSolver(ocp, verbose=False))
    return solvers


def gradient(solvers, x0: np.ndarray, p: float):
    """u_0 and its gradient w.r.t. p_global (adjoint and forward, per sensitivity solver), or None if the SQP does not
    converge"""
    nominal, sens_solvers = solvers[0], solvers[1:]
    nominal.reset()
    for s in solvers:
        s.set_p_global_and_precompute_dependencies(np.array([p]))
    nominal.set(0, "lbx", x0)
    nominal.set(0, "ubx", x0)
    if nominal.solve() != 0:
        return None
    grads = []
    for sens in sens_solvers:
        sens.set_iterate(nominal.get_iterate(-1))
        sens.set(0, "lbx", x0)
        sens.set(0, "ubx", x0)
        if sens.setup_qp_matrices_and_factorize() not in (0, 2):
            raise Exception(f"setup_qp_matrices_and_factorize failed for {sens.acados_ocp.model.name}")
        adj = np.ravel(sens.eval_adjoint_solution_sensitivity([], [(0, np.ones((1, 1)))]))[0]
        forw = np.ravel(sens.eval_solution_sensitivity([0], "p_global")['sens_u'][0])[0]
        grads += [adj, forw]
    return (nominal.get(0, 'u').item(), *grads)


def main():
    daqp = create_solvers('PARTIAL_CONDENSING_DAQP', smoothed=True)
    hpipm = create_solvers('PARTIAL_CONDENSING_HPIPM')
    rng = np.random.default_rng(0)
    compared = saturated = 0
    for k in range(20):
        x0 = X0 + 0.1*rng.uniform(-1, 1, 4)
        p = rng.uniform(0.8, 1.5)
        rd, rh = gradient(daqp, x0, p), gradient(hpipm, x0, p)
        if rd is None or rh is None:
            continue
        (u_d, adj_d, forw_d, adj_s, forw_s), (u_h, adj_h, forw_h) = rd, rh
        print(f"sample {k}: u0 {u_d: .6f}, du0/dp DAQP {adj_d: .8e} (forward {forw_d: .8e}), HPIPM {adj_h: .8e}, "
              f"DAQP smoothed {adj_s: .8e}")
        if abs(u_d - u_h) > 1e-5*(1 + abs(u_h)):
            raise Exception(f"sample {k}: u0 of DAQP {u_d} and HPIPM {u_h} differ")
        if abs(adj_d - forw_d) > 1e-8*(1 + abs(adj_d)) or abs(adj_s - forw_s) > 1e-8*(1 + abs(adj_s)):
            raise Exception(f"sample {k}: adjoint and forward sensitivities of DAQP differ")
        if abs(u_d) > FMAX - 1e-6:
            saturated += 1
            if abs(adj_d) > 1e-8:
                raise Exception(f"sample {k}: nonzero derivative {adj_d} of u0 at its bound")
            continue
        if abs(adj_d - adj_h) > 1e-5*(1 + abs(adj_h)):
            raise Exception(f"sample {k}: du0/dp of DAQP {adj_d} and HPIPM {adj_h} differ")
        if abs(adj_s - adj_d) > 2e-2*(1 + abs(adj_d)):
            raise Exception(f"sample {k}: smoothed du0/dp {adj_s} far from the exact {adj_d} (tau_min {TAU_MIN})")
        compared += 1
    print(f"{compared} gradients agree with HPIPM ({saturated} samples with u0 at its bound)")
    if compared < 5:
        raise Exception("too few samples compared")


if __name__ == "__main__":
    main()
