# Solution sensitivities with PARTIAL_CONDENSING_DAQP: du_0/dp_global (adjoint and forward) at the solution of a
# Gauss-Newton SQP, against PARTIAL_CONDENSING_HPIPM. At the input bound, DAQP gives the exact (zero) derivative; with
# tau_min > 0 it smooths the derivative (not the solution).
import numpy as np
from acados_template import AcadosOcpSolver
from sensitivity_utils import export_parametric_ocp

N_HORIZON, FMAX, TAU_MIN = 20, 80.0, 1e-2
X0 = np.array([0.0, np.pi / 12, 0.0, 0.0])


def create_solvers(qp_solver: str, tau_mins):
    """a Gauss-Newton solver, and a sensitivity solver (exact Hessian) per tau_min"""
    solvers = []
    for k, tau_min in enumerate([None] + tau_mins):
        ocp = export_parametric_ocp(x0=X0, N_horizon=N_HORIZON, T_horizon=2.0*N_HORIZON/50, Fmax=FMAX,
                                    hessian_approx='GAUSS_NEWTON' if k == 0 else 'EXACT', qp_solver_ric_alg=0,
                                    with_parametric_constraint=True, with_nonlinear_constraint=True)
        ocp.solver_options.qp_solver = qp_solver
        ocp.solver_options.qp_solver_cond_N = N_HORIZON
        ocp.solver_options.tol = 1e-8
        ocp.solver_options.nlp_solver_max_iter = 200
        if tau_min is not None:
            ocp.solver_options.tau_min = tau_min
        ocp.model.name = f"pendulum_{qp_solver.split('_')[-1].lower()}_{k}"
        ocp.code_gen_options.code_export_directory = f'c_generated_code_{ocp.model.name}'
        ocp.code_gen_options.json_file = f'{ocp.model.name}.json'
        solvers.append(AcadosOcpSolver(ocp, verbose=False))
    return solvers


def gradients(solvers, x0: np.ndarray, p: float):
    """u_0 and, per sensitivity solver, du_0/dp (adjoint, checked against forward); None if the SQP does not
    converge"""
    nominal = solvers[0]
    nominal.reset()
    for s in solvers:
        s.set_p_global_and_precompute_dependencies(np.array([p]))
        s.set(0, "lbx", x0)
        s.set(0, "ubx", x0)
    if nominal.solve() != 0:
        return None
    grads = []
    for sens in solvers[1:]:
        sens.set_iterate(nominal.get_iterate(-1))
        if sens.setup_qp_matrices_and_factorize() not in (0, 2):
            raise Exception(f"setup_qp_matrices_and_factorize failed for {sens.ocp.model.name}")
        adj = np.ravel(sens.eval_adjoint_solution_sensitivity([], [(0, np.ones((1, 1)))]))[0]
        forw = np.ravel(sens.eval_solution_sensitivity([0], "p_global")['sens_u'][0])[0]
        if abs(adj - forw) > 1e-8*(1 + abs(adj)):
            raise Exception(f"adjoint {adj} and forward {forw} sensitivities differ ({sens.ocp.model.name})")
        grads.append(adj)
    return nominal.get(0, 'u').item(), grads


def main():
    daqp = create_solvers('PARTIAL_CONDENSING_DAQP', [0.0, TAU_MIN])
    hpipm = create_solvers('PARTIAL_CONDENSING_HPIPM', [0.0])
    rng = np.random.default_rng(0)
    compared = saturated = 0
    for k in range(20):
        x0, p = X0 + 0.1*rng.uniform(-1, 1, 4), rng.uniform(0.8, 1.5)
        rd, rh = gradients(daqp, x0, p), gradients(hpipm, x0, p)
        if rd is None or rh is None:
            continue
        (u, (g, g_smooth)), (u_h, (g_h,)) = rd, rh
        print(f"sample {k}: u0 {u: .6f}, du0/dp DAQP {g: .8e} (smoothed {g_smooth: .8e}), HPIPM {g_h: .8e}")
        if abs(u - u_h) > 1e-5*(1 + abs(u_h)):
            raise Exception(f"sample {k}: u0 of DAQP {u} and HPIPM {u_h} differ")
        if abs(u) > FMAX - 1e-6:  # at the bound: exactly zero
            saturated += 1
            if abs(g) > 1e-8:
                raise Exception(f"sample {k}: nonzero derivative {g} of u0 at its bound")
            continue
        if abs(g - g_h) > 1e-5*(1 + abs(g_h)) or abs(g_smooth - g) > 2e-2*(1 + abs(g)):
            raise Exception(f"sample {k}: du0/dp of DAQP {g} (smoothed {g_smooth}) and HPIPM {g_h} differ")
        compared += 1
    print(f"{compared} gradients agree with HPIPM ({saturated} samples with u0 at its bound)")
    if compared < 5:
        raise Exception("too few samples compared")


if __name__ == "__main__":
    main()
