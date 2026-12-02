#################################################################################
# WaterTAP Copyright (c) 2020-2024, The Regents of the University of California,
# through Lawrence Berkeley National Laboratory, Oak Ridge National Laboratory,
# National Renewable Energy Laboratory, and National Energy Technology
# Laboratory (subject to receipt of any required approvals from the U.S. Dept.
# of Energy). All rights reserved.
#
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license
# information, respectively. These files are also available online at the URL
# "https://github.com/watertap-org/watertap/"
#################################################################################
"""
POUNCE through PyNumero, the way Pyomo's "cyipopt" solver runs Ipopt.

The "pounce" solver from pyomo-pounce reads an .nl file, which cannot carry
an ExternalGreyBoxBlock. This solver evaluates the model in Python with
PyNumero and passes the callbacks to ``pounce.Problem``, whose interface
follows cyipopt's.
"""

import sys

import pyomo.environ as pyo
from pyomo.common.dependencies import attempt_import, numpy as np, numpy_available
from pyomo.common.modeling import unique_component_name
from pyomo.common.tee import capture_output
from pyomo.common.timing import TicTocTimer
from pyomo.opt import SolverResults, TerminationCondition
from pyomo.opt.results.solution import Solution
from pyomo.contrib.pynumero.algorithms.solvers.cyipopt_solver import (
    PyomoCyIpoptSolver,
    _ipopt_term_cond,
)
from pyomo.contrib.pynumero.interfaces.cyipopt_interface import (
    CyIpoptNLP,
    CyIpoptProblemInterface,
)
from pyomo.contrib.pynumero.interfaces.external_grey_box import ExternalGreyBoxBlock
from pyomo.contrib.pynumero.interfaces.pyomo_grey_box_nlp import (
    PyomoNLPWithGreyBoxBlocks,
)
from pyomo.contrib.pynumero.interfaces.pyomo_nlp import PyomoNLP

from idaes.logger import getLogger

pounce, pounce_available = attempt_import("pounce")

_log = getLogger("watertap.core")

# Statuses POUNCE returns when it stops during setup, before the first
# iteration. The returned x is then all zeros, not an iterate, so loading
# it would overwrite the model's initial point.
_SETUP_FAILURE_STATUSES = frozenset(
    (
        "Invalid_Option",
        "Invalid_Problem_Definition",
        "Not_Enough_Degrees_Of_Freedom",
        "Insufficient_Memory",
    )
)


class _SkipCyIpoptProblemInit(CyIpoptProblemInterface):
    # CyIpoptProblemInterface.__init__ creates a cyipopt.Problem (and requires
    # cyipopt). Here the object is only handed to POUNCE as problem_obj, so
    # skip that and just mark it initialized.
    def __init__(self):
        self._problem_initialized = True


class _PounceNLPCallbacks(CyIpoptNLP, _SkipCyIpoptProblemInit):
    """CyIpoptNLP's evaluation callbacks, without a cyipopt.Problem.

    POUNCE treats an exception raised by a callback as a failed evaluation
    and cuts back the step, as Ipopt does for CyIpoptEvaluationError.
    """


@pyo.SolverFactory.register(
    "cypounce",
    doc="The POUNCE NLP solver through PyNumero (supports ExternalGreyBoxBlock)",
)
class PyomoCyPounceSolver(PyomoCyIpoptSolver):

    CONFIG = PyomoCyIpoptSolver.CONFIG()

    def available(self, exception_flag=False):
        return bool(numpy_available and pounce_available)

    def version(self):
        return tuple(
            int(v) if v.isdigit() else v for v in pounce.__version__.split(".")
        )

    def solve(self, model, **kwds):
        config = self.config(kwds, preserve_implicit=True)

        if not isinstance(model, pyo.Block):
            raise ValueError(
                "PyomoCyPounceSolver.solve(model): model must be a Pyomo Block"
            )
        if config.halt_on_evaluation_error:
            raise ValueError(
                "halt_on_evaluation_error=True is not supported by cypounce: "
                "POUNCE treats an evaluation error as a failed step"
            )

        grey_box_blocks = list(
            model.component_data_objects(ExternalGreyBoxBlock, active=True)
        )
        # an NLP needs an objective; add one temporarily if there is none
        n_obj = len(list(model.component_data_objects(pyo.Objective, active=True)))
        for gbb in grey_box_blocks:
            if gbb.get_external_model().has_objective():
                n_obj += 1
        if n_obj == 0:
            objective = model.add_component(
                unique_component_name(model, "_obj"), pyo.Objective(expr=0.0)
            )
        try:
            if grey_box_blocks:
                nlp = PyomoNLPWithGreyBoxBlocks(model)
            else:
                nlp = PyomoNLP(model)
        finally:
            if n_obj == 0:
                model.del_component(objective)

        callbacks = _PounceNLPCallbacks(
            nlp, intermediate_callback=config.intermediate_callback
        )
        nx = len(callbacks.x_lb())
        ng = len(callbacks.g_lb())
        problem = pounce.Problem(
            n=nx,
            m=ng,
            problem_obj=callbacks,
            lb=callbacks.x_lb(),
            ub=callbacks.x_ub(),
            cl=callbacks.g_lb(),
            cu=callbacks.g_ub(),
        )

        obj_scaling, x_scaling, g_scaling = callbacks.scaling_factors()
        if any(s is not None for s in (obj_scaling, x_scaling, g_scaling)):
            problem.set_problem_scaling(
                1.0 if obj_scaling is None else obj_scaling,
                np.ones(nx) if x_scaling is None else x_scaling,
                np.ones(ng) if g_scaling is None else g_scaling,
            )

        # has_hessian_support was added in Pyomo 6.10; earlier versions of the
        # cyipopt solver do not switch to limited-memory, so neither do we
        has_hessian_support = getattr(nlp, "has_hessian_support", lambda: True)
        if grey_box_blocks and not has_hessian_support():
            hessian_approx = config.options.get("hessian_approximation", None)
            if hessian_approx is not None and hessian_approx.value() == "exact":
                _log.warning(
                    "'hessian_approximation' option is set to 'exact', but at"
                    " least one grey box model does not support Hessians."
                    " Overriding this option with"
                    " hessian_approximation='limited-memory'."
                )
            config.options["hessian_approximation"] = "limited-memory"

        for k, v in config.options.items():
            problem.add_option(k, v)

        timer = TicTocTimer()
        with capture_output(sys.stdout if config.tee else None, capture_fd=True):
            x, info = problem.solve(callbacks.x_init())
        wall_time = timer.toc(None)

        results = SolverResults()
        if info["status_msg"] in _SETUP_FAILURE_STATUSES:
            _log.warning(
                f"cypounce: POUNCE stopped before iterating ({info['status_msg']}); "
                "no solution was loaded and the model values are unchanged"
            )
        elif config.load_solutions:
            nlp.set_primals(x)
            nlp.set_duals(info["mult_g"])
            nlp.load_state_into_pyomo(
                bound_multipliers=(info["mult_x_L"], info["mult_x_U"])
            )
        else:
            soln = Solution()
            sm = nlp.symbol_map
            soln.variable.update(
                (sm.getSymbol(v), {"Value": j, "ipopt_zL_out": zl, "ipopt_zU_out": zu})
                for v, j, zl, zu in zip(
                    nlp.get_pyomo_variables(), x, info["mult_x_L"], info["mult_x_U"]
                )
            )
            soln.constraint.update(
                (sm.getSymbol(c), {"Dual": j})
                for c, j in zip(nlp.get_pyomo_constraints(), info["mult_g"])
            )
            model.solutions.add_symbol_map(sm)
            results._smap_id = id(sm)
            results.solution.insert(soln)

        results.problem.name = model.name
        obj = next(model.component_data_objects(pyo.Objective, active=True), None)
        if obj is not None:
            results.problem.sense = obj.sense
            if obj.sense == pyo.minimize:
                results.problem.upper_bound = info["obj_val"]
            else:
                results.problem.lower_bound = info["obj_val"]
        results.problem.number_of_objectives = 1
        results.problem.number_of_constraints = ng
        results.problem.number_of_variables = nx
        results.problem.number_of_binary_variables = 0
        results.problem.number_of_integer_variables = 0
        results.problem.number_of_continuous_variables = nx

        results.solver.name = "cypounce"
        results.solver.return_code = info["status"]
        results.solver.message = info["status_msg"]
        results.solver.wallclock_time = wall_time
        results.solver.termination_condition = _ipopt_term_cond.get(
            info["status_msg"], TerminationCondition.unknown
        )
        results.solver.status = TerminationCondition.to_solver_status(
            results.solver.termination_condition
        )

        if config.return_nlp:
            return results, nlp
        return results
