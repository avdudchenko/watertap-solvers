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
Check that cypounce-watertap solves reaktoro-pse grey-box models.

Runs reaktoro-pse's simple_desalination example unchanged, with its
cyipopt-watertap solver swapped for cypounce-watertap, and compares the
results to the values reaktoro-pse's own example test expects.

Skipped unless reaktoro-pse and pounce are installed.
"""
import pytest
import pyomo.environ as pyo

import watertap_solvers
from watertap_solvers import CyPounceWaterTAP

reaktoro_pse = pytest.importorskip("reaktoro_pse")
from reaktoro_pse.core.util_classes import cyipopt_solver as rkt_solver_module
from reaktoro_pse.examples import simple_desalination

pytestmark = pytest.mark.skipif(
    not CyPounceWaterTAP().available(exception_flag=False),
    reason="pounce not available",
)


@pytest.fixture
def pounce_solvers(monkeypatch):
    """Make the example build cypounce-watertap instead of cyipopt-watertap.

    reaktoro-pse's helper sets all its usual options; only the linear solver
    changes, from its default mumps to feral, which every POUNCE build has.
    """
    created = []
    real_helper = rkt_solver_module.get_cyipopt_watertap_solver

    def get_pounce_solver(solver=None, options=None):
        s = watertap_solvers.get_solver("cypounce-watertap", options=options)
        created.append(s)
        return s

    def pounce_helper(**kwds):
        kwds["linear_solver"] = "feral"
        return real_helper(**kwds)

    monkeypatch.setattr(rkt_solver_module, "get_solver", get_pounce_solver)
    monkeypatch.setattr(
        simple_desalination, "get_cyipopt_watertap_solver", pounce_helper
    )
    return created


@pytest.mark.integration
@pytest.mark.parametrize(
    "hess_type",
    [
        "ZeroHessian",
        "GaussNewton",
        "LBFGS",
        "BFGS",
        "BFGS_damp",
        "BFGS_ipopt",
    ],
)
def test_simple_desalination_with_cypounce(pounce_solvers, hess_type):
    # the example asserts optimal termination of every solve
    m = simple_desalination.main(hess_type=hess_type)

    # initialization solve + optimization solve, both with POUNCE
    assert len(pounce_solvers) == 2
    assert all(type(s) is CyPounceWaterTAP for s in pounce_solvers)

    # expected values from reaktoro-pse's test_examples.py::test_desal
    assert pyo.value(
        m.desal_properties[("scalingTendency", "Gypsum")]
    ) == pytest.approx(0.604051223942643, rel=1e-3)
    assert pyo.value(m.desal_properties[("osmoticPressure", "H2O")]) == pytest.approx(
        1548396.415543, rel=1e-1
    )
    assert pyo.value(m.desal_properties[("pH", None)]) == pytest.approx(
        6.284055, rel=1e-3
    )
    assert pyo.value(m.water_recovery) == pytest.approx(0.899999, rel=1e-3)
    assert pyo.value(m.acid_addition) == pytest.approx(0.003043, rel=1e-3)
