import math

import numpy as np
from pytest import approx, raises

from anastruct import SystemElements
from anastruct.basic import FEMException
from anastruct.fem.system_components.solver import det_linear_buckling

EI = 1810.0
EA = 460000.0
L = 6.0


def _beam(left: str, right: str, axial: float = 0.0, n: int = 12) -> SystemElements:
    ss = SystemElements()
    xs = np.linspace(0, L, n + 1)
    for a, b in zip(xs[:-1], xs[1:]):
        ss.add_element([[a, 0], [b, 0]], EA=EA, EI=EI)
    for node, support in ((1, left), (n + 1, right)):
        if support == "fixed":
            ss.add_support_fixed(node)
        else:
            ss.add_support_roll(node, direction=2)
    ss.q_load(q=-5.0, element_id=list(range(1, n + 1)), direction="element")
    if axial:
        ss.point_load(n + 1, Fx=axial)
    return ss


def _cantilever() -> SystemElements:
    # EA = 1000, EI = l = 1. Loaded in x and y, so every free degree of freedom is
    # displaced.
    ss = SystemElements(EA=1000.0, EI=1.0)
    ss.add_element([[0, 0], [1, 0]])
    ss.add_support_fixed(1)
    ss.point_load(2, Fx=1.0, Fy=-1.0)
    ss.solve()
    return ss


def _sway_portal(n: int) -> SystemElements:
    # Steel portal frame in N and mm, 4 m high and 6 m wide, each member split into n
    # elements. Pinned bases and a hinge at each end of the beam: it can sway freely.
    ss = SystemElements(EA=210e3 * 5e3, EI=210e3 * 8e7)
    corners = [(0.0, 0.0), (0.0, 4000.0), (6000.0, 4000.0), (6000.0, 0.0)]
    for member, (start, end) in enumerate(zip(corners[:-1], corners[1:])):
        points = np.linspace(start, end, n + 1)
        for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
            spring = {}
            if member == 1 and i == 0:
                spring[1] = 0.0
            if member == 1 and i == n - 1:
                spring[2] = 0.0
            ss.add_element([a, b], spring=spring or None)
    ss.add_support_hinged(1)
    ss.add_support_hinged(ss.id_last_node)
    ss.point_load(2, Fx=10e3)
    return ss


def describe_validate():
    # validate() checks that k - diag(max(min_eigen, rel_tol * k_ii)) is positive
    # definite with a Cholesky factorisation

    def it_rejects_a_mechanism():
        # two rollers: nothing stops the beam sliding along its axis
        with raises(FEMException, match="StabilityError"):
            _beam("roller", "roller", n=1).solve()

    def it_rejects_a_mechanism_with_stiff_members():
        # The rounding noise in the zero eigenvalue grows with the stiffness, and here
        # it is well above min_eigen = 1e-9
        with raises(FEMException, match="StabilityError"):
            _sway_portal(20).solve()

    def it_compares_the_smallest_eigenvalue_with_min_eigen():
        # Cantilever with EI = l = 1: the bending stiffness at the free end is
        # [[12, 6], [6, 4]], whose smallest eigenvalue is 8 - sqrt(52) = 0.789.
        ss = _cantilever()
        assert ss.validate(min_eigen=0.75)
        assert not ss.validate(min_eigen=0.8)

    def it_compares_each_degree_of_freedom_with_its_own_stiffness():
        # Scaled by its diagonal, the bending stiffness of the same cantilever is
        # [[1, c], [c, 1]] with c = 6 / sqrt(12 * 4), so its smallest eigenvalue is
        # 1 - sqrt(3) / 2 = 0.134. Scaling by the axial stiffness EA = 1000 instead
        # would reject both.
        ss = _cantilever()
        assert ss.validate(rel_tol=0.13)
        assert not ss.validate(rel_tol=0.14)


def describe_solve():
    def it_rejects_extreme_displacements():
        # A truss square without a diagonal. validate() is skipped for models with
        # truss elements, so this is caught by its displacements instead.
        ss = SystemElements(EA=1e6)
        ss.add_truss_element([[0, 0], [0, 4]])
        ss.add_truss_element([[0, 4], [4, 4]])
        ss.add_truss_element([[4, 4], [4, 0]])
        ss.add_support_hinged(1)
        ss.add_support_hinged(4)
        ss.point_load(2, Fx=1e3)
        with raises(AssertionError, match="exceed 1e6"):
            ss.solve()


def describe_buckling_factor():
    # The buckling factor is found from the symmetric form of the eigenproblem,
    # using the Cholesky factor of k0

    def it_matches_the_euler_load_of_a_fixed_pinned_member():
        # N_cr = π²EI / (0.6992 L)²
        n_cr = math.pi**2 * EI / (0.6992 * L) ** 2
        ss = _beam("fixed", "roller", axial=-100.0, n=24)
        assert det_linear_buckling(ss) == approx(n_cr / 100.0, rel=2e-3)
