from pytest import approx

from anastruct import LoadCase, LoadCombination, SystemElements

EI = 1.0e4
EA = 1.0e6
L = 4.0
g = 2.0  # kN/m


def simply_supported_beam():
    system = SystemElements(EI=EI, EA=EA)
    system.add_element([[0, 0], [L, 0]])
    system.add_support_hinged(1)
    system.add_support_roll(2)
    return system


def describe_dead_load():
    def context_method_on_the_system():
        system = simply_supported_beam()
        system.dead_load(1, g)
        system.solve()

        def it_results_in_correct_reactions():
            # R = gL/2 at both supports
            assert abs(system.reaction_forces[1].Fy) == approx(g * L / 2)
            assert abs(system.reaction_forces[2].Fy) == approx(g * L / 2)

        def it_results_in_correct_moment():
            # sagging moment gL^2/8 (the results are sampled at the mesh points)
            assert system.get_element_results(1)["Mmin"] == approx(
                -g * L**2 / 8, rel=1e-3
            )

        def it_is_the_same_as_g_in_add_element():
            reference = SystemElements(EI=EI, EA=EA)
            reference.add_element([[0, 0], [L, 0]], g=g)
            reference.add_support_hinged(1)
            reference.add_support_roll(2)
            reference.solve()
            assert system.reaction_forces[1].Fy == approx(
                reference.reaction_forces[1].Fy
            )

    def context_list_of_elements_and_negative_ids():
        system = SystemElements(EI=EI, EA=EA)
        system.add_element([[0, 0], [L / 2, 0]])
        system.add_element([[L / 2, 0], [L, 0]])
        system.add_support_hinged(1)
        system.add_support_roll(3)
        system.dead_load([1, -1], g)
        system.solve()

        def it_loads_every_element():
            assert abs(system.reaction_forces[1].Fy) == approx(g * L / 2)
            assert abs(system.reaction_forces[3].Fy) == approx(g * L / 2)

    def context_load_case():
        system = simply_supported_beam()
        lc = LoadCase("self-weight")
        lc.dead_load(1, g)
        system.apply_load_case(lc)
        system.solve()

        def it_results_in_correct_reactions():
            assert abs(system.reaction_forces[1].Fy) == approx(g * L / 2)

    def context_load_combination():
        factor = 1.35
        system = simply_supported_beam()
        lc = LoadCase("self-weight")
        lc.dead_load(1, g)
        combination = LoadCombination("ULS")
        combination.add_load_case(lc, factor)
        results = combination.solve(system)

        def it_applies_the_load_factor():
            assert abs(results["combination"].reaction_forces[1].Fy) == approx(
                factor * g * L / 2
            )
