from pytest import approx

from anastruct import SystemElements

EI = 1.0e4
EA = 1.0e6
q = 10.0  # kN/m, downwards


def three_elements():
    # A line of three 4 m elements: nodes 1 to 4 at x = 0, 4, 8, 12
    system = SystemElements(EI=EI, EA=EA)
    for i in range(3):
        system.add_element([[4 * i, 0], [4 * i + 4, 0]])
    return system


def describe_remove_element():
    def context_first_element_removed():
        # Node 1 disappears, so the remaining node ids are 2, 3 and 4.
        # The 8 m propped cantilever that is left has the closed-form solution
        # M_fixed = qL^2/8, R_fixed = 5qL/8, R_roller = 3qL/8.
        L = 8.0
        system = three_elements()
        system.remove_element(1)
        system.add_support_fixed(2)
        system.add_support_roll(4)
        system.q_load(-q, [2, 3])
        system.solve()

        def it_keeps_the_ids_of_the_remaining_nodes():
            assert sorted(system.node_map) == [2, 3, 4]

        def it_results_in_correct_reactions():
            assert abs(system.reaction_forces[2].Tz) == approx(q * L**2 / 8)
            assert abs(system.reaction_forces[2].Fy) == approx(5 * q * L / 8)
            assert abs(system.reaction_forces[4].Fy) == approx(3 * q * L / 8)

        def it_results_in_the_same_deflection_as_a_model_without_the_gap():
            reference = SystemElements(EI=EI, EA=EA)
            reference.add_element([[4, 0], [8, 0]])
            reference.add_element([[8, 0], [12, 0]])
            reference.add_support_fixed(1)
            reference.add_support_roll(3)
            reference.q_load(-q, [1, 2])
            reference.solve()
            assert system.get_node_displacements(3)["uy"] == approx(
                reference.get_node_displacements(2)["uy"]
            )

    def context_spring_support_and_point_load_after_a_gap():
        system = three_elements()
        system.remove_element(1)
        system.add_support_fixed(2)
        system.add_support_spring(4, translation=2, k=2.0e3)
        system.point_load(3, Fy=-5.0)
        system.solve()

        def it_results_in_the_same_solution_as_a_model_without_the_gap():
            reference = SystemElements(EI=EI, EA=EA)
            reference.add_element([[4, 0], [8, 0]])
            reference.add_element([[8, 0], [12, 0]])
            reference.add_support_fixed(1)
            reference.add_support_spring(3, translation=2, k=2.0e3)
            reference.point_load(2, Fy=-5.0)
            reference.solve()
            assert system.reaction_forces[2].Tz == approx(
                reference.reaction_forces[1].Tz
            )
            assert system.get_node_displacements(4)["uy"] == approx(
                reference.get_node_displacements(3)["uy"]
            )

    def context_element_added_after_a_gap():
        system = three_elements()
        system.remove_element(1)
        new_id = system.add_element([[12, 0], [16, 0]])

        def it_gives_the_new_point_a_new_node_id():
            assert sorted(system.node_map) == [2, 3, 4, 5]
            assert system.element_map[new_id].node_id1 == 4
            assert system.element_map[new_id].node_id2 == 5

        def it_results_in_the_same_solution_as_a_model_without_the_gap():
            system.add_support_fixed(2)
            system.add_support_roll(5)
            system.q_load(-q, [2, 3, new_id])
            system.solve()

            reference = three_elements()
            reference.add_support_fixed(1)
            reference.add_support_roll(4)
            reference.q_load(-q, [1, 2, 3])
            reference.solve()
            assert system.reaction_forces[2].Tz == approx(
                reference.reaction_forces[1].Tz
            )
            assert system.reaction_forces[5].Fy == approx(
                reference.reaction_forces[4].Fy
            )

    def context_middle_element_removed_and_added_again():
        system = three_elements()
        system.remove_element(2)
        system.add_element([[4, 0], [8, 0]])  # between the same two nodes again
        system.add_support_fixed(1)
        system.add_support_roll(4)
        system.q_load(-q, [1, 3, 4])
        system.solve()

        def it_results_in_the_same_solution_as_the_original_model():
            reference = three_elements()
            reference.add_support_fixed(1)
            reference.add_support_roll(4)
            reference.q_load(-q, [1, 2, 3])
            reference.solve()
            assert system.reaction_forces[1].Tz == approx(
                reference.reaction_forces[1].Tz
            )
            assert system.get_node_displacements(2)["uy"] == approx(
                reference.get_node_displacements(2)["uy"]
            )
