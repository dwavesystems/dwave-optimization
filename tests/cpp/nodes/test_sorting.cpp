// Copyright 2025 D-Wave
//
//    Licensed under the Apache License, Version 2.0 (the "License");
//    you may not use this file except in compliance with the License.
//    You may obtain a copy of the License at
//
//        http://www.apache.org/licenses/LICENSE-2.0
//
//    Unless required by applicable law or agreed to in writing, software
//    distributed under the License is distributed on an "AS IS" BASIS,
//    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//    See the License for the specific language governing permissions and
//    limitations under the License.

#include <catch2/benchmark/catch_benchmark_all.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_range_equals.hpp>

#include "dwave-optimization/nodes/collections.hpp"
#include "dwave-optimization/nodes/constants.hpp"
#include "dwave-optimization/nodes/numbers.hpp"
#include "dwave-optimization/nodes/sorting.hpp"
#include "dwave-optimization/nodes/testing.hpp"

using Catch::Matchers::RangeEquals;

namespace dwave::optimization {

TEST_CASE("ArgSortNode") {
    auto graph = Graph();

    GIVEN("An integer constant node and an argsort node") {
        auto a_ptr = graph.emplace_node<ConstantNode>(std::vector{1.0, 5.0, 3.0, 2.0});

        auto argsort_ptr = graph.emplace_node<ArgSortNode>(a_ptr);

        graph.emplace_node<ArrayValidationNode>(argsort_ptr);

        CHECK(argsort_ptr->min() == 0.0);
        CHECK(argsort_ptr->max() == 3.0);

        WHEN("We initialize a state") {
            auto state = graph.initialize_state();

            THEN("The initial argsort state is correct") {
                CHECK_THAT(argsort_ptr->view(state), RangeEquals({0, 3, 2, 1}));
            }
        }
    }

    GIVEN("An integer node and an argsort node") {
        auto i_ptr = graph.emplace_node<IntegerNode>(5);

        auto argsort_ptr = graph.emplace_node<ArgSortNode>(i_ptr);

        graph.emplace_node<ArrayValidationNode>(argsort_ptr);

        WHEN("We initialize a state") {
            auto state = graph.empty_state();
            i_ptr->initialize_state(state, {1.0, 5.0, 3.0, 2.0, 7.0});
            graph.initialize_state(state);

            THEN("The initial argsort state is correct") {
                CHECK_THAT(argsort_ptr->view(state), RangeEquals({0, 3, 2, 1, 4}));
            }

            AND_WHEN("We make some changes to the integer node and propagate") {
                i_ptr->set_value(state, 1, 0.0);
                i_ptr->set_value(state, 2, 4.0);
                // i_ptr should now be [1.0, 0.0, 4.0, 2.0, 7.0]

                graph.propagate(state);

                THEN("The argsort state is correct") {
                    CHECK_THAT(argsort_ptr->view(state), RangeEquals({1, 0, 3, 2, 4}));
                }

                AND_WHEN("We commit, propagate, revert, mutate, and propagate again") {
                    graph.commit(state);
                    graph.propagate(state);  // No changes
                    graph.revert(state);

                    i_ptr->set_value(state, 0, 8.0);
                    // i_ptr should now be [8.0, 0.0, 4.0, 2.0, 7.0]
                    graph.propagate(state);

                    THEN("The argsort state is correct") {
                        CHECK_THAT(argsort_ptr->view(state), RangeEquals({1, 3, 2, 4, 0}));
                    }
                }
            }
        }

        WHEN("We initialize a state where the integer node has multiple duplicate values") {
            auto state = graph.empty_state();
            i_ptr->initialize_state(state, {1.0, 5.0, 1.0, 2.0, 5.0});
            graph.initialize_state(state);

            THEN("The argsort returns the stable ordering") {
                CHECK_THAT(argsort_ptr->view(state), RangeEquals({0, 2, 3, 1, 4}));
            }

            AND_WHEN("We make some changes and propagate") {
                i_ptr->set_value(state, 3, 1.0);
                i_ptr->set_value(state, 1, 0.0);
                i_ptr->set_value(state, 4, 0.0);
                // i_ptr should now be [1.0, 0.0, 1.0, 1.0, 0.0]

                graph.propagate(state);

                THEN("The argsort returns the stable ordering") {
                    CHECK_THAT(argsort_ptr->view(state), RangeEquals({1, 4, 0, 2, 3}));
                }
            }
        }
    }

    GIVEN("A dynamic set node") {
        auto set_ptr = graph.emplace_node<SetNode>(10);
        auto argsort_ptr = graph.emplace_node<ArgSortNode>(set_ptr);
        graph.emplace_node<ArrayValidationNode>(argsort_ptr);

        CHECK(argsort_ptr->sizeinfo().array_ptr == set_ptr);

        WHEN("We initialize a state") {
            auto state = graph.initialize_state();

            THEN("The argsort's state is empty like the set's") {
                CHECK(argsort_ptr->size(state) == 0);
                REQUIRE(argsort_ptr->ndim() == 1);
                CHECK(argsort_ptr->shape(state)[0] == 0);
            }

            AND_WHEN("We grow the set node and propagate") {
                set_ptr->assign(state, std::vector<double>{5, 9, 2, 6});
                graph.propagate(state);

                THEN("The argsort's state is correct") {
                    CHECK_THAT(argsort_ptr->view(state), RangeEquals({2, 0, 3, 1}));
                }

                AND_WHEN("We commit, shrink the set node a propagate") {
                    graph.commit(state);

                    set_ptr->shrink(state);
                    set_ptr->shrink(state);
                    // set should be [5, 9]
                    graph.propagate(state);

                    THEN("The argsort's state is correct") {
                        CHECK_THAT(argsort_ptr->view(state), RangeEquals({0, 1}));
                    }
                }

                AND_WHEN("We revert and propagate again") {
                    graph.revert(state);

                    set_ptr->assign(state, std::vector<double>{4, 8, 7, 2});
                    graph.propagate(state);

                    THEN("The argsort's state is correct") {
                        CHECK_THAT(argsort_ptr->view(state), RangeEquals({3, 0, 2, 1}));
                    }
                }
            }
        }
    }

    GIVEN("A dynamic array node and an argsort node") {
        auto arr_ptr =
            graph.emplace_node<DynamicArrayTestingNode>(std::initializer_list<ssize_t>{-1});
        auto argsort_ptr = graph.emplace_node<ArgSortNode>(arr_ptr);
        graph.emplace_node<ArrayValidationNode>(argsort_ptr);

        WHEN("We initialize a state") {
            auto state = graph.empty_state();
            arr_ptr->initialize_state(state, {5.0, 7.0, 6.0});
            graph.initialize_state(state);

            AND_WHEN("We set a value to itself, propagate, and revert") {
                // the array's diff now has an update with old == value
                arr_ptr->set(state, 1, 7.0);
                graph.propagate(state);
                graph.revert(state);

                AND_WHEN("We change another value and propagate") {
                    arr_ptr->set(state, 0, 8.0);
                    graph.propagate(state);

                    THEN("The argsort's state is correct") {
                        CHECK_THAT(argsort_ptr->view(state), RangeEquals({2, 1, 0}));
                    }
                }
            }
        }
    }

    SECTION("equality") {
        auto graph = Graph();

        auto* c0_ptr = graph.emplace_node<ConstantNode>(std::vector{0, 1, 2, 3});
        auto* c1_ptr = graph.emplace_node<ConstantNode>(std::vector{4, 5, 6, 7});

        Node* a_ptr = graph.emplace_node<ArgSortNode>(c0_ptr);
        Node* b_ptr = graph.emplace_node<ArgSortNode>(c0_ptr);
        Node* c_ptr = graph.emplace_node<ArgSortNode>(c1_ptr);

        CHECK(a_ptr->equal_to(*a_ptr));
        CHECK(a_ptr->equal_to(*b_ptr));
        CHECK(not a_ptr->equal_to(*c0_ptr));
        CHECK(not a_ptr->equal_to(*c_ptr));
    }

    SECTION("predecessor replacement") {
        auto graph = Graph();

        auto* c0_ptr = graph.emplace_node<ConstantNode>(std::vector{0, 1, 2, 3});
        auto* c1_ptr = graph.emplace_node<ConstantNode>(std::vector{7, 6, 5, 4});

        auto* argsort_ptr = graph.emplace_node<ArgSortNode>(c0_ptr);

        c1_ptr->take_successors(*c0_ptr);

        CHECK_THAT(argsort_ptr->predecessors(), RangeEquals({c1_ptr}));

        // Check against ArgSortNode constructed directly with desired predecessor,
        // though, min/max values do not change in this case
        auto* fresh_ptr = graph.emplace_node<ArgSortNode>(c1_ptr);
        CHECK_THAT(argsort_ptr->predecessors(), RangeEquals(fresh_ptr->predecessors()));
        CHECK(argsort_ptr->min() == fresh_ptr->min());
        CHECK(argsort_ptr->max() == fresh_ptr->max());

        auto state = graph.initialize_state();
        CHECK_THAT(argsort_ptr->view(state), RangeEquals({3, 2, 1, 0}));
    }

    SECTION("Predecessor replacement with dynamic size") {
        auto graph = Graph();

        auto* x0_ptr = graph.emplace_node<ListNode>(4, 0, 4);
        auto* x1_ptr = graph.emplace_node<ListNode>(5, 0, 5);

        auto* argsort_ptr = graph.emplace_node<ArgSortNode>(x0_ptr);

        x1_ptr->take_successors(*x0_ptr);

        CHECK_THAT(argsort_ptr->predecessors(), RangeEquals({x1_ptr}));

        THEN("SizeInfo is still valid") {
            // The size of argsort_ptr is the size of the predecessor
            CHECK(argsort_ptr->sizeinfo() == x1_ptr->sizeinfo());
        }

        // Check against ArgSortNode constructed directly with desired predecessor.
        // max value changes because although x0 and x1 have the same shape (-1,),
        // they have different SizeInfo::max
        auto* fresh_ptr = graph.emplace_node<ArgSortNode>(x1_ptr);
        CHECK_THAT(argsort_ptr->predecessors(), RangeEquals(fresh_ptr->predecessors()));
        CHECK(argsort_ptr->min() == fresh_ptr->min());
        CHECK(argsort_ptr->max() == fresh_ptr->max());
    }
}

}  // namespace dwave::optimization
