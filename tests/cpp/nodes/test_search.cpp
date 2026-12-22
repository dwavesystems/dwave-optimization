// Copyright 2026 D-Wave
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

#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_range_equals.hpp>

#include "dwave-optimization/array.hpp"
#include "dwave-optimization/graph.hpp"
#include "dwave-optimization/nodes/constants.hpp"
#include "dwave-optimization/nodes/manipulation.hpp"
#include "dwave-optimization/nodes/numbers.hpp"
#include "dwave-optimization/nodes/search.hpp"
#include "dwave-optimization/nodes/testing.hpp"

using Catch::Matchers::RangeEquals;

namespace dwave::optimization {

TEST_CASE("ArgMaxNode") {
    auto graph = Graph();

    GIVEN("A two-dimensional constant array") {
        // [[1, 2, 3],
        //  [4, 5, 6]]
        auto* c_ptr = graph.emplace_node<ConstantNode>(
            std::vector<double>{1, 2, 3, 4, 5, 6}, std::vector<ssize_t>{2, 3}
        );

        WHEN("We construct an argmax node without specifying an axis") {
            auto* argmax_ptr = graph.emplace_node<ArgMaxNode>(c_ptr, std::nullopt);

            THEN("The output is a scalar index into the flattened array") {
                CHECK(argmax_ptr->ndim() == 0);
                CHECK(argmax_ptr->size() == 1);
                CHECK(argmax_ptr->sizeinfo() == SizeInfo(1));
                CHECK(argmax_ptr->integral());
                CHECK(argmax_ptr->min() == 0.0);
                CHECK(argmax_ptr->max() == 5.0);
                CHECK_FALSE(argmax_ptr->axis().has_value());
            }

            AND_WHEN("We initialize a state") {
                auto state = graph.initialize_state();

                THEN("The argmax node state is the index of the largest value") {
                    CHECK_THAT(argmax_ptr->view(state), RangeEquals({5.0}));
                }
            }
        }

        WHEN("We construct an argmax node along the first axis") {
            auto* argmax_ptr = graph.emplace_node<ArgMaxNode>(c_ptr, 0);

            THEN("The output contains one index per column") {
                CHECK_THAT(argmax_ptr->shape(), RangeEquals({3}));
                CHECK(argmax_ptr->size() == 3);
                CHECK(argmax_ptr->sizeinfo() == SizeInfo(3));
                CHECK(argmax_ptr->min() == 0.0);
                CHECK(argmax_ptr->max() == 1.0);
                CHECK(argmax_ptr->axis() == std::optional<ssize_t>{0});
            }

            AND_WHEN("We initialize a state") {
                auto state = graph.initialize_state();

                THEN("The argmax node state contains the index of the max value for each column") {
                    CHECK_THAT(argmax_ptr->view(state), RangeEquals({1.0, 1.0, 1.0}));
                }
            }
        }

        WHEN("We specify the last axis using a negative index") {
            auto* argmax_ptr = graph.emplace_node<ArgMaxNode>(c_ptr, -1);

            THEN("The axis is normalized and the output contains one index per row") {
                CHECK_THAT(argmax_ptr->shape(), RangeEquals({2}));
                CHECK(argmax_ptr->size() == 2);
                CHECK(argmax_ptr->sizeinfo() == SizeInfo(2));
                CHECK(argmax_ptr->min() == 0.0);
                CHECK(argmax_ptr->max() == 2.0);
                CHECK(argmax_ptr->axis() == std::optional<ssize_t>{1});
            }

            AND_WHEN("We initialize a state") {
                auto state = graph.initialize_state();

                THEN("The argmax node state contains the index of the max value for each row") {
                    CHECK_THAT(argmax_ptr->view(state), RangeEquals({2.0, 2.0}));
                }
            }
        }

        THEN("An out-of-bounds axis is rejected") {
            CHECK_THROWS_AS(ArgMaxNode(c_ptr, 2), std::invalid_argument);
            CHECK_THROWS_AS(ArgMaxNode(c_ptr, -3), std::invalid_argument);
        }
    }

    GIVEN("A scalar constant") {
        auto* scalar_ptr = graph.emplace_node<ConstantNode>(7.0);

        WHEN("We search the scalar") {
            auto* argmax_ptr = graph.emplace_node<ArgMaxNode>(scalar_ptr, std::nullopt);

            THEN("The only possible index is zero") {
                CHECK(argmax_ptr->ndim() == 0);
                CHECK(argmax_ptr->max() == 0.0);
            }

            AND_WHEN("We initialize a state") {
                auto state = graph.initialize_state();

                THEN("The argmax of a scalar is zero") {
                    CHECK_THAT(argmax_ptr->view(state), RangeEquals({0.0}));
                }
            }
        }

        THEN("Explicit search axes are rejected") {
            CHECK_THROWS_AS(ArgMaxNode(scalar_ptr, 0), std::invalid_argument);
            CHECK_THROWS_AS(ArgMaxNode(scalar_ptr, -1), std::invalid_argument);
        }
    }

    GIVEN("An empty or potentially empty array") {
        auto* empty_ptr = graph.emplace_node<ConstantNode>(std::vector<double>{});
        auto* empty_2d =
            graph.emplace_node<ConstantNode>(std::vector<double>{}, std::vector<ssize_t>{0, 3});
        auto* dynamic_ptr = graph.emplace_node<DynamicArrayTestingNode>(
            std::initializer_list<ssize_t>{-1, 3}, std::nullopt, std::nullopt, false, 0, 12
        );

        THEN("Empty inputs are rejected even when the search axis is non-empty") {
            CHECK_THROWS_AS(ArgMaxNode(empty_ptr, std::nullopt), std::invalid_argument);
            CHECK_THROWS_AS(ArgMaxNode(empty_2d, 1), std::invalid_argument);
        }

        THEN("A dynamic input that can be empty is rejected for both supported searches") {
            CHECK_THROWS_AS(ArgMaxNode(dynamic_ptr, std::nullopt), std::invalid_argument);
            CHECK_THROWS_AS(ArgMaxNode(dynamic_ptr, 0), std::invalid_argument);
        }
    }

    GIVEN("A guaranteed non-empty dynamic array with no upper size bound") {
        auto* d_ptr = graph.emplace_node<DynamicArrayTestingNode>(
            std::initializer_list<ssize_t>{-1, 3},
            std::nullopt,
            std::nullopt,
            false,
            3,
            std::nullopt
        );

        WHEN("We search along the first axis") {
            auto* argmax_ptr = graph.emplace_node<ArgMaxNode>(d_ptr, 0);

            THEN("The maximum index uses the fallback upper bound") {
                CHECK(
                    argmax_ptr->max() ==
                    static_cast<double>(std::numeric_limits<ssize_t>::max() - 1)
                );
            }
        }

        THEN("An axis that would leave a dynamic output shape is rejected") {
            CHECK_THROWS_AS(ArgMaxNode(d_ptr, 1), std::invalid_argument);
        }
    }

    GIVEN("An integer array with repeated negative maxima searched along different axes") {
        auto* x_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{2, 3}, -10, 10);
        auto* flat_ptr = graph.emplace_node<ArgMaxNode>(x_ptr, std::nullopt);
        auto* ax0_ptr = graph.emplace_node<ArgMaxNode>(x_ptr, 0);
        auto* ax1_ptr = graph.emplace_node<ArgMaxNode>(x_ptr, 1);

        graph.emplace_node<ArrayValidationNode>(flat_ptr);
        graph.emplace_node<ArrayValidationNode>(ax0_ptr);
        graph.emplace_node<ArrayValidationNode>(ax1_ptr);

        auto state = graph.empty_state();
        x_ptr->initialize_state(state, {-5, -2, -2, -2, -4, -2});
        graph.initialize_state(state);

        THEN("Each search returns the first occurrence of its maximum") {
            CHECK_THAT(flat_ptr->view(state), RangeEquals({1}));
            CHECK_THAT(ax0_ptr->view(state), RangeEquals({1, 0, 0}));
            CHECK_THAT(ax1_ptr->view(state), RangeEquals({1, 0}));
        }

        WHEN("We increase an element without changing any maximum") {
            x_ptr->set_value(state, 4, -3);
            graph.propagate(state);

            THEN("No indices or output sizes change") {
                CHECK(flat_ptr->diff(state).empty());
                CHECK(ax0_ptr->diff(state).empty());
                CHECK(ax1_ptr->diff(state).empty());
                CHECK(flat_ptr->size_diff(state) == 0);
                CHECK(ax0_ptr->size_diff(state) == 0);
                CHECK(ax1_ptr->size_diff(state) == 0);
            }

            AND_WHEN("We introduce a new maximum and propagate again without committing") {
                x_ptr->set_value(state, 5, 4);
                graph.propagate(state);

                THEN("Only the affected indices change") {
                    CHECK_THAT(flat_ptr->view(state), RangeEquals({5}));
                    CHECK_THAT(ax0_ptr->view(state), RangeEquals({1, 0, 1}));
                    CHECK_THAT(ax1_ptr->view(state), RangeEquals({1, 2}));
                    CHECK_THAT(flat_ptr->diff(state), RangeEquals({Update(0, 1, 5)}));
                    CHECK_THAT(ax0_ptr->diff(state), RangeEquals({Update(2, 0, 1)}));
                    CHECK_THAT(ax1_ptr->diff(state), RangeEquals({Update(1, 0, 2)}));
                }

                AND_WHEN("We revert both changes") {
                    graph.revert(state);

                    THEN("The original indices are restored and the diffs are cleared") {
                        CHECK_THAT(flat_ptr->view(state), RangeEquals({1}));
                        CHECK_THAT(ax0_ptr->view(state), RangeEquals({1, 0, 0}));
                        CHECK_THAT(ax1_ptr->view(state), RangeEquals({1, 0}));
                        CHECK(flat_ptr->diff(state).empty());
                        CHECK(ax0_ptr->diff(state).empty());
                        CHECK(ax1_ptr->diff(state).empty());
                    }
                }

                AND_WHEN("We revert, reapply the new maximum and commit") {
                    graph.revert(state);
                    x_ptr->set_value(state, 5, 4);
                    graph.propagate(state);
                    graph.commit(state);

                    THEN("The new indices are retained and the diffs are cleared") {
                        CHECK_THAT(flat_ptr->view(state), RangeEquals({5}));
                        CHECK_THAT(ax0_ptr->view(state), RangeEquals({1, 0, 1}));
                        CHECK_THAT(ax1_ptr->view(state), RangeEquals({1, 2}));
                        CHECK(flat_ptr->diff(state).empty());
                        CHECK(ax0_ptr->diff(state).empty());
                        CHECK(ax1_ptr->diff(state).empty());
                    }
                }
            }
        }
    }

    GIVEN("An integer array with a unique maximum at index one") {
        auto* x_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{3}, 0, 10);
        auto* argmax_ptr = graph.emplace_node<ArgMaxNode>(x_ptr, std::nullopt);
        auto state = graph.empty_state();
        x_ptr->initialize_state(state, {1, 5, 2});
        graph.initialize_state(state);

        WHEN("An earlier element ties the unchanged maximum") {
            x_ptr->set_value(state, 0, 5);
            graph.propagate(state);

            THEN("The earlier index wins") {
                CHECK_THAT(argmax_ptr->view(state), RangeEquals({0}));
                CHECK_THAT(argmax_ptr->diff(state), RangeEquals({Update(0, 1, 0)}));
            }
        }

        WHEN("We copy the argmax state with a pending change of winner") {
            x_ptr->set_value(state, 2, 8);
            graph.propagate(state);
            const auto index = argmax_ptr->topological_index();
            state[index] = state[index]->copy();

            THEN("The copy retains the winning index and its diff") {
                CHECK_THAT(argmax_ptr->view(state), RangeEquals({2}));
                CHECK_THAT(argmax_ptr->diff(state), RangeEquals({Update(0, 1, 2)}));
            }

            AND_WHEN("We revert the copy and introduce a maximum between the two values") {
                graph.revert(state);
                CHECK_THAT(argmax_ptr->view(state), RangeEquals({1}));
                CHECK(argmax_ptr->diff(state).empty());
                x_ptr->set_value(state, 0, 6);
                graph.propagate(state);

                THEN("The new value beats the restored maximum") {
                    CHECK_THAT(argmax_ptr->view(state), RangeEquals({0}));
                    CHECK_THAT(argmax_ptr->diff(state), RangeEquals({Update(0, 1, 0)}));
                }
            }
        }

        WHEN("We commit a lower maximum without changing its index") {
            x_ptr->set_value(state, 1, 3);
            graph.propagate(state);
            CHECK(argmax_ptr->diff(state).empty());
            graph.commit(state);

            AND_WHEN("We increase the maximum and revert that increase") {
                x_ptr->set_value(state, 1, 10);
                graph.propagate(state);
                graph.revert(state);

                AND_WHEN(
                    "We introduce a value above the committed maximum but below the original"
                ) {
                    x_ptr->set_value(state, 2, 4);
                    graph.propagate(state);

                    THEN("The new value wins against the committed maximum") {
                        CHECK_THAT(argmax_ptr->view(state), RangeEquals({2}));
                        CHECK_THAT(argmax_ptr->diff(state), RangeEquals({Update(0, 1, 2)}));
                    }
                }
            }
        }
    }

    GIVEN("A three-dimensional integer array searched along its middle axis") {
        auto* x_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{2, 3, 2}, 0, 10);
        auto* argmax_ptr = graph.emplace_node<ArgMaxNode>(x_ptr, 1);
        auto state = graph.empty_state();
        x_ptr->initialize_state(state, {0, 0, 0, 0, 0, 0, 0, 1, 0, 5, 0, 2});
        graph.initialize_state(state);

        WHEN("We increase the maximum without moving it") {
            x_ptr->set_value(state, 9, 10);
            graph.propagate(state);

            THEN("The argmax reports no change") { CHECK(argmax_ptr->diff(state).empty()); }

            AND_WHEN("We revert and introduce two equal maxima above the original value") {
                graph.revert(state);
                x_ptr->set_value(state, 11, 6);
                x_ptr->set_value(state, 7, 6);
                graph.propagate(state);

                THEN("The earlier index wins even though it was updated last") {
                    CHECK_THAT(argmax_ptr->diff(state), RangeEquals({Update(3, 1, 0)}));
                }
            }
        }
    }

    GIVEN("An integer array containing multiple occurrences of its maximum") {
        auto* x_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{5}, 0, 9);
        auto* argmax_ptr = graph.emplace_node<ArgMaxNode>(x_ptr, std::nullopt);

        auto state = graph.empty_state();
        x_ptr->initialize_state(state, {9, 2, 9, 4, 5});
        graph.initialize_state(state);

        WHEN("We lower the winning element before introducing a later maximum") {
            x_ptr->set_value(state, 0, 1);
            x_ptr->set_value(state, 4, 9);
            graph.propagate(state);

            THEN("The first unchanged occurrence becomes the winner") {
                CHECK_THAT(argmax_ptr->view(state), RangeEquals({2}));
                CHECK_THAT(argmax_ptr->diff(state), RangeEquals({Update(0, 0, 2)}));
            }
        }

        WHEN("We introduce a later maximum before lowering the winning element") {
            x_ptr->set_value(state, 4, 9);
            x_ptr->set_value(state, 0, 1);
            graph.propagate(state);

            THEN("The first unchanged occurrence becomes the winner") {
                CHECK_THAT(argmax_ptr->view(state), RangeEquals({2}));
                CHECK_THAT(argmax_ptr->diff(state), RangeEquals({Update(0, 0, 2)}));
            }
        }
    }

    GIVEN("A transposed two-dimensional integer array") {
        auto* x_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{2, 3}, 0, 10);
        auto* t_ptr = graph.emplace_node<TransposeNode>(x_ptr);
        auto* flat_ptr = graph.emplace_node<ArgMaxNode>(t_ptr, std::nullopt);
        auto* ax0_ptr = graph.emplace_node<ArgMaxNode>(t_ptr, 0);
        auto* ax1_ptr = graph.emplace_node<ArgMaxNode>(t_ptr, 1);

        graph.emplace_node<ArrayValidationNode>(flat_ptr);
        graph.emplace_node<ArrayValidationNode>(ax0_ptr);
        graph.emplace_node<ArrayValidationNode>(ax1_ptr);

        WHEN("We initialize the transpose to [[1, 4], [9, 2], [3, 8]]") {
            auto state = graph.empty_state();
            x_ptr->initialize_state(state, {1, 9, 3, 4, 2, 8});
            graph.initialize_state(state);

            THEN("The indices follow the logical order of the transpose") {
                CHECK_THAT(flat_ptr->view(state), RangeEquals({2}));
                CHECK_THAT(ax0_ptr->view(state), RangeEquals({1, 2}));
                CHECK_THAT(ax1_ptr->view(state), RangeEquals({1, 0, 1}));
            }

            AND_WHEN("We introduce a new maximum at flat index 4 of the original array") {
                x_ptr->set_value(state, 4, 10);
                graph.propagate(state);

                THEN("The new maximum is at flat index 3 of the transpose") {
                    CHECK_THAT(flat_ptr->view(state), RangeEquals({3}));
                    CHECK_THAT(ax0_ptr->view(state), RangeEquals({1, 1}));
                    CHECK_THAT(ax1_ptr->view(state), RangeEquals({1, 1, 1}));
                    CHECK_THAT(flat_ptr->diff(state), RangeEquals({Update(0, 2, 3)}));
                    CHECK_THAT(ax0_ptr->diff(state), RangeEquals({Update(1, 2, 1)}));
                    CHECK_THAT(ax1_ptr->diff(state), RangeEquals({Update(1, 0, 1)}));
                }
            }
        }
    }

    GIVEN("A guaranteed non-empty dynamic array with up to four rows") {
        auto* d_ptr = graph.emplace_node<DynamicArrayTestingNode>(
            std::initializer_list<ssize_t>{-1, 3}, std::nullopt, std::nullopt, false, 3, 12
        );
        auto* flat_ptr = graph.emplace_node<ArgMaxNode>(d_ptr, std::nullopt);
        auto* ax0_ptr = graph.emplace_node<ArgMaxNode>(d_ptr, 0);

        graph.emplace_node<ArrayValidationNode>(flat_ptr);
        graph.emplace_node<ArrayValidationNode>(ax0_ptr);

        THEN("The index bounds reflect the maximum number of elements and rows") {
            CHECK(flat_ptr->max() == 11.0);
            CHECK(ax0_ptr->max() == 3.0);
            CHECK(ax0_ptr->sizeinfo() == SizeInfo(3));
        }

        WHEN("We initialize a state with two rows") {
            auto state = graph.empty_state();
            d_ptr->initialize_state(state, {-4, -2, -3, -2, -2, -4});
            graph.initialize_state(state);

            THEN("Both searches return the first occurrence of each maximum") {
                CHECK_THAT(flat_ptr->view(state), RangeEquals({1}));
                CHECK_THAT(ax0_ptr->view(state), RangeEquals({1, 0, 0}));
            }

            AND_WHEN("We append a row with new maxima in two columns") {
                d_ptr->grow(state, {0, -2, 1});
                graph.propagate(state);

                THEN("The winning indices change without resizing either output") {
                    CHECK_THAT(flat_ptr->view(state), RangeEquals({8}));
                    CHECK_THAT(ax0_ptr->view(state), RangeEquals({2, 0, 2}));
                    CHECK(flat_ptr->size_diff(state) == 0);
                    CHECK(ax0_ptr->size_diff(state) == 0);
                }

                AND_WHEN("We commit the growth and remove the new row") {
                    graph.commit(state);
                    d_ptr->shrink(state);
                    graph.propagate(state);

                    THEN("The original indices are recovered without resizing either output") {
                        CHECK_THAT(flat_ptr->view(state), RangeEquals({1}));
                        CHECK_THAT(ax0_ptr->view(state), RangeEquals({1, 0, 0}));
                        CHECK(flat_ptr->size_diff(state) == 0);
                        CHECK(ax0_ptr->size_diff(state) == 0);
                    }
                }

                AND_WHEN("We revert the growth") {
                    graph.revert(state);

                    THEN("The original indices are restored and the diffs are cleared") {
                        CHECK_THAT(flat_ptr->view(state), RangeEquals({1}));
                        CHECK_THAT(ax0_ptr->view(state), RangeEquals({1, 0, 0}));
                        CHECK(flat_ptr->diff(state).empty());
                        CHECK(ax0_ptr->diff(state).empty());
                    }
                }
            }
        }
    }

    GIVEN("Multiple argmax nodes with equivalent and distinct search axes") {
        auto* c0_ptr = graph.emplace_node<ConstantNode>(
            std::vector<double>{1, 4, 3, 2}, std::vector<ssize_t>{2, 2}
        );
        auto* c1_ptr = graph.emplace_node<ConstantNode>(
            std::vector<double>{5, 2, 1, 9}, std::vector<ssize_t>{2, 2}
        );
        auto* ax0_pos = graph.emplace_node<ArgMaxNode>(c0_ptr, 0);
        auto* ax0_neg = graph.emplace_node<ArgMaxNode>(c0_ptr, -2);
        auto* ax1_pos = graph.emplace_node<ArgMaxNode>(c0_ptr, 1);
        auto* flat = graph.emplace_node<ArgMaxNode>(c0_ptr, std::nullopt);

        THEN("Only searches along the same normalized axis compare equal") {
            CHECK(ax0_pos->equal_to(*ax0_neg));
            CHECK_FALSE(ax0_pos->equal_to(*ax1_pos));
            CHECK_FALSE(ax0_pos->equal_to(*flat));
        }

        WHEN("We remove redundant nodes") {
            const auto removed = graph.remove_redundant_nodes();

            THEN("Only one duplicate is removed despite the square input") { CHECK(removed == 1); }

            AND_WHEN("We replace the predecessor and initialize a state") {
                c1_ptr->take_successors(*c0_ptr);
                auto state = graph.initialize_state();

                THEN("The row search uses the replacement array") {
                    CHECK_THAT(ax1_pos->predecessors(), RangeEquals({c1_ptr}));
                    CHECK_THAT(ax1_pos->view(state), RangeEquals({0, 1}));
                }
            }
        }
    }
}

}  // namespace dwave::optimization
