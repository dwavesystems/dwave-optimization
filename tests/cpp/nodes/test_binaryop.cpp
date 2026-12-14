// Copyright 2024 D-Wave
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

#include <algorithm>
#include <concepts>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <optional>
#include <vector>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_range_equals.hpp>

#include "dwave-optimization/array.hpp"
#include "dwave-optimization/common.hpp"
#include "dwave-optimization/graph.hpp"
#include "dwave-optimization/nodes/binaryop.hpp"
#include "dwave-optimization/nodes/collections.hpp"
#include "dwave-optimization/nodes/constants.hpp"
#include "dwave-optimization/nodes/indexing.hpp"
#include "dwave-optimization/nodes/manipulation.hpp"
#include "dwave-optimization/nodes/numbers.hpp"
#include "dwave-optimization/nodes/testing.hpp"
#include "dwave-optimization/operator.hpp"

using Catch::Matchers::RangeEquals;

namespace dwave::optimization {

// NOTE: divides test is disabled because the template-tests have invalid denominators.
TEMPLATE_TEST_CASE(
    "BinaryOpNode",
    "",
    op::add,
    op::divide,
    op::equal,
    op::less_equal,
    op::logical_and,
    op::logical_or,
    op::logical_xor,
    op::maximum,
    op::minimum,
    op::multiply,
    op::remainder,
    op::subtract
) {
    auto graph = Graph();

    auto func = TestType();

    GIVEN("Two scalar constants operated on") {
        auto* a_ptr = graph.emplace_node<ConstantNode>(5);
        auto* b_ptr = graph.emplace_node<ConstantNode>(6);

        auto* p_ptr = graph.emplace_node<BinaryOpNode<TestType>>(a_ptr, b_ptr);

        graph.emplace_node<ArrayValidationNode>(p_ptr);

        THEN("a and b are the operands") {
            REQUIRE(std::ranges::equal(p_ptr->operands(), std::vector<Array*>{a_ptr, b_ptr}));

            // we can cast to a non-const ptr if we're not const
            CHECK(static_cast<Array*>(p_ptr->operands()[0]) == static_cast<Array*>(a_ptr));
        }

        THEN("The shape is also a scalar") {
            CHECK(p_ptr->ndim() == 0);
            CHECK(p_ptr->size() == 1);
        }

        WHEN("We make a state") {
            auto state = graph.initialize_state();

            THEN("The output has the value and shape we expect") {
                CHECK(p_ptr->size(state) == 1);
                CHECK(p_ptr->shape(state).size() == 0);
                CHECK(p_ptr->view(state)[0] == func(5, 6));
            }
        }
    }

    GIVEN("Two constant arrays operated on") {
        std::vector<double> values_a = {0, 1, 2, 3};
        std::vector<double> values_b = {3, 2, 1, 0};

        auto* a_ptr = graph.emplace_node<ConstantNode>(values_a);
        auto* b_ptr = graph.emplace_node<ConstantNode>(values_b);

        auto* p_ptr = graph.emplace_node<BinaryOpNode<TestType>>(a_ptr, b_ptr);

        graph.emplace_node<ArrayValidationNode>(p_ptr);

        THEN("The shape is also a 1D array") {
            CHECK(p_ptr->ndim() == 1);
            CHECK(p_ptr->size() == 4);
        }

        THEN("a and b are the operands") {
            CHECK(std::ranges::equal(p_ptr->operands(), std::vector<Array*>{a_ptr, b_ptr}));
        }

        WHEN("We make a state") {
            auto state = graph.initialize_state();

            THEN("The output has the value and shape we expect") {
                CHECK(p_ptr->size(state) == 4);
                CHECK(p_ptr->shape(state).size() == 1);

                for (int i = 0; i < p_ptr->size(state); ++i) {
                    CHECK(p_ptr->view(state)[i] == func(values_a[i], values_b[i]));
                }
            }
        }
    }

    GIVEN("One list and one const array operated on") {
        std::vector<double> values_a = {3, 2, 1, 0};
        // list value                  [0, 1, 2, 3]
        auto* a_ptr = graph.emplace_node<ConstantNode>(values_a);
        auto* b_ptr = graph.emplace_node<ListNode>(4);

        auto* p_ptr = graph.emplace_node<BinaryOpNode<TestType>>(a_ptr, b_ptr);

        graph.emplace_node<ArrayValidationNode>(p_ptr);

        THEN("The shape is also a 1D array") {
            CHECK(p_ptr->ndim() == 1);
            CHECK(p_ptr->size() == 4);
        }

        THEN("a and b are the operands") {
            CHECK(std::ranges::equal(p_ptr->operands(), std::vector<Array*>{a_ptr, b_ptr}));
        }

        WHEN("We make a state") {
            auto state = graph.initialize_state();

            THEN("The product has the value and shape we expect") {
                CHECK(p_ptr->size(state) == 4);
                CHECK(p_ptr->shape(state).size() == 1);

                for (int i = 0; i < p_ptr->size(state); ++i) {
                    CHECK(p_ptr->view(state)[i] == func(values_a[i], b_ptr->view(state)[i]));
                }
            }

            AND_WHEN("We modify the list state and propagate") {
                b_ptr->exchange(state, 1, 2);
                b_ptr->propagate(state);
                p_ptr->propagate(state);

                THEN("The output has the values we expect") {
                    CHECK(p_ptr->size(state) == 4);
                    CHECK(p_ptr->shape(state).size() == 1);

                    for (int i = 0; i < p_ptr->size(state); ++i) {
                        CHECK(p_ptr->view(state)[i] == func(values_a[i], b_ptr->view(state)[i]));
                    }
                }
            }
        }
    }

    GIVEN("Two lists operated on") {
        auto* a_ptr = graph.emplace_node<ListNode>(4);
        auto* b_ptr = graph.emplace_node<ListNode>(4);

        auto* p_ptr = graph.emplace_node<BinaryOpNode<TestType>>(a_ptr, b_ptr);

        graph.emplace_node<ArrayValidationNode>(p_ptr);

        THEN("The shape is also a 1D array") {
            CHECK(p_ptr->ndim() == 1);
            CHECK(p_ptr->size() == 4);
        }

        THEN("a and b are the operands") {
            CHECK(std::ranges::equal(p_ptr->operands(), std::vector<Array*>{a_ptr, b_ptr}));
        }

        WHEN("We make a state") {
            auto state = graph.initialize_state();

            THEN("The product has the value and shape we expect") {
                CHECK(p_ptr->size(state) == 4);
                CHECK(p_ptr->shape(state).size() == 1);

                for (int i = 0; i < p_ptr->size(state); ++i) {
                    CHECK(
                        p_ptr->view(state)[i] == func(a_ptr->view(state)[i], b_ptr->view(state)[i])
                    );
                }
            }

            AND_WHEN("We modify the 2 lists with single and overlapping changes") {
                a_ptr->exchange(state, 0, 1);
                b_ptr->exchange(state, 1, 2);

                a_ptr->propagate(state);
                b_ptr->propagate(state);
                p_ptr->propagate(state);

                THEN("The output has the values we expect") {
                    CHECK(p_ptr->size(state) == 4);
                    CHECK(p_ptr->shape(state).size() == 1);

                    for (int i = 0; i < p_ptr->size(state); ++i) {
                        CHECK(
                            p_ptr->view(state)[i] ==
                            func(a_ptr->view(state)[i], b_ptr->view(state)[i])
                        );
                    }
                }
            }
        }
    }

    GIVEN("Two dynamic arrays of the same size operated on") {
        auto* dyn_ptr = graph.emplace_node<DynamicArrayTestingNode>(
            std::initializer_list<ssize_t>{-1, 2}, 0, 1000, true
        );

        auto* a_ptr = graph.emplace_node<BasicIndexingNode>(dyn_ptr, Slice(), 0);
        graph.emplace_node<ArrayValidationNode>(a_ptr);
        auto* b_ptr = graph.emplace_node<BasicIndexingNode>(dyn_ptr, Slice(), 1);
        graph.emplace_node<ArrayValidationNode>(b_ptr);

        auto* p_ptr = graph.emplace_node<BinaryOpNode<TestType>>(a_ptr, b_ptr);

        graph.emplace_node<ArrayValidationNode>(p_ptr);

        THEN("The shape is also a 1D array") {
            CHECK(p_ptr->ndim() == 1);
            CHECK(p_ptr->size() == Array::DYNAMIC_SIZE);
        }

        THEN("a and b are the operands") {
            CHECK(std::ranges::equal(p_ptr->operands(), std::vector<Array*>{a_ptr, b_ptr}));
        }

        WHEN("We make a state") {
            auto state = graph.initialize_state();

            THEN("The product has the value and shape we expect") {
                CHECK(p_ptr->size(state) == 0);
                CHECK(p_ptr->shape(state).size() == 1);
            }

            AND_WHEN("We grow the arrays") {
                dyn_ptr->grow(state, {1, 2});
                graph.propagate(state);

                THEN("The output has the values we expect") {
                    CHECK(p_ptr->size(state) == 1);
                    CHECK(p_ptr->shape(state).size() == 1);

                    for (int i = 0; i < p_ptr->size(state); ++i) {
                        CHECK(
                            p_ptr->view(state)[i] ==
                            func(a_ptr->view(state)[i], b_ptr->view(state)[i])
                        );
                    }
                }
            }

            AND_WHEN("We grow and shrink and grow the arrays") {
                dyn_ptr->grow(state, {1, 2});
                dyn_ptr->shrink(state);
                dyn_ptr->grow(state, {3, 666, 555, 6});

                graph.propagate(state);

                THEN("The output has the values we expect") {
                    CHECK(p_ptr->size(state) == 2);
                    CHECK(p_ptr->shape(state).size() == 1);

                    for (int i = 0; i < p_ptr->size(state); ++i) {
                        CHECK(
                            p_ptr->view(state)[i] ==
                            func(a_ptr->view(state)[i], b_ptr->view(state)[i])
                        );
                    }

                    CHECK(p_ptr->diff(state).size() == 2);  // we did some deduplication
                }
            }

            AND_WHEN("We grow and shrink the arrays multiple times") {
                dyn_ptr->grow(state, {1, 2, 3, 4, 5, 6});
                graph.propagate(state);
                graph.commit(state);

                dyn_ptr->shrink(state);
                dyn_ptr->shrink(state);
                dyn_ptr->grow(state, {7, 8});
                dyn_ptr->shrink(state);

                graph.propagate(state);

                THEN("The output has the values we expect") {
                    CHECK(p_ptr->size(state) == 1);
                    CHECK(p_ptr->shape(state).size() == 1);

                    for (int i = 0; i < p_ptr->size(state); ++i) {
                        CHECK(
                            p_ptr->view(state)[i] ==
                            func(a_ptr->view(state)[i], b_ptr->view(state)[i])
                        );
                    }

                    CHECK(p_ptr->diff(state).size() == 2);  // we did some deduplication
                }
            }
        }
    }

    GIVEN("Two empty dynamic arrays") {
        auto* set_ptr = graph.emplace_node<SetNode>(10);
        auto* set2d_ptr = graph.emplace_node<ReshapeNode>(set_ptr, std::vector<ssize_t>{-1, 1});
        auto* dyn_ptr = graph.emplace_node<BroadcastToNode>(set2d_ptr, std::vector<ssize_t>{-1, 0});

        auto* b_ptr = graph.emplace_node<BinaryOpNode<TestType>>(dyn_ptr, dyn_ptr);

        graph.emplace_node<ArrayValidationNode>(b_ptr);

        CHECK_THAT(b_ptr->shape(), RangeEquals({-1, 0}));
        CHECK(b_ptr->size() == 0);  // changes shape but not size

        auto state = graph.empty_state();
        set_ptr->initialize_state(state, {0, 2, 5});
        graph.initialize_state(state);

        CHECK_THAT(b_ptr->shape(state), RangeEquals({3, 0}));
        CHECK(b_ptr->size(state) == 0);

        WHEN("We grow the state") {
            set_ptr->assign(state, {0, 2, 5, 6});
            graph.propagate(state);

            CHECK_THAT(b_ptr->shape(state), RangeEquals({4, 0}));
            CHECK(b_ptr->size(state) == 0);

            AND_WHEN("We commit") {
                graph.commit(state);
                CHECK_THAT(b_ptr->shape(state), RangeEquals({4, 0}));
                CHECK(b_ptr->size(state) == 0);
            }

            AND_WHEN("We revert") {
                graph.revert(state);
                CHECK_THAT(b_ptr->shape(state), RangeEquals({3, 0}));
                CHECK(b_ptr->size(state) == 0);
            }
        }
    }

    GIVEN("An empty dynamic array and a scalar") {
        auto* set_ptr = graph.emplace_node<SetNode>(10);
        auto* set2d_ptr = graph.emplace_node<ReshapeNode>(set_ptr, std::vector<ssize_t>{-1, 1});
        auto* dyn_ptr = graph.emplace_node<BroadcastToNode>(set2d_ptr, std::vector<ssize_t>{-1, 0});

        auto* a_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{}, 0, 10);

        auto* b_ptr = graph.emplace_node<BinaryOpNode<TestType>>(dyn_ptr, a_ptr);
        auto* c_ptr = graph.emplace_node<BinaryOpNode<TestType>>(a_ptr, dyn_ptr);

        graph.emplace_node<ArrayValidationNode>(b_ptr);
        graph.emplace_node<ArrayValidationNode>(c_ptr);

        CHECK_THAT(b_ptr->shape(), RangeEquals({-1, 0}));
        CHECK(b_ptr->size() == 0);  // changes shape but not size
        CHECK_THAT(c_ptr->shape(), RangeEquals({-1, 0}));
        CHECK(c_ptr->size() == 0);  // changes shape but not size

        auto state = graph.empty_state();
        set_ptr->initialize_state(state, {0, 2, 5});
        graph.initialize_state(state);

        CHECK_THAT(b_ptr->shape(state), RangeEquals({3, 0}));
        CHECK(b_ptr->size(state) == 0);
        CHECK_THAT(c_ptr->shape(state), RangeEquals({3, 0}));
        CHECK(c_ptr->size(state) == 0);

        WHEN("We grow the state") {
            set_ptr->assign(state, {0, 2, 5, 6});
            graph.propagate(state);

            CHECK_THAT(b_ptr->shape(state), RangeEquals({4, 0}));
            CHECK(b_ptr->size(state) == 0);

            AND_WHEN("We commit") {
                graph.commit(state);
                CHECK_THAT(b_ptr->shape(state), RangeEquals({4, 0}));
                CHECK(b_ptr->size(state) == 0);
                CHECK_THAT(c_ptr->shape(state), RangeEquals({4, 0}));
                CHECK(c_ptr->size(state) == 0);
            }

            AND_WHEN("We revert") {
                graph.revert(state);
                CHECK_THAT(b_ptr->shape(state), RangeEquals({3, 0}));
                CHECK(b_ptr->size(state) == 0);
                CHECK_THAT(c_ptr->shape(state), RangeEquals({3, 0}));
                CHECK(c_ptr->size(state) == 0);
            }
        }
    }

    SECTION("equality") {
        auto* x_ptr = graph.emplace_node<IntegerNode>();
        auto* y_ptr = graph.emplace_node<IntegerNode>();
        auto* z_ptr = graph.emplace_node<IntegerNode>();

        Node* a_ptr = graph.emplace_node<BinaryOpNode<TestType>>(x_ptr, y_ptr);
        Node* b_ptr = graph.emplace_node<BinaryOpNode<TestType>>(x_ptr, y_ptr);
        Node* c_ptr = graph.emplace_node<BinaryOpNode<TestType>>(y_ptr, x_ptr);  // commutative
        Node* d_ptr = graph.emplace_node<BinaryOpNode<TestType>>(x_ptr, z_ptr);  // not equal

        CHECK(a_ptr->equal_to(*b_ptr));
        CHECK(b_ptr->equal_to(*a_ptr));

        CHECK(not a_ptr->equal_to(*d_ptr));
        CHECK(not d_ptr->equal_to(*a_ptr));

        // Once we switch to ufuncs
        // https://github.com/dwavesystems/dwave-optimization/pull/412
        // we can use ::communcative. For now we hardcode it.

        if constexpr (
            std::same_as<BinaryOpNode<TestType>, AddNode> or
            std::same_as<BinaryOpNode<TestType>, AndNode> or
            std::same_as<BinaryOpNode<TestType>, EqualNode> or
            std::same_as<BinaryOpNode<TestType>, MaximumNode> or
            std::same_as<BinaryOpNode<TestType>, MinimumNode> or
            std::same_as<BinaryOpNode<TestType>, MultiplyNode> or
            std::same_as<BinaryOpNode<TestType>, OrNode> or
            std::same_as<BinaryOpNode<TestType>, XorNode>
        ) {
            // commutative
            CHECK(a_ptr->equal_to(*c_ptr));
            CHECK(c_ptr->equal_to(*a_ptr));
        } else {
            // not commutative
            static_assert(
                std::same_as<BinaryOpNode<TestType>, LessEqualNode> or
                std::same_as<BinaryOpNode<TestType>, ModulusNode> or
                std::same_as<BinaryOpNode<TestType>, DivideNode> or
                std::same_as<BinaryOpNode<TestType>, SubtractNode>
            );

            CHECK(not a_ptr->equal_to(*c_ptr));
            CHECK(not c_ptr->equal_to(*a_ptr));
        }
    }

    SECTION("predecessor replacement") {
        auto* x_ptr = graph.emplace_node<IntegerNode>();
        auto* y_ptr = graph.emplace_node<IntegerNode>();
        auto* z_ptr = graph.emplace_node<IntegerNode>();

        auto* a_ptr = graph.emplace_node<BinaryOpNode<TestType>>(x_ptr, y_ptr);

        CHECK_THAT(a_ptr->predecessors(), RangeEquals({x_ptr, y_ptr}));
        CHECK_THAT(a_ptr->operands(), RangeEquals({x_ptr, y_ptr}));

        z_ptr->take_successors(*y_ptr);

        CHECK_THAT(a_ptr->predecessors(), RangeEquals({x_ptr, z_ptr}));
        CHECK_THAT(a_ptr->operands(), RangeEquals({x_ptr, z_ptr}));
    }

    SECTION("Predecessor replacement with dynamic size") {
        auto* x0_ptr = graph.emplace_node<ListNode>(4, 0, 4);
        auto* x1_ptr = graph.emplace_node<ListNode>(4, 0, 4);
        auto* c_ptr = graph.emplace_node<ConstantNode>(2);

        auto* a_ptr = graph.emplace_node<BinaryOpNode<TestType>>(x0_ptr, c_ptr);

        x1_ptr->take_successors(*x0_ptr);

        CHECK_THAT(a_ptr->predecessors(), RangeEquals(std::vector<Node*>{x1_ptr, c_ptr}));

        THEN("SizeInfo is still valid") {
            // The rhs is a scalar, so the size of a_ptr is the size of the lhs
            CHECK(a_ptr->sizeinfo() == x1_ptr->sizeinfo());
        }
    }

    SECTION("Deep SizeInfo") {
        // Two independent chains of ops that ultimately derive from the same dynamic array
        int depth = 200;
        auto* set_ptr = graph.emplace_node<SetNode>(5);
        ArrayNode* last0 = static_cast<ArrayNode*>(set_ptr);
        ArrayNode* last1 = static_cast<ArrayNode*>(set_ptr);
        for (int i = 0; i < depth; ++i) {
            last0 = graph.emplace_node<BinaryOpNode<TestType>>(last0, last1);
            last1 = graph.emplace_node<BinaryOpNode<TestType>>(last1, last0);
        }
    }
}

TEST_CASE("BinaryOpNode - LessEqualNode") {
    auto graph = Graph();

    GIVEN("A less equal node operating on two continuous arrays") {
        auto* lhs_ptr = graph.emplace_node<ConstantNode>(std::vector{0.5, 1.5, 2.5, 3.5, 4.5});
        auto* rhs_ptr = graph.emplace_node<ConstantNode>(std::vector{4.5, 3.5, 2.5, 1.5, 0.5});
        auto* le_ptr = graph.emplace_node<LessEqualNode>(lhs_ptr, rhs_ptr);

        THEN("The LessEqualNode is binary-valued") {
            CHECK(le_ptr->integral());
            CHECK(le_ptr->min() == 0);
            CHECK(le_ptr->max() == 1);
        }
    }

    GIVEN("x = Integer(), y = List(5), le = x <= y, ge = y <= x") {
        auto* x_ptr = graph.emplace_node<IntegerNode>();
        auto* y_ptr = graph.emplace_node<ListNode>(5);
        auto* le_ptr = graph.emplace_node<LessEqualNode>(x_ptr, y_ptr);
        auto* ge_ptr = graph.emplace_node<LessEqualNode>(y_ptr, x_ptr);

        THEN("We have the shape we expect") {
            CHECK_THAT(le_ptr->shape(), RangeEquals({5}));
            CHECK_THAT(ge_ptr->shape(), RangeEquals({5}));
        }

        // let's also toss an ArrayValidationNode on there to do most of the
        // testing for us
        graph.emplace_node<ArrayValidationNode>(le_ptr);
        graph.emplace_node<ArrayValidationNode>(ge_ptr);

        WHEN("We initialize x = 3, y = [0, 1, 2, 3, 4]") {
            auto state = graph.empty_state();
            x_ptr->initialize_state(state, {3});
            y_ptr->initialize_state(state, {0, 1, 2, 3, 4});
            graph.initialize_state(state);

            THEN("le == x <= y == [false, false, false, true, true]") {
                CHECK_THAT(le_ptr->view(state), RangeEquals({0, 0, 0, 1, 1}));
            }

            THEN("ge == y <= x == [true, true, true, true, false]") {
                CHECK_THAT(ge_ptr->view(state), RangeEquals({1, 1, 1, 1, 0}));
            }

            AND_WHEN("We then set x = 2") {
                x_ptr->set_value(state, 0, 2);
                graph.propagate(state, graph.descendants(state, {x_ptr}));

                THEN("le == x <= y == [false, false, true, true, true]") {
                    CHECK_THAT(le_ptr->view(state), RangeEquals({0, 0, 1, 1, 1}));
                }

                THEN("ge == y <= x == [true, true, true, false, false]") {
                    CHECK_THAT(ge_ptr->view(state), RangeEquals({1, 1, 1, 0, 0}));
                }

                AND_WHEN("We commit") {
                    graph.commit(state, graph.descendants(state, {x_ptr}));

                    THEN("le == x <= y == [false, false, true, true, true]") {
                        CHECK_THAT(le_ptr->view(state), RangeEquals({0, 0, 1, 1, 1}));
                    }

                    THEN("ge == y <= x == [true, true, true, false, false]") {
                        CHECK_THAT(ge_ptr->view(state), RangeEquals({1, 1, 1, 0, 0}));
                    }
                }

                AND_WHEN("We revert") {
                    graph.revert(state, graph.descendants(state, {x_ptr}));

                    THEN("le == x <= y == [false, false, false, true, true]") {
                        CHECK_THAT(le_ptr->view(state), RangeEquals({0, 0, 0, 1, 1}));
                    }

                    THEN("ge == y <= x == [true, true, true, true, false]") {
                        CHECK_THAT(ge_ptr->view(state), RangeEquals({1, 1, 1, 1, 0}));
                    }
                }
            }
        }
    }

    GIVEN("x = Integer(), y = List(5, 2, 4), le = x <= y, ge = y <= x") {
        auto* x_ptr = graph.emplace_node<IntegerNode>();
        auto* y_ptr = graph.emplace_node<ListNode>(5, 2, 4);
        auto* le_ptr = graph.emplace_node<LessEqualNode>(x_ptr, y_ptr);
        auto* ge_ptr = graph.emplace_node<LessEqualNode>(y_ptr, x_ptr);

        THEN("We have the shape we expect") {
            CHECK_THAT(le_ptr->shape(), RangeEquals({-1}));
            CHECK_THAT(ge_ptr->shape(), RangeEquals({-1}));

            // derives its size from the dynamic node
            CHECK(le_ptr->sizeinfo() == y_ptr->sizeinfo());
            CHECK(ge_ptr->sizeinfo() == y_ptr->sizeinfo());
        }

        // let's also toss an ArrayValidationNode on there to do most of the
        // testing for us
        graph.emplace_node<ArrayValidationNode>(le_ptr);
        graph.emplace_node<ArrayValidationNode>(ge_ptr);

        auto state = graph.initialize_state();

        WHEN("We initialize x = 3, y = [4, 0, 3]") {
            auto state = graph.empty_state();
            x_ptr->initialize_state(state, {3});
            y_ptr->initialize_state(state, {4, 0, 3});
            graph.initialize_state(state);

            THEN("le == x <= y == [true, false, true]") {
                CHECK_THAT(le_ptr->view(state), RangeEquals({1, 0, 1}));
            }

            THEN("ge == y <= x == [false, true, true]") {
                CHECK_THAT(ge_ptr->view(state), RangeEquals({0, 1, 1}));
            }

            AND_WHEN("We mutate y to [4, 3, 0, 1]") {
                y_ptr->shrink(state);
                y_ptr->exchange(state, 1, 2);
                y_ptr->grow(state);
                y_ptr->grow(state);
                graph.propagate(state, graph.descendants(state, {y_ptr}));

                // the 1 is actually an implementation detail but let's make that
                // assumption for the purpose of these tests
                CHECK_THAT(y_ptr->view(state), RangeEquals({4, 3, 0, 1}));

                THEN("le == x <= y == [true, true, false, false]") {
                    CHECK_THAT(le_ptr->view(state), RangeEquals({1, 1, 0, 0}));
                }

                THEN("ge == y <= x == [false, true, true, true]") {
                    CHECK_THAT(ge_ptr->view(state), RangeEquals({0, 1, 1, 1}));
                }

                AND_WHEN("We commit") {
                    graph.commit(state, graph.descendants(state, {y_ptr}));

                    THEN("le == x <= y == [true, true, false, false]") {
                        CHECK_THAT(le_ptr->view(state), RangeEquals({1, 1, 0, 0}));
                    }

                    THEN("ge == y <= x == [false, true, true, true]") {
                        CHECK_THAT(ge_ptr->view(state), RangeEquals({0, 1, 1, 1}));
                    }
                }

                AND_WHEN("We revert") {
                    graph.revert(state, graph.descendants(state, {y_ptr}));

                    THEN("le == x <= y == [true, false, true]") {
                        CHECK_THAT(le_ptr->view(state), RangeEquals({1, 0, 1}));
                    }

                    THEN("ge == y <= x == [false, true, true]") {
                        CHECK_THAT(ge_ptr->view(state), RangeEquals({0, 1, 1}));
                    }
                }
            }
        }
    }
}

TEST_CASE("BinaryOpNode - MultiplyNode") {
    auto graph = Graph();

    GIVEN("x = IntegerNode(-5, 5), a = 3, y = x * a") {
        auto* x_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{}, -5, 5);
        auto* a_ptr = graph.emplace_node<ConstantNode>(3);

        auto* y_ptr = graph.emplace_node<MultiplyNode>(x_ptr, a_ptr);

        THEN("y's max/min/integral are as expected") {
            CHECK(y_ptr->max() == 15);
            CHECK(y_ptr->min() == -15);
            CHECK(y_ptr->integral());
        }
    }

    GIVEN("x = IntegerNode(-5, 5), a = -3, y = x * a") {
        auto* x_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{}, -5, 5);
        auto* a_ptr = graph.emplace_node<ConstantNode>(-3);

        auto* y_ptr = graph.emplace_node<MultiplyNode>(x_ptr, a_ptr);

        THEN("y's max/min/integral are as expected") {
            CHECK(y_ptr->max() == 15);
            CHECK(y_ptr->min() == -15);
            CHECK(y_ptr->integral());
        }
    }

    GIVEN("x = SetNode(5), y = Constant(0), z = x * y") {
        // This test is for a specific bug we had where it would accidentlly
        // pick up the shape from the lhs if the size of the lhs and rhs were
        // both 1.

        auto* x_ptr = graph.emplace_node<SetNode>(5);
        auto* y_ptr = graph.emplace_node<ConstantNode>(0);
        auto* z_ptr = graph.emplace_node<MultiplyNode>(y_ptr, x_ptr);

        auto state = graph.empty_state();
        x_ptr->initialize_state(state, {0});
        graph.initialize_state(state);

        CHECK_THAT(z_ptr->shape(state), RangeEquals({1}));
    }

    GIVEN("x with large domains") {
        // Get a max-domain integer. In the future we might lock InputNode down
        // more, but for now it's an easy way to get something "out of bounds".
        auto* x_ptr = graph.emplace_node<InputNode>(
            std::vector<ssize_t>{},
            std::numeric_limits<double>::lowest(),
            std::numeric_limits<double>::max(),
            true
        );
        REQUIRE(x_ptr->integral());  // otherwise the test doesn't make sense
        REQUIRE(x_ptr->min() <= std::numeric_limits<double>::lowest());
        REQUIRE(x_ptr->max() >= std::numeric_limits<double>::max());

        auto* a_ptr = graph.emplace_node<AddNode>(x_ptr, x_ptr);

        CHECK(a_ptr->integral());

        // We don't end up being limited to the integer range for integral types
        CHECK(a_ptr->min() <= std::numeric_limits<double>::lowest());
        CHECK(a_ptr->max() >= std::numeric_limits<double>::max());
    }
}

TEST_CASE("BinaryOpNode - DivideNode") {
    auto graph = Graph();

    GIVEN("x = IntegerNode(-5, 5), a = 3, y = x / a") {
        auto* x_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{}, -5, 5);
        auto* a_ptr = graph.emplace_node<ConstantNode>(3);

        auto* y_ptr = graph.emplace_node<DivideNode>(x_ptr, a_ptr);

        THEN("y's max/min/integral are as expected") {
            CHECK(std::abs(y_ptr->max() - 5.0 / 3.0) < 10e-16);
            CHECK(std::abs(y_ptr->min() - -5.0 / 3.0) < 10e-16);
            CHECK_FALSE(y_ptr->integral());
        }
    }

    GIVEN("a = 0, x = IntegerNode(1, 5), y = a / x") {
        auto* a_ptr = graph.emplace_node<ConstantNode>(0);
        auto* x_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{}, 1, 5);

        auto* y_ptr = graph.emplace_node<DivideNode>(a_ptr, x_ptr);

        THEN("y's max/min/integral are as expected") {
            CHECK(y_ptr->max() == 0);
            CHECK(y_ptr->min() == 0);
            CHECK_FALSE(y_ptr->integral());
        }
    }

    GIVEN("x = IntegerNode(-5, 5), a = -3, y = x / a") {
        auto* x_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{}, -5, 5);
        auto* a_ptr = graph.emplace_node<ConstantNode>(-3);

        auto* y_ptr = graph.emplace_node<DivideNode>(x_ptr, a_ptr);

        THEN("y's max/min/integral are as expected") {
            CHECK(y_ptr->max() == -5.0 / -3.0);
            CHECK(y_ptr->min() == 5.0 / -3.0);
            CHECK_FALSE(y_ptr->integral());
        }
    }

    GIVEN("a = [-1, 1, 1], b = [.00000001, .00000001, +1]") {
        auto* a_ptr = graph.emplace_node<ConstantNode>(std::vector{-1, 1, 1});
        auto* b_ptr = graph.emplace_node<ConstantNode>(std::vector{.00000001, .00000001, 1.});
        auto* y_ptr = graph.emplace_node<DivideNode>(a_ptr, b_ptr);
        graph.emplace_node<ArrayValidationNode>(y_ptr);

        REQUIRE(a_ptr->integral());
        REQUIRE(not b_ptr->integral());

        // this triggers a check of the values
        auto state = graph.initialize_state();
    }

    GIVEN("a = [-1, 1, 1], b = [-.00000001, -.00000001, -1]") {
        auto* a_ptr = graph.emplace_node<ConstantNode>(std::vector{-1, 1, 1});
        auto* b_ptr = graph.emplace_node<ConstantNode>(std::vector{-.00000001, -.00000001, -1.});
        auto* y_ptr = graph.emplace_node<DivideNode>(a_ptr, b_ptr);
        graph.emplace_node<ArrayValidationNode>(y_ptr);

        REQUIRE(a_ptr->integral());
        REQUIRE(not b_ptr->integral());

        // this triggers a check of the values
        auto state = graph.initialize_state();
    }

    GIVEN("a in {-1, +1}, b in {0, 1}, y = a / b") {
        auto* a_ptr = graph.emplace_node<ConstantNode>(std::vector{-1, +1});
        auto* b_ptr = graph.emplace_node<ConstantNode>(std::vector{0, 1});
        auto* y_ptr = graph.emplace_node<DivideNode>(a_ptr, b_ptr);

        REQUIRE(a_ptr->integral());
        REQUIRE(b_ptr->integral());

        CHECK(y_ptr->max() == +1);  //  1 / 1
        CHECK(y_ptr->min() == -1);  // -1 / 1
    }

    GIVEN("a in {1}, b in {1, 2}, y = a / b") {
        auto* a_ptr = graph.emplace_node<ConstantNode>(std::vector{1, 1});
        auto* b_ptr = graph.emplace_node<ConstantNode>(std::vector{1, 2});
        auto* y_ptr = graph.emplace_node<DivideNode>(a_ptr, b_ptr);

        REQUIRE(a_ptr->integral());
        REQUIRE(b_ptr->integral());

        CHECK(y_ptr->max() == 1);   // 1 / 1
        CHECK(y_ptr->min() == .5);  // 1 / 2
    }

    GIVEN("a in {-1, +1}, b in [0, .5], y = a / b") {
        auto* a_ptr = graph.emplace_node<ConstantNode>(std::vector{-1, +1});
        auto* b_ptr = graph.emplace_node<ConstantNode>(std::vector{0., .5});
        auto* y_ptr = graph.emplace_node<DivideNode>(a_ptr, b_ptr);

        // Here we're exploiting our own inability to introspect b for the
        // purpose of the test.
        // The ConstantNode just sees that it's not integral so it's not able
        // to reason more than that.
        // In the future smarter introspection might break this test.
        REQUIRE(a_ptr->integral());
        REQUIRE(not b_ptr->integral());

        CHECK(y_ptr->max() >= std::numeric_limits<double>::max());     //  1 / eps
        CHECK(y_ptr->min() <= std::numeric_limits<double>::lowest());  // -1 / eps
    }

    GIVEN("a in {-1, +1}, b in {-1, 0}, y = a / b") {
        auto* a_ptr = graph.emplace_node<ConstantNode>(std::vector{-1, +1});
        auto* b_ptr = graph.emplace_node<ConstantNode>(std::vector{-1, 0});
        auto* y_ptr = graph.emplace_node<DivideNode>(a_ptr, b_ptr);

        REQUIRE(a_ptr->integral());
        REQUIRE(b_ptr->integral());

        CHECK(y_ptr->max() == 1);   //  -1 / -1
        CHECK(y_ptr->min() == -1);  // -1 / 1
    }

    GIVEN("a in {1}, b in {-2, -1}, y = a / b") {
        auto* a_ptr = graph.emplace_node<ConstantNode>(std::vector{1, 1});
        auto* b_ptr = graph.emplace_node<ConstantNode>(std::vector{-2, -1});
        auto* y_ptr = graph.emplace_node<DivideNode>(a_ptr, b_ptr);

        REQUIRE(a_ptr->integral());
        REQUIRE(b_ptr->integral());

        CHECK(y_ptr->max() == -.5);  // 1 / -2
        CHECK(y_ptr->min() == -1.);  // 1 / -1
    }

    GIVEN("a in {-1, +1}, b in [-.5, 0], y = a / b") {
        auto* a_ptr = graph.emplace_node<ConstantNode>(std::vector{-1, +1});
        auto* b_ptr = graph.emplace_node<ConstantNode>(std::vector{-.5, 0.});
        auto* y_ptr = graph.emplace_node<DivideNode>(a_ptr, b_ptr);

        // Here we're exploiting our own inability to introspect b for the
        // purpose of the test.
        // The ConstantNode just sees that it's not integral so it's not able
        // to reason more than that.
        // In the future smarter introspection might break this test.
        REQUIRE(a_ptr->integral());
        REQUIRE(not b_ptr->integral());

        CHECK(y_ptr->max() >= std::numeric_limits<double>::max());     //  -1 / eps
        CHECK(y_ptr->min() <= std::numeric_limits<double>::lowest());  // -1 / -eps
    }

    GIVEN("a = [-1, -1, 1, 1], b = [-1, .00000001, .00000001, +1]") {
        auto* a_ptr = graph.emplace_node<ConstantNode>(std::vector{-1, -1, 1, 1});
        auto* b_ptr = graph.emplace_node<ConstantNode>(std::vector{-1., .00000001, .00000001, 1.});
        auto* y_ptr = graph.emplace_node<DivideNode>(a_ptr, b_ptr);
        graph.emplace_node<ArrayValidationNode>(y_ptr);

        REQUIRE(a_ptr->integral());
        REQUIRE(not b_ptr->integral());

        // this triggers a check of the values by the validation node
        auto state = graph.initialize_state();
    }

    GIVEN("a in {-1, +1}, b in {-1, +1}, y = a / b") {
        auto* a_ptr = graph.emplace_node<ConstantNode>(std::vector{-1, +1});
        auto* b_ptr = graph.emplace_node<ConstantNode>(std::vector{-1, +1});
        auto* y_ptr = graph.emplace_node<DivideNode>(a_ptr, b_ptr);

        REQUIRE(a_ptr->integral());
        REQUIRE(b_ptr->integral());

        CHECK(y_ptr->max() == 1);
        CHECK(y_ptr->min() == -1);
    }

    GIVEN("a in {1}, b in {-2, 2}, y = a / b") {
        auto* a_ptr = graph.emplace_node<ConstantNode>(std::vector{1, 1});
        auto* b_ptr = graph.emplace_node<ConstantNode>(std::vector{-2, 2});
        auto* y_ptr = graph.emplace_node<DivideNode>(a_ptr, b_ptr);

        REQUIRE(a_ptr->integral());
        REQUIRE(b_ptr->integral());

        CHECK(y_ptr->max() == 1);   // 1 / 1
        CHECK(y_ptr->min() == -1);  // 1 / -1
    }

    GIVEN("a denominator with large domains") {
        auto* x_ptr = graph.emplace_node<ConstantNode>(1);

        // Get a max-domain integer. In the future we might lock InputNode down
        // more, but for now it's an easy way to get something "out of bounds".
        auto* y_ptr = graph.emplace_node<InputNode>(
            std::vector<ssize_t>{},
            std::numeric_limits<double>::lowest(),
            std::numeric_limits<double>::max(),
            true
        );
        REQUIRE(y_ptr->integral());  // otherwise the test doesn't make sense
        REQUIRE(y_ptr->min() <= std::numeric_limits<double>::lowest());
        REQUIRE(y_ptr->max() >= std::numeric_limits<double>::max());

        auto* a_ptr = graph.emplace_node<DivideNode>(x_ptr, y_ptr);

        CHECK(not a_ptr->integral());  // out of range so not integral for divide
        CHECK(a_ptr->min() <= std::numeric_limits<double>::lowest());
        CHECK(a_ptr->max() >= std::numeric_limits<double>::max());
    }

    GIVEN("a denominator with large integer domain") {
        auto* x_ptr = graph.emplace_node<ConstantNode>(1);

        // Get a max-domain integer. In the future we might lock InputNode down
        // more, but for now it's an easy way to get something "out of bounds".
        auto* y_ptr = graph.emplace_node<InputNode>(
            std::vector<ssize_t>{},
            0,
            2000000000000,  // very large integer value
            true
        );
        REQUIRE(y_ptr->integral());  // otherwise the test doesn't make sense

        auto* a_ptr = graph.emplace_node<DivideNode>(x_ptr, y_ptr);

        CHECK(not a_ptr->integral());
        CHECK(a_ptr->min() == 0);
        CHECK(a_ptr->max() == 1);  // used integer logic
    }
}

TEST_CASE("BinaryOpNode - SubtractNode") {
    auto graph = Graph();

    GIVEN("x = IntegerNode(-5, 5), a = 3, y = x - a") {
        auto* x_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{}, -5, 5);
        auto* a_ptr = graph.emplace_node<ConstantNode>(3);

        auto* y_ptr = graph.emplace_node<SubtractNode>(x_ptr, a_ptr);

        THEN("y's max/min/integral are as expected") {
            CHECK(y_ptr->max() == 2);
            CHECK(y_ptr->min() == -8);
            CHECK(y_ptr->integral());
        }
    }

    GIVEN("x = IntegerNode(-5, 5), a = -3, y = x - a") {
        auto* x_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{}, -5, 5);
        auto* a_ptr = graph.emplace_node<ConstantNode>(-3);

        auto* y_ptr = graph.emplace_node<SubtractNode>(x_ptr, a_ptr);

        THEN("y's max/min/integral are as expected") {
            CHECK(y_ptr->max() == 8);
            CHECK(y_ptr->min() == -2);
            CHECK(y_ptr->integral());
        }
    }

    GIVEN("x = IntegerNode(-5, 5), a = 3.5, y = x - a") {
        auto* x_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{}, -5, 5);
        auto* a_ptr = graph.emplace_node<ConstantNode>(3.5);

        auto* y_ptr = graph.emplace_node<SubtractNode>(x_ptr, a_ptr);

        THEN("y's max/min/integral are as expected") {
            CHECK(y_ptr->max() == 1.5);
            CHECK(y_ptr->min() == -8.5);
            CHECK(not y_ptr->integral());
        }
    }

    GIVEN("x = IntegerNode(-5, 5), y = IntegerNode(-3, 4), z = x - y") {
        auto* x_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{}, -5, 5);
        auto* y_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{}, -3, 4);

        auto* z_ptr = graph.emplace_node<SubtractNode>(x_ptr, y_ptr);

        THEN("z's max/min/integral are as expected") {
            CHECK(z_ptr->max() == 8);
            CHECK(z_ptr->min() == -9);
            CHECK(z_ptr->integral());
        }
    }

    // smoke test for checking predecessor sizeinfo
    GIVEN("x = Set(10), y = x[1:][-1:], z = x[:-1][-1:]") {
        auto* x_ptr = graph.emplace_node<SetNode>(10);
        auto* y_ptr = graph.emplace_node<BasicIndexingNode>(
            graph.emplace_node<BasicIndexingNode>(x_ptr, Slice(1, std::nullopt)),
            Slice(-1, std::nullopt)
        );
        auto* z_ptr = graph.emplace_node<BasicIndexingNode>(
            graph.emplace_node<BasicIndexingNode>(x_ptr, Slice(std::nullopt, -1)),
            Slice(-1, std::nullopt)
        );

        THEN("We can create y - z") { graph.emplace_node<SubtractNode>(y_ptr, z_ptr); }
    }

    // testing static arrays with the same size but different, broadcastable shape
    GIVEN("x = Integer(shape = {1, 2, 3, 4}), y = Integer(shape = {3, 2, 1, 4}), z = x - y") {
        auto* x_ptr = graph.emplace_node<IntegerNode>(std::initializer_list<ssize_t>{1, 2, 3, 4});
        graph.emplace_node<ArrayValidationNode>(x_ptr);
        auto* y_ptr = graph.emplace_node<IntegerNode>(std::initializer_list<ssize_t>{3, 2, 1, 4});
        graph.emplace_node<ArrayValidationNode>(y_ptr);

        REQUIRE_THROWS_WITH(
            graph.emplace_node<SubtractNode>(x_ptr, y_ptr),
            "arrays must have the same shape or one must be a scalar"
        );
        REQUIRE_THROWS_WITH(
            graph.emplace_node<SubtractNode>(y_ptr, x_ptr),
            "arrays must have the same shape or one must be a scalar"
        );
    }

    // testing dynamic arrays with the same size but different, broadcastable shape
    GIVEN(
        "x = DynamicArrayTestingNode(shape = {-1, 1, 3}), y = reshape(x, {-1, 3, 1}), z = x - y, "
        "y - x"
    ) {
        auto* x_ptr =
            graph.emplace_node<DynamicArrayTestingNode>(std::initializer_list<ssize_t>{-1, 1, 3});
        graph.emplace_node<ArrayValidationNode>(x_ptr);
        auto* y_ptr =
            graph.emplace_node<ReshapeNode>(x_ptr, std::initializer_list<ssize_t>{-1, 3, 1});
        graph.emplace_node<ArrayValidationNode>(y_ptr);

        REQUIRE_THROWS_WITH(
            graph.emplace_node<SubtractNode>(x_ptr, y_ptr),
            "arrays must have the same shape or one must be a scalar"
        );
        REQUIRE_THROWS_WITH(
            graph.emplace_node<SubtractNode>(y_ptr, x_ptr),
            "arrays must have the same shape or one must be a scalar"
        );
    }
}

TEST_CASE("BinaryOpNode - BinaryExpressionOpNode") {
    auto graph = Graph();

    GIVEN("A expression computing -3 * (x + y), an integer node, and the BinaryExpressionOpNode") {
        auto expression = Graph();
        expression.set_objective(expression.emplace_node<MultiplyNode>(
            expression.emplace_node<AddNode>(
                expression.emplace_node<InputNode>(), expression.emplace_node<InputNode>()
            ),
            expression.emplace_node<ConstantNode>(-3)
        ));
        expression.topological_sort();
        REQUIRE(not expression.objective()->integral());

        auto* i_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{});
        auto* c_ptr = graph.emplace_node<AddNode>(i_ptr, graph.emplace_node<ConstantNode>(0.4));
        auto* d_ptr = graph.emplace_node<AddNode>(i_ptr, graph.emplace_node<ConstantNode>(0.6));

        auto* binexp_ptr = graph.emplace_node<BinaryExpressionOpNode>(
            op::binary_expression_op{std::move(expression)}, c_ptr, d_ptr
        );

        auto state = graph.empty_state();
        i_ptr->initialize_state(state, {1});
        graph.initialize_state(state);

        THEN("The output of the BinaryExpressionOpNode is correct") {
            CHECK_THAT(binexp_ptr->view(state), RangeEquals({-9.0}));
        }
    }

    GIVEN("A expression computing -3 * (x + y), an integer node, and the BinaryExpressionOpNode") {
        auto expression = Graph();
        auto* inp0_ptr = expression.emplace_node<InputNode>(std::vector<ssize_t>{}, 0, 2, false);
        auto* inp1_ptr = expression.emplace_node<InputNode>(std::vector<ssize_t>{}, -5, -1, false);

        expression.set_objective(expression.emplace_node<MultiplyNode>(
            expression.emplace_node<AddNode>(inp0_ptr, inp1_ptr),
            expression.emplace_node<ConstantNode>(-3)
        ));
        expression.topological_sort();
        REQUIRE(not expression.objective()->integral());
        REQUIRE(expression.objective()->min() == -3);
        REQUIRE(expression.objective()->max() == 15);

        auto* i_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{}, 0, 2);
        auto* c_ptr = graph.emplace_node<AddNode>(i_ptr, graph.emplace_node<ConstantNode>(-4.5));

        auto* binexp_ptr = graph.emplace_node<BinaryExpressionOpNode>(
            op::binary_expression_op{std::move(expression)}, i_ptr, c_ptr
        );

        auto state = graph.empty_state();
        i_ptr->initialize_state(state, {1});
        graph.initialize_state(state);

        THEN("The output of the BinaryExpressionOpNode is correct") {
            CHECK_THAT(binexp_ptr->view(state), RangeEquals({7.5}));
        }
    }

    GIVEN(
        "A expression computing -3 * (x + y) over integers, an integer node, and the "
        "BinaryExpressionOpNode"
    ) {
        auto expression = Graph();
        expression.set_objective(expression.emplace_node<MultiplyNode>(
            expression.emplace_node<AddNode>(
                expression.emplace_node<InputNode>(
                    std::vector<ssize_t>{}, std::nullopt, std::nullopt, true
                ),
                expression.emplace_node<InputNode>(
                    std::vector<ssize_t>{}, std::nullopt, std::nullopt, true
                )
            ),
            expression.emplace_node<ConstantNode>(-3)
        ));
        expression.topological_sort();

        REQUIRE(expression.objective()->integral());

        auto* i_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{});
        auto* j_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{});

        auto exp_op1 = op::binary_expression_op{std::move(expression)};
        auto exp_op2 = exp_op1;

        auto* binexp_ptr =
            graph.emplace_node<BinaryExpressionOpNode>(std::move(exp_op1), i_ptr, j_ptr);

        THEN("The BinaryExpressionOpNode is integral") { CHECK(binexp_ptr->integral()); }

        AND_GIVEN("A non-integral predecessor node") {
            auto* a_ptr = graph.emplace_node<AddNode>(i_ptr, graph.emplace_node<ConstantNode>(1.3));
            CHECK_THROWS(BinaryExpressionOpNode(std::move(exp_op2), a_ptr, j_ptr));
        }
    }

    GIVEN("Two different expressions") {
        auto exp0 = Graph();
        exp0.emplace_node<InputNode>();
        exp0.set_objective(exp0.emplace_node<InputNode>());
        exp0.topological_sort();

        auto exp1 = Graph();
        exp1.emplace_node<InputNode>();
        exp1.set_objective(exp1.emplace_node<InputNode>(std::vector<ssize_t>{}, -5, 5, false));
        exp1.topological_sort();

        auto* i_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{}, -5, 5);
        auto* j_ptr = graph.emplace_node<IntegerNode>(std::vector<ssize_t>{}, -5, 5);

        THEN("BinaryExpressionNodes created from them show as unequal to each") {
            auto* binexp0_ptr = graph.emplace_node<BinaryExpressionOpNode>(
                op::binary_expression_op{std::move(exp0)}, i_ptr, j_ptr
            );
            auto op1 = op::binary_expression_op{std::move(exp1)};
            auto op1_copy = op::binary_expression_op(op1);
            auto* binexp1_ptr =
                graph.emplace_node<BinaryExpressionOpNode>(std::move(op1), i_ptr, j_ptr);
            auto* binexp1_copy_ptr =
                graph.emplace_node<BinaryExpressionOpNode>(std::move(op1_copy), i_ptr, j_ptr);

            CHECK(binexp0_ptr->equal_to(*binexp0_ptr));
            CHECK(binexp1_ptr->equal_to(*binexp1_ptr));
            CHECK(not binexp0_ptr->equal_to(*binexp1_ptr));
            CHECK(binexp1_ptr->equal_to(*binexp1_copy_ptr));
        }
    }
}

}  // namespace dwave::optimization
