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

#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_all.hpp>

#include "dwave-optimization/graph.hpp"
#include "dwave-optimization/nodes/binaryop.hpp"
#include "dwave-optimization/nodes/collections.hpp"
#include "dwave-optimization/nodes/constants.hpp"
#include "dwave-optimization/nodes/flow.hpp"
#include "dwave-optimization/nodes/inputs.hpp"
#include "dwave-optimization/nodes/lambda.hpp"
#include "dwave-optimization/nodes/numbers.hpp"
#include "dwave-optimization/nodes/reduce.hpp"
#include "dwave-optimization/nodes/testing.hpp"
#include "dwave-optimization/nodes/unaryop.hpp"

namespace dwave::optimization {

using Catch::Matchers::RangeEquals;

TEST_CASE("AccumulateZipNode") {
    auto graph = Graph();

    GIVEN("An zero arg expression") {
        auto expression = Graph();
        expression.set_objective(expression.emplace_node<ConstantNode>(std::vector{1.0}));
        expression.topological_sort();

        THEN("We get an exception trying to use it with an AccumulateZipNode") {
            CHECK_THROWS_AS(
                AccumulateZipNode(std::move(expression), std::vector<ArrayNode*>{}, 0.0),
                std::invalid_argument
            );
        }
    }

    GIVEN("Two constant vector nodes and an expression") {
        std::vector<double> i = {0, 1, 2, 2};
        std::vector<double> j = {1, 2, 4, 3};

        auto args = std::vector<ArrayNode*>{
            graph.emplace_node<ConstantNode>(i), graph.emplace_node<ConstantNode>(j)
        };

        // x0 * x1 + x2
        auto expression = Graph();
        std::vector<InputNode*> inputs = {
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar())
        };
        auto output_ptr = expression.emplace_node<AddNode>(
            expression.emplace_node<MultiplyNode>(inputs[1], inputs[2]), inputs[0]
        );
        expression.set_objective(output_ptr);
        expression.topological_sort();

        THEN("We can create a accumulate node") {
            auto accumulate_ptr =
                graph.emplace_node<AccumulateZipNode>(std::move(expression), args, 5.0);

            AND_WHEN("We initialize a state") {
                auto state = graph.initialize_state();

                THEN("The state is correct") {
                    CHECK(
                        std::ranges::equal(accumulate_ptr->view(state), std::vector{5, 7, 15, 21})
                    );
                }
            }
        }

        AND_GIVEN("A scalar node") {
            IntegerNode* initial =
                graph.emplace_node<IntegerNode>(std::initializer_list<ssize_t>{}, -10, 10);

            THEN("We can create a accumulate node with a non-constant initial value") {
                auto accumulate_ptr =
                    graph.emplace_node<AccumulateZipNode>(std::move(expression), args, initial);

                AND_WHEN("We initialize a state") {
                    auto state = graph.empty_state();
                    initial->initialize_state(state, {5.0});
                    graph.initialize_state(state);

                    THEN("The state is correct") {
                        CHECK(
                            std::ranges::equal(
                                accumulate_ptr->view(state), std::vector{5, 7, 15, 21}
                            )
                        );
                    }

                    AND_WHEN("We mutate the initial value and propagate") {
                        initial->set_value(state, 0, -3.0);
                        graph.propagate(state);

                        THEN("The state is correct") {
                            CHECK(
                                std::ranges::equal(
                                    accumulate_ptr->view(state), std::vector{-3.0, -1.0, 7.0, 13.0}
                                )
                            );
                        }
                    }
                }
            }
        }
    }

    GIVEN("Two integer nodes and a more complicated expression") {
        auto i_ptr = graph.emplace_node<IntegerNode>(std::initializer_list<ssize_t>{5}, -10, 10);
        auto j_ptr = graph.emplace_node<IntegerNode>(std::initializer_list<ssize_t>{5}, -10, 10);

        // (x0 + 1) * x1 - x2 + 5
        auto expression = Graph();
        std::vector<InputNode*> inputs = {
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar())
        };
        auto output_ptr = expression.emplace_node<AddNode>(
            expression.emplace_node<SubtractNode>(
                expression.emplace_node<MultiplyNode>(
                    expression.emplace_node<AddNode>(
                        inputs[1], expression.emplace_node<ConstantNode>(1)
                    ),
                    inputs[2]
                ),
                inputs[0]
            ),
            expression.emplace_node<ConstantNode>(5)
        );
        expression.set_objective(output_ptr);
        expression.topological_sort();

        THEN("We can create a lambda node") {
            std::vector<ArrayNode*> args({i_ptr, j_ptr});

            auto accumulate_ptr =
                graph.emplace_node<AccumulateZipNode>(std::move(expression), args, 6.0);

            auto validation_ptr = graph.emplace_node<ArrayValidationNode>(accumulate_ptr);

            AND_WHEN("We initialize a state") {
                auto state = graph.initialize_state();

                THEN("The state is correct") {
                    CHECK(
                        std::ranges::equal(
                            accumulate_ptr->view(state), std::vector{-1, 6, -1, 6, -1}
                        )
                    );
                }

                AND_WHEN("We mutate the integers and propagate") {
                    i_ptr->set_value(state, 4, 4);
                    j_ptr->set_value(state, 4, 5);

                    i_ptr->set_value(state, 0, 3);
                    j_ptr->set_value(state, 0, -1);

                    j_ptr->set_value(state, 3, 7);

                    i_ptr->propagate(state);  // [3, 0, 0, 0, 4]
                    j_ptr->propagate(state);  // [-1, 0, 0, 7, 5]
                    accumulate_ptr->propagate(state);
                    validation_ptr->propagate(state);

                    THEN("The state is correct") {
                        CHECK(
                            std::ranges::equal(
                                accumulate_ptr->view(state), std::vector{-5, 10, -5, 17, 13}
                            )
                        );
                    }
                }
            }
        }
    }

    GIVEN(
        "Two integer nodes and an expression that produces nans when initialized with "
        "infinities"
    ) {
        auto i_ptr = graph.emplace_node<IntegerNode>(std::initializer_list<ssize_t>{5}, -10, 10);
        auto j_ptr = graph.emplace_node<IntegerNode>(std::initializer_list<ssize_t>{5}, -10, 10);

        // (x0 - x1) * x2
        auto expression = Graph();
        std::vector<InputNode*> inputs = {
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar())
        };
        auto output_ptr = expression.emplace_node<MultiplyNode>(
            expression.emplace_node<SubtractNode>(inputs[0], inputs[1]), inputs[2]
        );

        expression.set_objective(output_ptr);
        expression.topological_sort();

        THEN("We can create a lambda node and initialize a state") {
            std::vector<ArrayNode*> args({i_ptr, j_ptr});

            auto accumulate_ptr =
                graph.emplace_node<AccumulateZipNode>(std::move(expression), args, 0.0);

            graph.emplace_node<ArrayValidationNode>(accumulate_ptr);

            AND_WHEN("We initialize a state") {
                auto state = graph.empty_state();
                i_ptr->initialize_state(state, {1, 1, 1, 1, 1});
                j_ptr->initialize_state(state, {1, 1, 1, 1, 1});
                graph.initialize_state(state);

                THEN("The output is correct") {
                    CHECK_THAT(accumulate_ptr->view(state), RangeEquals({-1, -2, -3, -4, -5}));
                }
            }
        }
    }

    GIVEN("Three integer nodes and an expression") {
        auto i_ptr = graph.emplace_node<IntegerNode>(std::initializer_list<ssize_t>{5}, 0, 100);
        auto j_ptr = graph.emplace_node<IntegerNode>(std::initializer_list<ssize_t>{5}, 0, 100);

        // max(x0 + x2, x1)
        auto expression = Graph();
        std::vector<InputNode*> inputs = {
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar())
        };
        auto output_ptr = expression.emplace_node<MaximumNode>(
            expression.emplace_node<AddNode>(inputs[1], inputs[0]), inputs[2]
        );
        expression.set_objective(output_ptr);
        expression.topological_sort();

        THEN("We can create a lambda node with basic functions and logic control") {
            std::vector<ArrayNode*> args({i_ptr, j_ptr});

            auto accumulate_ptr =
                graph.emplace_node<AccumulateZipNode>(std::move(expression), args, 0.0);

            auto validation_ptr = graph.emplace_node<ArrayValidationNode>(accumulate_ptr);

            AND_WHEN("We initialize a state") {
                auto state = graph.empty_state();
                i_ptr->initialize_state(state, {0, 1, 2, 3, 4});
                j_ptr->initialize_state(state, {10, 10, 20, 30, 32});

                graph.initialize_state(state);

                THEN("The state is correct") {
                    CHECK(
                        std::ranges::equal(
                            accumulate_ptr->view(state), std::vector{10, 11, 20, 30, 34}
                        )
                    );
                }

                AND_WHEN("We mutate the integers and propagate") {
                    i_ptr->set_value(state, 4, 5);

                    j_ptr->set_value(state, 1, 15);
                    j_ptr->set_value(state, 2, 15);

                    i_ptr->propagate(state);  // [0, 1, 2, 3, 5]
                    j_ptr->propagate(state);  // [10, 15, 15, 30, 32]
                    accumulate_ptr->propagate(state);
                    validation_ptr->propagate(state);

                    THEN("The state is correct") {
                        CHECK(
                            std::ranges::equal(
                                accumulate_ptr->view(state), std::vector{10, 15, 17, 30, 35}
                            )
                        );
                    }
                }
            }
        }
    }

    GIVEN("A non-integral constant node") {
        std::vector<double> i = {0, 1, 2, 2.5};

        auto args = std::vector<ArrayNode*>{graph.emplace_node<ConstantNode>(i)};

        THEN("We can't create a AccumulateZipNode with an expression with decision variables") {
            auto expression = Graph();
            std::vector<InputNode*> inputs = {
                expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
                expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
            };
            expression.set_objective(
                expression.emplace_node<AddNode>(inputs[0], expression.emplace_node<IntegerNode>())
            );
            expression.topological_sort();

            CHECK_THROWS(graph.emplace_node<AccumulateZipNode>(std::move(expression), args, 0.0));
        }

        THEN("We can't create a AccumulateZipNode with non-scalar nodes") {
            auto expression = Graph();
            std::vector<InputNode*> inputs = {
                expression.emplace_node<InputNode>(std::vector<ssize_t>{2}, 0, 10, false),
                expression.emplace_node<InputNode>(std::vector<ssize_t>{2}, 0, 10, false),
            };
            expression.set_objective(expression.emplace_node<MinNode>(
                expression.emplace_node<AddNode>(inputs[0], inputs[1])
            ));
            expression.topological_sort();

            CHECK_THROWS(graph.emplace_node<AccumulateZipNode>(std::move(expression), args, 0.0));
        }

        THEN(
            "We can't create a AccumulateZipNode with an expression that has inputs with a smaller "
            "domain"
        ) {
            auto expression = Graph();
            std::vector<InputNode*> inputs = {
                expression.emplace_node<InputNode>(std::vector<ssize_t>{}, 0, 1, false),
                expression.emplace_node<InputNode>(std::vector<ssize_t>{}, 0, 1, false),
            };
            expression.set_objective(expression.emplace_node<AddNode>(inputs[0], inputs[1]));
            expression.topological_sort();
            CHECK_THROWS(graph.emplace_node<AccumulateZipNode>(std::move(expression), args, 0.0));
        }

        THEN(
            "We can't create a AccumulateZipNode with an expression that has inputs with an "
            "integral "
            "domain"
        ) {
            auto expression = Graph();
            std::vector<InputNode*> inputs = {
                expression.emplace_node<InputNode>(std::vector<ssize_t>{}, 0, 10, true),
                expression.emplace_node<InputNode>(std::vector<ssize_t>{}, 0, 10, true),
            };
            expression.set_objective(expression.emplace_node<AddNode>(inputs[0], inputs[1]));
            expression.topological_sort();
            CHECK_THROWS(graph.emplace_node<AccumulateZipNode>(std::move(expression), args, 0.0));
        }

        THEN(
            "We can't create a AccumulateZipNode with an initial value larger than allowed by the "
            "first input"
        ) {
            auto expression = std::make_shared<Graph>();
            std::vector<InputNode*> inputs = {
                expression->emplace_node<InputNode>(std::vector<ssize_t>{}, -10, 10, false),
                expression->emplace_node<InputNode>(std::vector<ssize_t>{}, -10, 10, false),
            };
            expression->set_objective(inputs[0]);
            expression->topological_sort();

            CHECK_THROWS(graph.emplace_node<AccumulateZipNode>(expression, args, -11.0));
            CHECK_THROWS(graph.emplace_node<AccumulateZipNode>(expression, args, +11.0));
            CHECK_THROWS(graph.emplace_node<AccumulateZipNode>(
                expression, args, graph.emplace_node<IntegerNode>(std::vector<ssize_t>{}, -11, 10)
            ));
            CHECK_THROWS(graph.emplace_node<AccumulateZipNode>(
                expression, args, graph.emplace_node<IntegerNode>(std::vector<ssize_t>{}, -10, 11)
            ));
        }
    }

    GIVEN("An integral constant node") {
        std::vector<double> i = {0, 1, 2};

        auto args = std::vector<ArrayNode*>{graph.emplace_node<ConstantNode>(i)};

        THEN(
            "We can't create a AccumulateZipNode with an expression that has inputs with an "
            "integral "
            "domain, and output that is non-integral"
        ) {
            auto expression = Graph();
            std::vector<InputNode*> inputs = {
                expression.emplace_node<InputNode>(std::vector<ssize_t>{}, 0, 10, true),
                expression.emplace_node<InputNode>(std::vector<ssize_t>{}, 0, 10, true),
            };
            expression.set_objective(expression.emplace_node<AddNode>(
                inputs[0],
                expression.emplace_node<MultiplyNode>(
                    expression.emplace_node<ConstantNode>(0.5), inputs[1]
                )
            ));
            expression.topological_sort();
            CHECK_THROWS(graph.emplace_node<AccumulateZipNode>(std::move(expression), args, 0.0));
        }
    }

    GIVEN("A set node and an expression") {
        auto set_ptr = graph.emplace_node<SetNode>(10);

        auto expression = Graph();
        std::vector<InputNode*> inputs = {
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
        };
        expression.set_objective(expression.emplace_node<AddNode>(inputs[0], inputs[1]));
        expression.topological_sort();

        THEN("We create and initialize a AccumulateZipNode") {
            auto accumulatezip_ptr = graph.emplace_node<AccumulateZipNode>(
                std::move(expression), std::vector<ArrayNode*>{set_ptr}, 0.0
            );

            auto state = graph.initialize_state();

            AND_WHEN("We modify the set variable and propagate") {
                set_ptr->assign(state, {1, 3, 8});
                graph.propose(state, {set_ptr});

                THEN("The AccumulateZipNode has the correct size and state") {
                    REQUIRE(accumulatezip_ptr->size(state) == 3);
                    CHECK_THAT(accumulatezip_ptr->view(state), RangeEquals({1, 4, 12}));
                }

                AND_WHEN("We modify the set variable, propagate and revert") {
                    set_ptr->assign(state, {3, 6});
                    REQUIRE_THAT(set_ptr->view(state), RangeEquals({3, 6}));

                    set_ptr->propagate(state);
                    accumulatezip_ptr->propagate(state);

                    REQUIRE(accumulatezip_ptr->size(state) == 2);
                    REQUIRE_THAT(accumulatezip_ptr->view(state), RangeEquals({3, 9}));

                    set_ptr->revert(state);
                    accumulatezip_ptr->revert(state);

                    THEN("The AccumulateZipNode has the correct size and state") {
                        REQUIRE(accumulatezip_ptr->size(state) == 3);
                        CHECK_THAT(accumulatezip_ptr->view(state), RangeEquals({1, 4, 12}));
                    }
                }
            }
        }
    }

    SECTION("equality") {
        auto* i0_ptr = graph.emplace_node<ConstantNode>(std::vector<double>{0, 1, 2, 2});
        auto* i1_ptr = graph.emplace_node<ConstantNode>(std::vector<double>{0, 1, 2, 2});

        auto* j0_ptr = graph.emplace_node<ConstantNode>(std::vector<double>{1, 2, 4, 3});
        auto* j1_ptr = graph.emplace_node<ConstantNode>(std::vector<double>{1, 2, 4, 3});

        // x0 * x1 + x2
        auto make_expression = []() -> std::shared_ptr<Graph> {
            auto expression = Graph();

            std::vector<InputNode*> inputs = {
                expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
                expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
                expression.emplace_node<InputNode>(InputNode::unbounded_scalar())
            };
            auto output_ptr = expression.emplace_node<AddNode>(
                expression.emplace_node<MultiplyNode>(inputs[1], inputs[2]), inputs[0]
            );
            expression.set_objective(output_ptr);
            expression.topological_sort();

            return std::make_shared<Graph>(std::move(expression));
        };

        auto expr0_ptr = make_expression();
        auto expr1_ptr = make_expression();

        Node* a_ptr = graph.emplace_node<AccumulateZipNode>(
            expr0_ptr, std::vector<ArrayNode*>{i0_ptr, j0_ptr}, 5.0
        );
        Node* b_ptr = graph.emplace_node<AccumulateZipNode>(
            expr0_ptr, std::vector<ArrayNode*>{i0_ptr, j0_ptr}, 5.0
        );
        Node* c_ptr = graph.emplace_node<AccumulateZipNode>(
            expr1_ptr, std::vector<ArrayNode*>{i0_ptr, j0_ptr}, 5.0
        );
        Node* d_ptr = graph.emplace_node<AccumulateZipNode>(
            expr0_ptr, std::vector<ArrayNode*>{i1_ptr, j0_ptr}, 5.0
        );
        Node* e_ptr = graph.emplace_node<AccumulateZipNode>(
            expr0_ptr, std::vector<ArrayNode*>{i0_ptr, j1_ptr}, 5.0
        );
        Node* f_ptr = graph.emplace_node<AccumulateZipNode>(
            expr0_ptr, std::vector<ArrayNode*>{i0_ptr, j0_ptr}, 4.0
        );

        CHECK(a_ptr->equal_to(*a_ptr));
        CHECK(a_ptr->equal_to(*b_ptr));
        CHECK(not a_ptr->equal_to(*i0_ptr));
        CHECK(not a_ptr->equal_to(*c_ptr));
        CHECK(not a_ptr->equal_to(*d_ptr));
        CHECK(not a_ptr->equal_to(*e_ptr));
        CHECK(not a_ptr->equal_to(*f_ptr));
    }

    SECTION("predecessor replacement") {
        auto* i0_ptr = graph.emplace_node<ConstantNode>(std::vector<double>{0, 1, 2, 2});
        auto* i1_ptr = graph.emplace_node<ConstantNode>(std::vector<double>{1, 2, 2, 0});

        auto* j0_ptr = graph.emplace_node<ConstantNode>(std::vector<double>{1, 2, 4, 3});
        auto* j1_ptr = graph.emplace_node<ConstantNode>(std::vector<double>{2, 4, 3, 1});

        auto* init0_ptr = graph.emplace_node<ConstantNode>(5);
        auto* init1_ptr = graph.emplace_node<ConstantNode>(6);

        // x0 * x1 + x2
        auto make_expression = []() -> std::shared_ptr<Graph> {
            auto expression = Graph();

            std::vector<InputNode*> inputs = {
                expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
                expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
                expression.emplace_node<InputNode>(InputNode::unbounded_scalar())
            };
            auto output_ptr = expression.emplace_node<AddNode>(
                expression.emplace_node<MultiplyNode>(inputs[1], inputs[2]), inputs[0]
            );
            expression.set_objective(output_ptr);
            expression.topological_sort();

            return std::make_shared<Graph>(std::move(expression));
        };

        auto* acc_ptr = graph.emplace_node<AccumulateZipNode>(
            make_expression(), std::vector<ArrayNode*>{i0_ptr, j0_ptr}, init0_ptr
        );

        i1_ptr->take_successors(*i0_ptr);
        j1_ptr->take_successors(*j0_ptr);
        init1_ptr->take_successors(*init0_ptr);

        CHECK_THAT(acc_ptr->predecessors(), RangeEquals({init1_ptr, i1_ptr, j1_ptr}));

        auto state = graph.initialize_state();

        CHECK_THAT(acc_ptr->view(state), RangeEquals({8, 16, 22, 22}));
    }

    SECTION("Predecessor replacement with dynamic size") {
        auto* x0_ptr = graph.emplace_node<SetNode>(10);
        auto* x1_ptr = graph.emplace_node<SetNode>(10);

        // a + b
        auto expression = Graph();
        std::vector<InputNode*> inputs = {
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
        };
        expression.set_objective(expression.emplace_node<AddNode>(inputs[0], inputs[1]));
        expression.topological_sort();

        auto* acc_ptr = graph.emplace_node<AccumulateZipNode>(
            std::make_shared<Graph>(std::move(expression)), std::vector<ArrayNode*>{x0_ptr}, 0.0
        );

        x1_ptr->take_successors(*x0_ptr);

        CHECK_THAT(acc_ptr->predecessors(), RangeEquals({x1_ptr}));

        THEN("SizeInfo is still valid") {
            // The size of acc_ptr is the size of its first operand
            CHECK(acc_ptr->sizeinfo() == x1_ptr->sizeinfo());
        }
    }
}

TEST_CASE("NaryExpressionOpNode") {
    auto graph = Graph();

    GIVEN("10 integers and a 10-ary expression") {
        auto expr = Graph();
        auto inputs =
            std::views::iota(0, 10) |
            std::views::transform([&expr](int) { return expr.emplace_node<InputNode>(); }) |
            std::ranges::to<std::vector>();
        AddNode* sum = expr.emplace_node<AddNode>(inputs[0], inputs[1]);
        std::ranges::for_each(inputs.begin() + 2, inputs.end(), [&expr, &sum](auto input) {
            sum = expr.emplace_node<AddNode>(sum, input);
        });
        expr.set_objective(sum);
        expr.topological_sort();

        auto decs = std::views::iota(0, 10) | std::views::transform([&graph](int) {
                        return graph.emplace_node<IntegerNode>(std::vector<ssize_t>{2, 3});
                    }) |
                    std::ranges::to<std::vector>();

        std::vector<ArrayNode*> arrs =
            decs | std::views::transform([](auto* dec) { return static_cast<ArrayNode*>(dec); }) |
            std::ranges::to<std::vector>();

        NaryExpressionOpNode* out = graph.emplace_node<NaryExpressionOpNode>(std::move(expr), arrs);

        graph.emplace_node<ArrayValidationNode>(out);

        CHECK_THAT(out->shape(), RangeEquals({2, 3}));

        AND_GIVEN("A state on the model") {
            auto state = graph.empty_state();

            for (auto* i : decs) {
                i->initialize_state(state, std::views::iota(0, 6) | std::ranges::to<std::vector>());
            };

            graph.initialize_state(state);

            THEN("The state is correct after initialization") {
                CHECK_THAT(
                    out->view(state), RangeEquals({0 * 10, 1 * 10, 2 * 10, 3 * 10, 4 * 10, 5 * 10})
                );
            }

            AND_WHEN("We mutate the state a propagate") {
                decs[3]->set_value(state, 3, 4);
                graph.propagate(state);
                THEN("The state is still correct") {
                    CHECK_THAT(
                        out->view(state),
                        RangeEquals({0 * 10, 1 * 10, 2 * 10, 4 + 3 * 9, 4 * 10, 5 * 10})
                    );
                }

                AND_WHEN("We commit") {
                    graph.commit(state);
                    THEN("The state is still correct") {
                        CHECK_THAT(
                            out->view(state),
                            RangeEquals({0 * 10, 1 * 10, 2 * 10, 4 + 3 * 9, 4 * 10, 5 * 10})
                        );
                    }
                }

                AND_WHEN("We revert") {
                    graph.revert(state);
                    THEN("The state is still correct") {
                        CHECK_THAT(
                            out->view(state),
                            RangeEquals({0 * 10, 1 * 10, 2 * 10, 3 * 10, 4 * 10, 5 * 10})
                        );
                    }
                }
            }
        }
    }

    GIVEN("A set node and a ternary expression") {
        auto set_ptr = graph.emplace_node<SetNode>(10);

        auto expression = Graph();
        std::vector<InputNode*> inputs = {
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
            expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
        };
        expression.set_objective(expression.emplace_node<AddNode>(
            inputs[0], expression.emplace_node<MultiplyNode>(inputs[1], inputs[2])
        ));
        expression.topological_sort();

        THEN("We create and initialize a NaryExpressionOpNode") {
            auto naryop_ptr = graph.emplace_node<NaryExpressionOpNode>(
                std::move(expression), std::vector<ArrayNode*>{set_ptr, set_ptr, set_ptr}
            );
            graph.emplace_node<ArrayValidationNode>(naryop_ptr);

            auto state = graph.initialize_state();

            AND_WHEN("We modify the set variable and propagate") {
                set_ptr->assign(state, {1, 3, 8});
                graph.propose(state, {set_ptr});

                THEN("The NaryExpressionOpNode has the correct size and state") {
                    REQUIRE(naryop_ptr->size(state) == 3);
                    CHECK_THAT(naryop_ptr->view(state), RangeEquals({2, 12, 72}));
                }

                AND_WHEN("We modify the set variable, propagate and revert") {
                    set_ptr->assign(state, {3, 6});

                    graph.propagate(state);

                    CHECK_THAT(naryop_ptr->view(state), RangeEquals({12, 42}));

                    set_ptr->revert(state);
                    naryop_ptr->revert(state);

                    THEN("The NaryExpressionOpNode has the correct size and state") {
                        REQUIRE(naryop_ptr->size(state) == 3);
                        CHECK_THAT(naryop_ptr->view(state), RangeEquals({2, 12, 72}));
                    }
                }
            }
        }
    }

    SECTION("equality") {
        auto* i0_ptr = graph.emplace_node<ConstantNode>(std::vector<double>{0, 1, 2, 2});
        auto* i1_ptr = graph.emplace_node<ConstantNode>(std::vector<double>{0, 1, 2, 2});

        auto* j0_ptr = graph.emplace_node<ConstantNode>(std::vector<double>{1, 2, 4, 3});
        auto* j1_ptr = graph.emplace_node<ConstantNode>(std::vector<double>{1, 2, 4, 3});

        // x0 * x1 + x2
        auto make_expression = []() -> std::shared_ptr<Graph> {
            auto expression = Graph();

            std::vector<InputNode*> inputs = {
                expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
                expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
            };
            auto output_ptr = expression.emplace_node<AddNode>(inputs[0], inputs[1]);
            expression.set_objective(output_ptr);
            expression.topological_sort();

            return std::make_shared<Graph>(std::move(expression));
        };

        auto expr0_ptr = make_expression();
        auto expr1_ptr = make_expression();

        Node* a_ptr = graph.emplace_node<NaryExpressionOpNode>(
            expr0_ptr, std::vector<ArrayNode*>{i0_ptr, j0_ptr}
        );
        Node* b_ptr = graph.emplace_node<NaryExpressionOpNode>(
            expr0_ptr, std::vector<ArrayNode*>{i0_ptr, j0_ptr}
        );
        Node* c_ptr = graph.emplace_node<NaryExpressionOpNode>(
            expr1_ptr, std::vector<ArrayNode*>{i0_ptr, j0_ptr}
        );
        Node* d_ptr = graph.emplace_node<NaryExpressionOpNode>(
            expr0_ptr, std::vector<ArrayNode*>{i1_ptr, j0_ptr}
        );
        Node* e_ptr = graph.emplace_node<NaryExpressionOpNode>(
            expr0_ptr, std::vector<ArrayNode*>{i0_ptr, j1_ptr}
        );

        CHECK(a_ptr->equal_to(*a_ptr));
        CHECK(a_ptr->equal_to(*b_ptr));
        CHECK(not a_ptr->equal_to(*i0_ptr));
        CHECK(not a_ptr->equal_to(*c_ptr));
        CHECK(not a_ptr->equal_to(*d_ptr));
        CHECK(not a_ptr->equal_to(*e_ptr));
    }

    SECTION("predecessor replacement") {
        auto* i0_ptr = graph.emplace_node<ConstantNode>(std::vector<double>{0, 1, 2, 2});
        auto* i1_ptr = graph.emplace_node<ConstantNode>(std::vector<double>{1, 2, 2, 0});

        auto* j0_ptr = graph.emplace_node<ConstantNode>(std::vector<double>{1, 2, 4, 3});
        auto* j1_ptr = graph.emplace_node<ConstantNode>(std::vector<double>{2, 4, 3, 1});

        // x0 * x1 + x2
        auto make_expression = []() -> std::shared_ptr<Graph> {
            auto expression = Graph();

            std::vector<InputNode*> inputs = {
                expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
                expression.emplace_node<InputNode>(InputNode::unbounded_scalar()),
            };
            auto output_ptr = expression.emplace_node<AddNode>(inputs[0], inputs[1]);
            expression.set_objective(output_ptr);
            expression.topological_sort();

            return std::make_shared<Graph>(std::move(expression));
        };

        auto* acc_ptr = graph.emplace_node<NaryExpressionOpNode>(
            make_expression(), std::vector<ArrayNode*>{i0_ptr, j0_ptr}
        );

        i1_ptr->take_successors(*i0_ptr);
        j1_ptr->take_successors(*j0_ptr);

        CHECK_THAT(acc_ptr->predecessors(), RangeEquals({i1_ptr, j1_ptr}));

        auto state = graph.initialize_state();

        CHECK_THAT(acc_ptr->view(state), RangeEquals({3, 6, 5, 1}));
    }
}

}  // namespace dwave::optimization
