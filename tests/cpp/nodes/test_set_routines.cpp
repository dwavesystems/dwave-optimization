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

#include <vector>

#include <catch2/benchmark/catch_benchmark_all.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_all.hpp>

#include "dwave-optimization/nodes/collections.hpp"
#include "dwave-optimization/nodes/constants.hpp"
#include "dwave-optimization/nodes/numbers.hpp"
#include "dwave-optimization/nodes/set_routines.hpp"
#include "dwave-optimization/nodes/testing.hpp"

using Catch::Matchers::RangeEquals;

namespace dwave::optimization {

TEST_CASE("IsDisjointCoverNode") {
    auto graph = Graph();

    GIVEN("Two constant nodes that are disjoint") {
        auto c1_ptr = graph.emplace_node<ConstantNode>(std::vector{0, 1, 2});
        auto c2_ptr = graph.emplace_node<ConstantNode>(std::vector{3, 4});
        std::vector<ArrayNode*> sets{c1_ptr, c2_ptr};

        THEN("We can construct a IsDisjointCover node") {
            auto dc_ptr = graph.emplace_node<IsDisjointCoverNode>(sets, 5);
            graph.emplace_node<ArrayValidationNode>(dc_ptr);

            CHECK(dc_ptr->min() == 0.0);
            CHECK(dc_ptr->max() == 1.0);
            CHECK(dc_ptr->integral());
            CHECK(dc_ptr->logical());

            AND_WHEN("We initialize a state") {
                auto state = graph.initialize_state();

                THEN("The initial IsDisjointCover state is correct") {
                    CHECK_THAT(dc_ptr->view(state), RangeEquals({1.0}));
                }
            }
        }
        THEN("We can construct a IsDisjointCover node with a larger primary set size") {
            auto dc_ptr = graph.emplace_node<IsDisjointCoverNode>(sets, 6);
            graph.emplace_node<ArrayValidationNode>(dc_ptr);

            CHECK(dc_ptr->min() == 0.0);
            CHECK(dc_ptr->max() == 1.0);
            CHECK(dc_ptr->integral());
            CHECK(dc_ptr->logical());

            AND_WHEN("We initialize a state") {
                auto state = graph.initialize_state();

                THEN("The initial IsDisjointCover state is correct") {
                    CHECK_THAT(dc_ptr->view(state), RangeEquals({0.0}));
                }
            }
        }
        THEN("We cannot construct a IsDisjointCover node with a smaller primary set size") {
            CHECK_THROWS(graph.emplace_node<IsDisjointCoverNode>(sets, 4));
        }
    }

    GIVEN("Two constant nodes that are disjoint but not sets") {
        auto c1_ptr = graph.emplace_node<ConstantNode>(std::vector{0, 1, 2, 2});
        auto c2_ptr = graph.emplace_node<ConstantNode>(std::vector{3, 4});
        std::vector<ArrayNode*> sets{c1_ptr, c2_ptr};

        THEN("We can construct a IsDisjointCover node") {
            auto dc_ptr = graph.emplace_node<IsDisjointCoverNode>(sets, 5);
            graph.emplace_node<ArrayValidationNode>(dc_ptr);

            CHECK(dc_ptr->min() == 0.0);
            CHECK(dc_ptr->max() == 1.0);
            CHECK(dc_ptr->integral());
            CHECK(dc_ptr->logical());

            AND_WHEN("We initialize a state") {
                auto state = graph.initialize_state();

                THEN("The initial IsDisjointCover state is correct") {
                    CHECK_THAT(dc_ptr->view(state), RangeEquals({0.0}));
                }
            }
        }
    }

    GIVEN("Two set nodes") {
        auto set1_ptr = graph.emplace_node<SetNode>(4);
        auto set2_ptr = graph.emplace_node<SetNode>(5);
        std::vector<ArrayNode*> sets{set1_ptr, set2_ptr};

        THEN("We can construct a IsDisjointCover node") {
            auto dc_ptr = graph.emplace_node<IsDisjointCoverNode>(sets, 5);
            graph.emplace_node<ArrayValidationNode>(dc_ptr);

            CHECK(dc_ptr->min() == 0.0);
            CHECK(dc_ptr->max() == 1.0);
            CHECK(dc_ptr->integral());
            CHECK(dc_ptr->logical());

            AND_WHEN("We initialize a state with disjoint sets that cover the primary set") {
                auto state = graph.initialize_state();
                set1_ptr->assign(state, std::vector<double>{0, 1, 2});
                set2_ptr->assign(state, std::vector<double>{3, 4});
                graph.propagate(state);

                THEN("The initial IsDisjointCover state is correct") {
                    CHECK_THAT(dc_ptr->view(state), RangeEquals({1.0}));
                }

                AND_WHEN("We commit and change the state") {
                    graph.commit(state);
                    set1_ptr->assign(state, std::vector<double>{0, 1, 2});
                    set2_ptr->assign(state, std::vector<double>{3});
                    graph.propagate(state);

                    THEN("The IsDisjointCover state is correct") {
                        CHECK_THAT(dc_ptr->view(state), RangeEquals({0.0}));
                    }

                    AND_WHEN("We revert") {
                        graph.revert(state);

                        THEN("The IsDisjointCover state is correct") {
                            CHECK_THAT(dc_ptr->view(state), RangeEquals({1.0}));
                        }
                    }
                }
            }
            AND_WHEN("We initialize a state with not-disjoint sets") {
                auto state = graph.initialize_state();
                set1_ptr->assign(state, std::vector<double>{0, 1, 2});
                set2_ptr->assign(state, std::vector<double>{2, 3, 4});
                graph.propagate(state);

                THEN("The initial IsDisjointCover state is correct") {
                    CHECK_THAT(dc_ptr->view(state), RangeEquals({0.0}));
                }

                AND_WHEN("We commit and change the state") {
                    graph.commit(state);
                    set1_ptr->assign(state, std::vector<double>{3, 1, 2});
                    set2_ptr->assign(state, std::vector<double>{4, 0});
                    graph.propagate(state);

                    THEN("The IsDisjointCover state is correct") {
                        CHECK_THAT(dc_ptr->view(state), RangeEquals({1.0}));
                    }

                    AND_WHEN("We revert") {
                        graph.revert(state);

                        THEN("The IsDisjointCover state is correct") {
                            CHECK_THAT(dc_ptr->view(state), RangeEquals({0.0}));
                        }
                    }
                }
            }
            AND_WHEN("We initialize a state with disjoint sets that do not cover the primary set") {
                auto state = graph.initialize_state();
                set1_ptr->assign(state, std::vector<double>{0, 1, 2});
                set2_ptr->assign(state, std::vector<double>{3});
                graph.propagate(state);

                THEN("The initial IsDisjointCover state is correct") {
                    CHECK_THAT(dc_ptr->view(state), RangeEquals({0.0}));
                }

                AND_WHEN("We commit and change the state") {
                    graph.commit(state);
                    set1_ptr->assign(state, std::vector<double>{0, 1, 3});
                    set2_ptr->assign(state, std::vector<double>{2, 4});
                    graph.propagate(state);

                    THEN("The IsDisjointCover state is correct") {
                        CHECK_THAT(dc_ptr->view(state), RangeEquals({1.0}));
                    }

                    AND_WHEN("We revert") {
                        graph.revert(state);

                        THEN("The IsDisjointCover state is correct") {
                            CHECK_THAT(dc_ptr->view(state), RangeEquals({0.0}));
                        }
                    }
                }
            }
        }
    }

    GIVEN("Three list nodes") {
        auto list1_ptr = graph.emplace_node<ListNode>(5, 0, 5);
        auto list2_ptr = graph.emplace_node<ListNode>(5, 0, 5);
        auto list3_ptr = graph.emplace_node<ListNode>(5, 0, 5);
        std::vector<ArrayNode*> lists{list1_ptr, list2_ptr, list3_ptr};

        THEN("We can construct a IsDisjointCover node") {
            auto dc_ptr = graph.emplace_node<IsDisjointCoverNode>(lists, 5);
            graph.emplace_node<ArrayValidationNode>(dc_ptr);

            CHECK(dc_ptr->min() == 0.0);
            CHECK(dc_ptr->max() == 1.0);
            CHECK(dc_ptr->integral());
            CHECK(dc_ptr->logical());

            AND_WHEN("We initialize a state with disjoint lists that cover the primary set") {
                auto state = graph.initialize_state();
                list1_ptr->assign(state, std::vector<double>{0, 1, 2});
                list2_ptr->assign(state, std::vector<double>{3, 4});
                list3_ptr->assign(state, std::vector<double>{});
                graph.propagate(state);

                THEN("The initial IsDisjointCover state is correct") {
                    CHECK_THAT(dc_ptr->view(state), RangeEquals({1.0}));
                }

                AND_WHEN("We commit and change the state") {
                    graph.commit(state);
                    list1_ptr->exchange(state, 0, 2);
                    graph.propagate(state);

                    THEN("The IsDisjointCover state is correct") {
                        CHECK_THAT(dc_ptr->view(state), RangeEquals({1.0}));
                    }
                }
                AND_WHEN("We commit and change the state") {
                    graph.commit(state);
                    list1_ptr->shrink(state);
                    graph.propagate(state);

                    THEN("The IsDisjointCover state is correct") {
                        CHECK_THAT(dc_ptr->view(state), RangeEquals({0.0}));
                    }
                }
            }
        }
    }

    SECTION("equality") {
        auto graph = Graph();

        auto* c0_ptr = graph.emplace_node<ConstantNode>(std::vector{0, 1, 2, 3});
        auto* c1_ptr = graph.emplace_node<ConstantNode>(std::vector{4, 5, 6, 7});
        auto* c2_ptr = graph.emplace_node<ConstantNode>(std::vector{4, 5, 6, 7});

        std::vector<ArrayNode*> sets01{c0_ptr, c1_ptr};
        std::vector<ArrayNode*> sets02{c0_ptr, c2_ptr};

        Node* a_ptr = graph.emplace_node<IsDisjointCoverNode>(sets01, 8);
        Node* b_ptr = graph.emplace_node<IsDisjointCoverNode>(sets01, 8);
        Node* c_ptr = graph.emplace_node<IsDisjointCoverNode>(sets02, 8);
        Node* d_ptr = graph.emplace_node<IsDisjointCoverNode>(sets01, 9);

        CHECK(a_ptr->equal_to(*a_ptr));
        CHECK(a_ptr->equal_to(*b_ptr));
        CHECK(not a_ptr->equal_to(*c0_ptr));
        CHECK(not a_ptr->equal_to(*c_ptr));
        CHECK(not a_ptr->equal_to(*d_ptr));
    }

    SECTION("predecessor replacement") {
        auto graph = Graph();

        auto* c0_ptr = graph.emplace_node<ConstantNode>(std::vector{0, 1, 2, 3});
        auto* c1_ptr = graph.emplace_node<ConstantNode>(std::vector{4, 5, 6, 7});
        std::vector<ArrayNode*> sets01{c0_ptr, c1_ptr};
        auto* dc_ptr = graph.emplace_node<IsDisjointCoverNode>(sets01, 8);

        CHECK_THAT(dc_ptr->predecessors(), RangeEquals({c0_ptr, c1_ptr}));

        auto* c2_ptr = graph.emplace_node<ConstantNode>(std::vector{0, 1, 2, 4});
        auto* c3_ptr = graph.emplace_node<ConstantNode>(std::vector{3, 5, 6});

        c2_ptr->take_successors(*c0_ptr);
        c3_ptr->take_successors(*c1_ptr);

        CHECK_THAT(dc_ptr->predecessors(), RangeEquals({c2_ptr, c3_ptr}));
        CHECK(dc_ptr->sizeinfo() == SizeInfo(1));

        GIVEN("A state") {
            auto state = graph.initialize_state();
            CHECK_THAT(dc_ptr->view(state), RangeEquals({0.0}));
        }
    }
}

TEST_CASE("IsInNode") {
    auto graph = Graph();

    GIVEN("Two constant nodes and an isin node") {
        auto c1_ptr = graph.emplace_node<ConstantNode>(std::vector{1.1, 5.0, 3.0, 2.0});
        auto c2_ptr = graph.emplace_node<ConstantNode>(std::vector{1.1, 2.2});

        auto isin_ptr = graph.emplace_node<IsInNode>(c2_ptr, c1_ptr);

        graph.emplace_node<ArrayValidationNode>(isin_ptr);

        CHECK(isin_ptr->min() == 0.0);
        CHECK(isin_ptr->max() == 1.0);

        WHEN("We initialize a state") {
            auto state = graph.initialize_state();

            THEN("The initial isin state is correct") {
                CHECK_THAT(isin_ptr->view(state), RangeEquals({1.0, 0.0}));
            }
        }
    }

    GIVEN("Two integer nodes and an isin node") {
        auto i1_ptr = graph.emplace_node<IntegerNode>(6);
        auto i2_ptr = graph.emplace_node<IntegerNode>(3);

        auto isin_ptr = graph.emplace_node<IsInNode>(i2_ptr, i1_ptr);

        graph.emplace_node<ArrayValidationNode>(isin_ptr);

        WHEN("We initialize a state") {
            auto state = graph.empty_state();
            i1_ptr->initialize_state(state, {5, 1, 7, 9, 1, 1});
            i2_ptr->initialize_state(state, {2, 1, 9});
            graph.initialize_state(state);

            THEN("The initial isin state is correct") {
                CHECK_THAT(isin_ptr->view(state), RangeEquals({0.0, 1.0, 1.0}));
            }

            AND_WHEN("We make some changes to test_elements integer node and propagate") {
                i1_ptr->set_value(state, 1, 2);
                i1_ptr->set_value(state, 3, 4);
                // i1_ptr should now be [5, 2, 7, 4, 1, 1]

                graph.propagate(state);

                THEN("The isin state is correct") {
                    CHECK_THAT(isin_ptr->view(state), RangeEquals({1.0, 1.0, 0.0}));
                }
                AND_WHEN("We commit, make changes to both integer nodes, and propagate") {
                    graph.commit(state);
                    i1_ptr->set_value(state, 4, 2);
                    i1_ptr->set_value(state, 5, 10);
                    // i1_ptr should now be [5, 2, 7, 4, 2, 10]
                    i2_ptr->set_value(state, 0, 3);
                    i2_ptr->set_value(state, 2, 10);
                    // i2_ptr should now be [3, 1, 10]

                    graph.propagate(state);

                    THEN("The isin state is correct") {
                        CHECK_THAT(isin_ptr->view(state), RangeEquals({0.0, 0.0, 1.0}));
                    }
                    AND_WHEN(
                        "We commit, make changes to test_elements integer node, and "
                        "propagate"
                    ) {
                        graph.commit(state);
                        i1_ptr->set_value(state, 5, 3);
                        i1_ptr->set_value(state, 5, 10);
                        // i1_ptr should now be [5, 2, 7, 4, 2, 10]

                        graph.propagate(state);

                        THEN("The isin state is correct") {
                            CHECK_THAT(isin_ptr->view(state), RangeEquals({0.0, 0.0, 1.0}));
                        }
                    }
                }
            }
        }
        WHEN("We initialize a state") {
            auto state = graph.empty_state();
            i1_ptr->initialize_state(state, {5, 1, 7, 9, 1, 1});
            i2_ptr->initialize_state(state, {0, 1, 0});
            graph.initialize_state(state);

            CHECK_THAT(isin_ptr->view(state), RangeEquals({0.0, 1.0, 0.0}));
            THEN("We make some changes to both integer node, and revert") {
                graph.commit(state);
                i1_ptr->set_value(state, 0, 2);
                i1_ptr->set_value(state, 4, 4);
                // i1_ptr should now be [2, 1, 7, 9, 4, 1]
                i2_ptr->set_value(state, 0, 4);
                i2_ptr->set_value(state, 1, 10);
                i2_ptr->set_value(state, 2, 1);
                // i2_ptr should now be [4, 10, 1]

                graph.revert(state);

                THEN("The isin state is correct") {
                    CHECK_THAT(isin_ptr->view(state), RangeEquals({0.0, 1.0, 0.0}));
                }
            }
        }
    }

    GIVEN("Two dynamic set nodes and an isin node") {
        auto set1_ptr = graph.emplace_node<SetNode>(6);
        auto set2_ptr = graph.emplace_node<SetNode>(10);
        auto isin_ptr = graph.emplace_node<IsInNode>(set2_ptr, set1_ptr);
        graph.emplace_node<ArrayValidationNode>(isin_ptr);

        CHECK(isin_ptr->size() == -1);

        WHEN("We initialize a state") {
            auto state = graph.initialize_state();

            THEN("The isin's state is empty like the set2's") {
                CHECK(isin_ptr->size(state) == 0);
                REQUIRE(isin_ptr->ndim() == 1);
                CHECK(isin_ptr->shape(state)[0] == 0);
            }

            AND_WHEN("We grow the set nodes and propagate") {
                set1_ptr->assign(state, std::vector<double>{2, 4, 5});
                set2_ptr->assign(state, std::vector<double>{3, 1, 6, 7});
                graph.propagate(state);

                THEN("The isin's state is correct") {
                    CHECK_THAT(isin_ptr->view(state), RangeEquals({0.0, 0.0, 0.0, 0.0}));
                }

                AND_WHEN("We commit, shrink and change the set nodes, and propagate") {
                    graph.commit(state);

                    set1_ptr->shrink(state);
                    // set1 should be [2, 4]
                    set2_ptr->grow(state);
                    set2_ptr->grow(state);
                    // set2 should be [3, 1, 6, 7, 0, 2]

                    graph.propagate(state);

                    THEN("The isin's state is correct") {
                        CHECK(isin_ptr->size(state) == 6);
                        CHECK_THAT(
                            isin_ptr->view(state), RangeEquals({0.0, 0.0, 0.0, 0.0, 0.0, 1.0})
                        );
                    }
                }

                AND_WHEN("We commit, grow and shrink set2 back to its size, and propagate") {
                    graph.commit(state);

                    set2_ptr->grow(state);
                    set2_ptr->shrink(state);
                    // set2 should be [3, 1, 6, 7]

                    graph.propagate(state);

                    THEN("The isin's state is correct") {
                        CHECK(isin_ptr->size(state) == 4);
                        CHECK_THAT(isin_ptr->view(state), RangeEquals({0.0, 0.0, 0.0, 0.0}));
                    }
                }
            }
        }
    }

    GIVEN("Two integer nodes and an isin node") {
        auto i1_ptr = graph.emplace_node<IntegerNode>(2);
        auto i2_ptr = graph.emplace_node<IntegerNode>(2);

        auto isin_ptr = graph.emplace_node<IsInNode>(i1_ptr, i2_ptr);

        graph.emplace_node<ArrayValidationNode>(isin_ptr);

        WHEN("We initialize a state") {
            auto state = graph.empty_state();
            i1_ptr->initialize_state(state, {1, 3});
            i2_ptr->initialize_state(state, {1, 2});

            graph.initialize_state(state);

            REQUIRE_THAT(isin_ptr->view(state), RangeEquals({1.0, 0.0}));

            AND_WHEN("We make some changes to element integer node and propagate") {
                i1_ptr->exchange(state, 0, 1);  // should be [3, 1] now
                REQUIRE(i1_ptr->view(state)[0] == 3.0);
                REQUIRE(i1_ptr->view(state)[1] == 1.0);
                graph.propagate(state);
                REQUIRE_THAT(isin_ptr->view(state), RangeEquals({0.0, 1.0}));

                AND_WHEN("We commit then revert") {
                    graph.commit(state);
                    graph.propagate(state);
                    graph.revert(state);

                    AND_WHEN("We make some changes to element integer node and propagate") {
                        i1_ptr->set_value(state, 0, 1);  // should be [1, 1] now
                        REQUIRE(i1_ptr->view(state)[0] == 1.0);
                        REQUIRE(i1_ptr->view(state)[1] == 1.0);

                        graph.propagate(state);

                        THEN("The isin state is correct") {
                            CHECK_THAT(isin_ptr->view(state), RangeEquals({1.0, 1.0}));
                        }
                    }
                }
            }
        }
    }

    GIVEN("Two dynamic set nodes and an isin node") {
        auto set1_ptr = graph.emplace_node<SetNode>(6);
        auto set2_ptr = graph.emplace_node<SetNode>(6);
        auto isin_ptr = graph.emplace_node<IsInNode>(set1_ptr, set2_ptr);
        graph.emplace_node<ArrayValidationNode>(isin_ptr);

        CHECK(isin_ptr->size() == -1);

        WHEN("We initialize a state") {
            auto state = graph.initialize_state();

            AND_WHEN("We assign the set nodes and propagate") {
                set1_ptr->assign(state, std::vector<double>{2});
                set2_ptr->assign(state, std::vector<double>{2});
                graph.propagate(state);

                THEN("The isin's state is correct") {
                    CHECK_THAT(isin_ptr->view(state), RangeEquals({1.0}));
                }

                AND_WHEN("We commit, shrink the state of both set nodes, and propagate") {
                    graph.commit(state);

                    set1_ptr->shrink(state);
                    set2_ptr->shrink(state);

                    graph.propagate(state);

                    THEN("The isin's state is correct") {
                        CHECK(isin_ptr->view(state).size() == 0);
                    }
                }
            }
        }
    }

    SECTION("predecessor replacement") {
        auto* e0_ptr = graph.emplace_node<ConstantNode>(std::vector{0, 1, 6, 7});
        auto* e1_ptr = graph.emplace_node<ConstantNode>(std::vector{2, 3, 4, 5});

        auto* t0_ptr = graph.emplace_node<ConstantNode>(std::vector{1, 2});
        auto* t1_ptr = graph.emplace_node<ConstantNode>(std::vector{6, 5});

        auto* isin_ptr = graph.emplace_node<IsInNode>(e0_ptr, t0_ptr);

        e1_ptr->take_successors(*e0_ptr);
        t1_ptr->take_successors(*t0_ptr);

        CHECK_THAT(isin_ptr->predecessors(), RangeEquals({e1_ptr, t1_ptr}));

        auto state = graph.initialize_state();
        CHECK_THAT(isin_ptr->view(state), RangeEquals({0, 0, 0, 1}));
    }

    SECTION("Predecessor replacement with dynamic size") {
        auto* e0_ptr = graph.emplace_node<SetNode>(5);
        auto* e1_ptr = graph.emplace_node<SetNode>(5);

        auto* t_ptr = graph.emplace_node<ConstantNode>(std::vector{1, 2});

        auto* isin_ptr = graph.emplace_node<IsInNode>(e0_ptr, t_ptr);

        e1_ptr->take_successors(*e0_ptr);

        CHECK_THAT(isin_ptr->predecessors(), RangeEquals(std::vector<Node*>{e1_ptr, t_ptr}));

        THEN("SizeInfo is still valid") {
            // The size of isin_ptr is the size of the element array
            CHECK(isin_ptr->sizeinfo() == e1_ptr->sizeinfo());
        }
    }
}

}  // namespace dwave::optimization
