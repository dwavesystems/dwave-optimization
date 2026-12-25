
catch2 = subproject(
    'catch2',
    default_options: {'tests': false},  # disable Catch2's self-tests
).get_variable('catch2_with_main_dep')

tests_all = executable(
    'tests-all',
    [
        'nodes/indexing/test_advanced.cpp',
        'nodes/indexing/test_basic.cpp',
        'nodes/indexing/test_permutation.cpp',
        'nodes/test_binaryop.cpp',
        'nodes/test_collections.cpp',
        'nodes/test_constants.cpp',
        'nodes/test_creation.cpp',
        'nodes/test_flow.cpp',
        'nodes/test_inputs.cpp',
        'nodes/test_interpolation.cpp',
        'nodes/test_lambda.cpp',
        'nodes/test_linear_algebra.cpp',
        'nodes/test_lp.cpp',
        'nodes/test_manipulation.cpp',
        'nodes/test_naryop.cpp',
        'nodes/test_numbers.cpp',
        'nodes/test_quadratic_model.cpp',
        'nodes/test_reduce.cpp',
        'nodes/test_search.cpp',
        'nodes/test_set_routines.cpp',
        'nodes/test_softmax.cpp',
        'nodes/test_sorting.cpp',
        'nodes/test_statistics.cpp',
        'nodes/test_unaryop.cpp',
        'test_array.cpp',
        'test_fraction.cpp',
        'test_functional_.cpp',
        'test_graph.cpp',
        'test_interval.cpp',
        'test_iterators.cpp',
        'test_kahan.cpp',
        'test_operator.cpp',
        'test_simplex.cpp',
        'test_type_list.cpp',
        'test_typing.cpp',
    ],
    dependencies: [
        catch2,
        libdwave_optimization,
    ],
    include_directories: include_directories('../../dwave/optimization/src/'),
)

test('tests-all', tests_all, verbose: true)
