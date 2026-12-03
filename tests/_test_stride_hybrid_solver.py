# Copyright 2022 D-Wave Systems Inc.
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import io
import concurrent.futures
import unittest

from dwave.optimization import Model
from dwave.cloud.client import Client
from dwave.cloud.computation import Future
from dwave.cloud.solver import StructuredSolver, NLSolver
from dwave.cloud.testing.mocks import qpu_pegasus_solver_data, hybrid_nl_solver_data

from dwave.system import StrideHybridSolver


class TestNLSampler(unittest.TestCase):

    class mock_client_factory:
        @classmethod
        def from_config(cls, **kwargs):
            # keep instantiation local, so we can later mock BaseUnstructuredSolver
            mock_nl_solver = NLSolver(client=None, data=hybrid_nl_solver_data())
            mock_qpu_solver = StructuredSolver(client=None, data=qpu_pegasus_solver_data(2))
            kwargs.setdefault('endpoint', 'mock')
            kwargs.setdefault('token', 'mock')
            client = Client(**kwargs)
            client._fetch_solvers = lambda **kwargs: [mock_qpu_solver, mock_nl_solver]
            return client

    @unittest.mock.patch('dwave.system.samplers.leap_hybrid_sampler.Client', mock_client_factory)
    def test_solver_selection(self):
        sampler = StrideHybridSolver()
        self.assertIn("nl", sampler.properties.get('supported_problem_types', []))

    @unittest.mock.patch('dwave.system.samplers.leap_hybrid_sampler.Client', mock_client_factory)
    @unittest.mock.patch('dwave.cloud.solver.BaseUnstructuredSolver.sample_problem')
    @unittest.mock.patch('dwave.cloud.solver.NLSolver.upload_nlm')
    @unittest.mock.patch('dwave.cloud.solver.NLSolver.decode_response')
    def test_state_resolve(self, decode_response, upload_nlm, base_sample_problem):
        sampler = StrideHybridSolver()

        # create model
        model = Model()
        x = model.list(10)
        model.minimize(x.sum())
        num_states = 5
        model.states.resize(num_states)
        model.lock()

        # save states
        self.assertEqual(model.states.size(), num_states)
        states_file = io.BytesIO()
        model.states.into_file(states_file)
        states_file.seek(0)

        # reset states
        # (mock upload a smaller number of states)
        model.states.resize(2)
        self.assertEqual(model.states.size(), 2)

        # upload is tested in dwave-cloud-client, we can just mock it here
        mock_problem_id = '321'
        mock_problem_data_id = '123'
        mock_problem_label = 'mock-label'
        mock_timing = {'qpu_access_time': 1, 'run_time': 2}
        mock_warnings = ['solved by classical presolve techniques']

        # note: instead of simply mocking `sampler.solver`, we mock a set of
        # solver methods minimally required to fully test `NLSolver.sample_problem`

        upload_nlm.return_value.result.return_value = mock_problem_data_id

        base_sample_problem.return_value = Future(solver=sampler.solver, id_=mock_problem_id)
        base_sample_problem.return_value._set_message({"answer": {}})
        base_sample_problem.return_value.label = mock_problem_label

        def mock_decode_response(msg, answer_data: io.IOBase):
            # copy model states to the "received" answer_data
            answer_data.write(states_file.read())
            answer_data.seek(0)
            return {
                'problem_type': 'nl',
                'timing': mock_timing | dict(warnings=mock_warnings),
                'shape': {},
                'answer': answer_data
            }
        decode_response.side_effect = mock_decode_response

        time_limit = 5

        result = sampler.sample(model, time_limit=time_limit, label=mock_problem_label)

        with self.subTest('low-level sample_nlm called'):
            base_sample_problem.assert_called_with(
                mock_problem_data_id, label=mock_problem_label,
                upload_params=None, time_limit=time_limit)

        with self.subTest('max_num_states is respected on upload'):
            upload_nlm.assert_called_with(
                model, max_num_states=sampler.properties['maximum_number_of_states'])

        with self.subTest('problem_id available via wait_id'):
            self.assertEqual(result.wait_id(), mock_problem_id)

        with self.subTest('timing returned in sample result'):
            self.assertIsInstance(result, concurrent.futures.Future)
            self.assertIsInstance(result.result(), StrideHybridSolver.SampleResult)
            self.assertEqual(result.result().info['timing'], mock_timing)
            # warnings separate from timing
            self.assertEqual(result.result().info['warnings'], mock_warnings)

        with self.subTest('problem info returned in sample result'):
            self.assertEqual(result.result().info['problem_id'], mock_problem_id)
            # self.assertEqual(result.result().info['problem_label'], mock_problem_label)
            self.assertEqual(result.result().info['problem_data_id'], mock_problem_data_id)

        with self.subTest('model states updated'):
            self.assertEqual(result.result().model.states.size(), num_states)
            self.assertEqual(model.states.size(), num_states)

        with self.subTest('warnings raised'):
            with self.assertWarns(UserWarning, msg=mock_warnings[0]):
                result = sampler.sample(model, time_limit=time_limit)
                result.result()

    @unittest.mock.patch('dwave.system.samplers.leap_hybrid_sampler.Client')
    def test_close(self, mock_client):
        mock_solver = mock_client.from_config.return_value.get_solver.return_value
        mock_solver.properties = {'category': 'hybrid'}
        mock_solver.supported_problem_types = ['nl']

        with self.subTest('manual close'):
            sampler = StrideHybridSolver()
            sampler.close()
            mock_client.from_config.return_value.close.assert_called_once()

        mock_client.reset_mock()

        with self.subTest('context manager'):
            with StrideHybridSolver():
                ...
            mock_client.from_config.return_value.close.assert_called_once()


# Copyright 2021 D-Wave Systems Inc.
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
#

import os
import json
import threading
import unittest
from functools import partial

import numpy
from packaging.specifiers import SpecifierSet
from parameterized import parameterized_class

import dimod
from dwave.cloud.exceptions import ConfigFileError, SolverNotFoundError
from dwave.cloud.package_info import __version__ as cc_version
from dwave.cloud.testing import isolated_environ

from dwave.optimization import Model
from dwave.system import (
    LeapHybridSampler, LeapHybridDQMSampler, LeapHybridCQMSampler, LeapHybridNLSampler)


@parameterized_class(
    ("problem_type", "sampler_cls"), [
        ("bqm", LeapHybridSampler),
        ("dqm", LeapHybridDQMSampler),
        ("cqm", LeapHybridCQMSampler),
    ])
@unittest.skipIf(os.getenv('SKIP_INT_TESTS'), "Skipping integration test.")
class TestLegacySolverSelection(unittest.TestCase):

    def test_baseline(self):
        # kwarg-level override should always work
        try:
            sampler = self.sampler_cls(solver=self.sampler_cls.default_solver)
        except (ValueError, ConfigFileError):
            raise unittest.SkipTest("config error")

        self.assertIn(self.problem_type, sampler.solver.supported_problem_types)

        sampler.close()

    def test_new_positive(self):
        # given valid solver spec in env, init succeeds
        solver = json.dumps(self.sampler_cls.default_solver)
        with isolated_environ(add={'DWAVE_API_SOLVER': solver},
                              remove=('DWAVE_FEATURE_FLAGS',)):
            try:
                sampler = self.sampler_cls()
            except (ValueError, ConfigFileError):
                raise unittest.SkipTest("config error")

            self.assertIn(self.problem_type, sampler.solver.supported_problem_types)

        sampler.close()

    def test_new_negative(self):
        # given invalid solver spec in env, init fails
        solver = json.dumps(dict(qpu=True))
        with isolated_environ(add={'DWAVE_API_SOLVER': solver},
                              remove=('DWAVE_FEATURE_FLAGS',)):
            with self.assertRaises(SolverNotFoundError):
                try:
                    sampler = self.sampler_cls()
                except (ValueError, ConfigFileError):
                    raise unittest.SkipTest("config error")

    def test_old(self):
        # given invalid solver spec in env, init succeeds
        solver = json.dumps(dict(qpu=True))
        flags = json.dumps(dict(hss_solver_config_override=True))
        with isolated_environ(add={'DWAVE_API_SOLVER': solver,
                                   'DWAVE_FEATURE_FLAGS': flags}):
            try:
                sampler = self.sampler_cls()
            except (ValueError, ConfigFileError):
                raise unittest.SkipTest("config error")

            self.assertIn(self.problem_type, sampler.solver.supported_problem_types)

        sampler.close()


def _get_toy_nl_model():
    # create a simple model
    model = Model()
    x = model.list(5)
    W = model.constant(numpy.arange(25).reshape((5, 5)))
    model.minimize(W[x, :][:, x].sum())
    return model


@parameterized_class(
    ("sampler_cls", "sample_meth", "resolve_meth", "result_meth", "problem_gen"), [
        (LeapHybridSampler, "sample", "resolve", lambda self, fut: fut,
         lambda self: dimod.BQM.from_qubo({})),
        (LeapHybridDQMSampler, "sample_dqm", "resolve", lambda self, fut: fut,
         lambda self: dimod.DQM.from_numpy_vectors([0], [0], ([], [], []))),
        (LeapHybridCQMSampler, "sample_cqm", "resolve", lambda self, fut: fut,
         lambda self: dimod.CQM.from_bqm(dimod.BQM.from_qubo({'ab': 1}))),
        (LeapHybridNLSampler, "sample", "result", lambda self, fut: fut.result(),
         lambda self: _get_toy_nl_model()),
    ])
@unittest.skipIf(os.getenv('SKIP_INT_TESTS'), "Skipping integration test.")
class TestSamplerInterface(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            cls.sampler = cls.sampler_cls()
        except (ValueError, ConfigFileError, SolverNotFoundError):
            raise unittest.SkipTest(f"{cls.sampler_cls} not available")

    @classmethod
    def tearDownClass(cls):
        cls.sampler.close()

    def test_wait_id_availability(self):
        # verify https://github.com/dwavesystems/dwave-system/issues/540 is fixed
        problem = self.problem_gen()
        fut = getattr(self.sampler, self.sample_meth)(problem)
        resolve = getattr(fut, self.resolve_meth)
        result = partial(self.result_meth, fut)

        with self.subTest("wait_id() exists"):
            pid = fut.wait_id()
            self.assertIsInstance(pid, str)

        with self.subTest("wait_id() exists post-resolve"):
            resolve()
            pid_post = fut.wait_id()
            self.assertEqual(pid, pid_post)

        # verify https://github.com/dwavesystems/dwave-system/issues/602
        with self.subTest("wait_id() result equal to info.problem_id"):
            pid = fut.wait_id()
            resolve()
            self.assertEqual(pid, result().info['problem_id'])

    @unittest.skipUnless(cc_version in SpecifierSet('>=0.13.5', prereleases=True),
                         "'dwave-cloud-client>=0.13.5' required")
    def test_problem_data_id_available(self):
        problem = self.problem_gen()
        fut = getattr(self.sampler, self.sample_meth)(problem)
        result = partial(self.result_meth, fut)

        self.assertIn('problem_id', result().info)
        self.assertIn('problem_data_id', result().info)

    def test_close(self):
        n_initial = threading.active_count()
        sampler = self.sampler_cls()
        n_active = threading.active_count()
        sampler.close()
        n_closed = threading.active_count()

        with self.subTest('verify all client threads shutdown'):
            self.assertGreater(n_active, n_initial)
            self.assertEqual(n_closed, n_initial)

        try:
            # requires `dwave-cloud-client>=0.13.3`
            from dwave.cloud.exceptions import UseAfterCloseError
        except:
            pass
        else:
            with self.subTest('verify use after close disallowed'):
                with self.assertRaises(UseAfterCloseError):
                    problem = self.problem_gen()
                    getattr(sampler, self.sample_meth)(problem)

        with self.subTest('verify context manager calls close'):
            n_initial = threading.active_count()
            with self.sampler_cls():
                n_active = threading.active_count()
            n_closed = threading.active_count()

            self.assertGreater(n_active, n_initial)
            self.assertEqual(n_closed, n_initial)
