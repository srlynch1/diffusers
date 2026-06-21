import jax
import numpy as np
from jax import jit

from diffusers import FlaxLMSDiscreteScheduler

from ..testing_utils import require_flax


@require_flax
class TestFlaxLMSDiscreteSchedulerJit:
    def setup_method(self):
        self.scheduler = FlaxLMSDiscreteScheduler(
            num_train_timesteps=100,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="linear",
        )
        self.state = self.scheduler.create_state()
        sample_shape = (2, 4, 4, 3)
        self.state = self.scheduler.set_timesteps(self.state, num_inference_steps=10, shape=sample_shape)
        rng = jax.random.PRNGKey(0)
        self.sample = jax.random.normal(rng, sample_shape)
        self.model_output = jax.random.normal(jax.random.PRNGKey(1), sample_shape)

    def test_step_jit_matches_eager(self):
        timestep = int(self.state.timesteps[3])

        eager_out, eager_state = self.scheduler.step(
            self.state, self.model_output, timestep, self.sample, return_dict=False
        )
        jit_step = jit(self.scheduler.step, static_argnums=(5,))
        jit_out, jit_state = jit_step(self.state, self.model_output, timestep, self.sample, 4, False)

        np.testing.assert_allclose(np.array(eager_out), np.array(jit_out), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            np.array(eager_state.derivatives), np.array(jit_state.derivatives), rtol=1e-5, atol=1e-5
        )

    def test_full_loop_jit_matches_eager(self):
        def run_loop(state, sample):
            for t in state.timesteps:
                t_int = int(t)
                sample = self.scheduler.scale_model_input(state, sample, t_int)
                model_output = self.model_output
                out = self.scheduler.step(state, model_output, t_int, sample, return_dict=True)
                sample = out.prev_sample
                state = out.state
            return sample

        eager_sample = run_loop(self.state, self.sample)

        @jit
        def run_loop_jit(state, sample, model_output):
            def body(i, carry):
                state, sample = carry
                t = state.timesteps[i]
                sample = self.scheduler.scale_model_input(state, sample, t)
                out = self.scheduler.step(state, model_output, t, sample, return_dict=True)
                return out.state, out.prev_sample

            state, sample = jax.lax.fori_loop(0, state.timesteps.shape[0], body, (state, sample))
            return sample

        jit_sample = run_loop_jit(self.state, self.sample, self.model_output)
        np.testing.assert_allclose(np.array(eager_sample), np.array(jit_sample), rtol=1e-4, atol=1e-4)

    def test_get_lms_coefficient_is_jittable(self):
        step_index = 3
        order = 4

        eager_coeff = self.scheduler.get_lms_coefficient(self.state, order, step_index, 0)
        jit_coeff_fn = jit(self.scheduler.get_lms_coefficient)
        jit_coeff = jit_coeff_fn(self.state, order, step_index, 0)

        np.testing.assert_allclose(np.array(eager_coeff), np.array(jit_coeff), rtol=1e-5, atol=1e-5)
