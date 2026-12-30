//! Multi-threaded Rayon vectorized quadrotor simulation (`BatchQuadSim`) for ultra-fast RL & World Models.

use rayon::prelude::*;

use crate::airframes::AirframeSpec;
use crate::quad_6dof::{Quad6DoF, QuadState};
use crate::soft_px4::{ControlMode, SoftPX4Controller};

pub struct BatchQuadSim {
    pub quads: Vec<Quad6DoF>,
    pub ctrls: Vec<SoftPX4Controller>,
}

impl BatchQuadSim {
    pub fn new(spec: AirframeSpec, num_envs: usize) -> Self {
        let quads = (0..num_envs).map(|_| Quad6DoF::new(spec.clone())).collect();
        let ctrls = (0..num_envs).map(|_| SoftPX4Controller::new(&spec)).collect();
        Self { quads, ctrls }
    }

    pub fn len(&self) -> usize {
        self.quads.len()
    }

    pub fn is_empty(&self) -> bool {
        self.quads.is_empty()
    }

    pub fn reset_all(&mut self, pos_ned: [f64; 3], hover_init: bool) {
        self.quads
            .par_iter_mut()
            .zip(self.ctrls.par_iter_mut())
            .for_each(|(q, c)| {
                q.reset(pos_ned, [0.0; 3], [1.0, 0.0, 0.0, 0.0], hover_init, true);
                c.reset(0.0);
            });
    }

    /// Step all `N` quadrotors in parallel across CPU cores (`substeps` RK4 steps each).
    pub fn step_batch(&mut self, actions: &[[f64; 5]], mode: ControlMode, dt_phys: f64, substeps: usize) {
        self.quads
            .par_iter_mut()
            .zip(self.ctrls.par_iter_mut())
            .zip(actions.par_iter())
            .for_each(|((q, c), &act)| {
                for _ in 0..substeps {
                    let u = c.compute_motor_commands(&q.state, act, mode, dt_phys);
                    q.step(u, dt_phys);
                }
            });
    }

    pub fn states(&self) -> Vec<QuadState> {
        self.quads.iter().map(|q| q.state).collect()
    }
}
