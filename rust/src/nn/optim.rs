//! Optimizer state follows parameter replacements. Each step consumes gradients
//! from a single backward pass. Keep parameter order fixed across steps.
use crate::{Gradients, Result, Tensor};

pub trait Optimizer {
    fn update(&mut self, params: &mut [&mut Tensor], grads: &Gradients) -> Result<()>;
}

#[derive(Clone)]
pub struct LarsOptions {
    pub lr: f32,
    pub momentum: f32,
    pub weight_decay: f32,
    pub nesterov: bool,
    pub classic: bool,
    pub pre_wd: bool,
    pub tcoef: f32,
    pub ns_steps: usize,
    pub ns_coefficients: Option<Vec<f32>>,
}

#[derive(Clone)]
pub struct LambOptions {
    pub lr: f32,
    pub betas: [f32; 2],
    pub eps: f32,
    pub weight_decay: f32,
    pub adam: bool,
}

/// Optimizer math shared by ordinary and compiled steps.
pub trait Rule: Clone {
    fn state_len(&self) -> usize;
    fn begin(&mut self, powers: &mut [f32; 2], param: &Tensor) -> Tensor;
    fn delta(
        &self,
        p: &Tensor,
        g: &Tensor,
        state: &mut Vec<Tensor>,
        correction: &Tensor,
    ) -> Result<Tensor>;
}

fn trust(p: &Tensor, g: &Tensor, coef: f32, decay: f32) -> Tensor {
    let norm = |x: &Tensor| x.square().sum().sqrt();
    let (r1, r2) = (norm(p), norm(g));
    let positive = r1
        .greater(&r1.scalar(0.))
        .bitwise_and(&r2.greater(&r2.scalar(0.)));
    positive.where_cond(&(coef * &r1 / (r2 + decay * &r1)), &r1.scalar(1.))
}

impl Rule for LarsOptions {
    fn state_len(&self) -> usize {
        usize::from(self.momentum != 0.)
    }
    fn begin(&mut self, _: &mut [f32; 2], param: &Tensor) -> Tensor {
        assert!(self.lr >= 0. && self.momentum >= 0.);
        param.float().scalar(self.lr)
    }
    fn delta(
        &self,
        p: &Tensor,
        grad: &Tensor,
        state: &mut Vec<Tensor>,
        lr: &Tensor,
    ) -> Result<Tensor> {
        let rate = if self.tcoef != 0. {
            trust(p, grad, self.tcoef, self.weight_decay) * lr
        } else {
            lr.clone()
        };
        let mut g = grad.clone();
        if self.pre_wd && self.weight_decay > 0. {
            g = g + self.weight_decay * p;
        }
        if self.classic {
            g = g * &rate;
        }
        if self.momentum != 0. {
            let prev = state
                .first()
                .cloned()
                .unwrap_or_else(|| p.float().zeros_like());
            let v = (self.momentum * prev + &g).float().contiguous();
            g = if self.nesterov {
                g + self.momentum * &v
            } else {
                v.clone()
            };
            *state = vec![v];
        }
        if let Some(coeffs) = &self.ns_coefficients {
            let rows = g
                .shape()
                .first()
                .copied()
                .ok_or("Muon needs a non-scalar parameter")?;
            if rows == 0 {
                return Err("Muon needs nonempty rows".into());
            }
            g = g
                .reshape([rows, g.numel() / rows])
                .newton_schulz(self.ns_steps, coeffs, 1e-7)
                .reshape(g.shape());
        }
        if !self.classic {
            g = g * rate;
        }
        if !self.pre_wd && self.weight_decay > 0. {
            g = g + self.weight_decay * self.lr * p;
        }
        Ok(g)
    }
}

impl Rule for LambOptions {
    fn state_len(&self) -> usize {
        2
    }
    fn begin(&mut self, powers: &mut [f32; 2], param: &Tensor) -> Tensor {
        assert!(self.lr >= 0. && self.weight_decay >= 0.);
        for (power, beta) in powers.iter_mut().zip(self.betas) {
            *power *= beta;
        }
        // A buffer keeps changing bias corrections out of the CUDA kernel cache key.
        Tensor::from([1. - powers[0], 1. - powers[1]]).to(param.device())
    }
    fn delta(
        &self,
        p: &Tensor,
        g: &Tensor,
        state: &mut Vec<Tensor>,
        correction: &Tensor,
    ) -> Result<Tensor> {
        let [b1, b2] = self.betas;
        if state.is_empty() {
            *state = vec![p.float().zeros_like(); 2];
        }
        let m = (&state[0] * b1 + g * (1. - b1)).float().contiguous();
        let v = (&state[1] * b2 + g.square() * (1. - b2))
            .float()
            .contiguous();
        let mut up =
            (&m / correction.select(0, 0)) / ((&v / correction.select(0, 1)).sqrt() + self.eps);
        if self.weight_decay != 0. {
            up = up + self.weight_decay * p;
        }
        if !self.adam {
            up = trust(p, &up, 1., 0.) * up;
        }
        *state = vec![m, v];
        Ok(self.lr * up)
    }
}

#[derive(Clone)]
pub struct Optim<R> {
    pub rule: R,
    pub fused: bool,
    ids: Vec<usize>,
    powers: [f32; 2],
    state: Vec<Vec<Tensor>>,
}

impl<R> Optim<R> {
    fn with_rule(rule: R) -> Self {
        Self {
            rule,
            fused: false,
            ids: vec![],
            powers: [1.; 2],
            state: vec![],
        }
    }
    pub fn step<'a>(
        &mut self,
        params: impl IntoIterator<Item = &'a mut Tensor>,
        grads: &Gradients,
    ) -> Result<()>
    where
        Self: Optimizer,
    {
        self.update(&mut params.into_iter().collect::<Vec<_>>(), grads)
    }
}

fn flatten(items: &[Tensor]) -> Tensor {
    let flat: Vec<_> = items.iter().map(|x| x.reshape([x.numel()])).collect();
    Tensor::cat(&flat.iter().collect::<Vec<_>>(), 0)
}

impl<R: Rule> Optimizer for Optim<R> {
    fn update(&mut self, params: &mut [&mut Tensor], grads: &Gradients) -> Result<()> {
        for buffer in params.iter().filter(|p| !p.is_param()) {
            buffer.realize()?;
        }
        let mut params: Vec<_> = params
            .iter_mut()
            .filter(|p| p.is_param())
            .map(|p| &mut **p)
            .collect();
        let first = params.first().ok_or("no parameters")?;
        if !self.ids.is_empty() && self.ids.iter().copied().ne(params.iter().map(|p| p.0.id)) {
            return Err("parameter sequence changed outside optimizer".into());
        }
        let mut gs = Vec::new();
        let mut ps = Vec::new();
        for p in params.iter() {
            if p.device() != first.device() {
                return Err("optimizer parameters must share a device".into());
            }
            ps.push(p.detach());
            gs.push(grads.get(p).ok_or("missing parameter gradient")?.detach());
        }
        let (ps, gs) = if self.fused {
            (vec![flatten(&ps)], vec![flatten(&gs)])
        } else {
            (ps, gs)
        };
        let mut state = self.state.clone();
        if state.is_empty() {
            state.resize_with(ps.len(), Vec::new);
        }
        if state.len() != ps.len() {
            return Err("cannot change fusion with existing state".into());
        }
        let mut powers = self.powers;
        let correction = self.rule.begin(&mut powers, first);
        let mut deltas = Vec::new();
        for ((p, g), s) in ps.iter().zip(gs).zip(&mut state) {
            deltas.push(self.rule.delta(p, &g, s, &correction)?);
        }
        let mut offset = 0;
        let mut updated = Vec::new();
        if self.fused {
            deltas[0].realize()?;
        }
        for (i, p) in params.iter().enumerate() {
            let delta = if self.fused {
                let part = deltas[0].narrow(0, offset, p.numel()).reshape(p.shape());
                offset += p.numel();
                part
            } else {
                deltas[i].clone()
            };
            updated.push((p.detach() - delta.cast(p.dtype())).materialize()?);
        }
        for moment in state.iter_mut().flatten() {
            *moment = moment.materialize()?;
        }
        self.powers = powers;
        self.state = state;
        self.ids = updated.iter().map(|x| x.0.id).collect();
        for (p, next) in params.iter_mut().zip(updated) {
            **p = next;
        }
        Ok(())
    }
}

macro_rules! optimizer {
    ($name:ident, $rule:ident, $lr:ident, $defaults:expr) => {
        #[derive(Clone)]
        pub struct $name(Optim<$rule>);
        impl $name {
            pub fn new($lr: f32) -> Self {
                assert!($lr >= 0.);
                Self(Optim::with_rule($defaults))
            }
        }
        impl std::ops::Deref for $name {
            type Target = Optim<$rule>;
            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }
        impl std::ops::DerefMut for $name {
            fn deref_mut(&mut self) -> &mut Self::Target {
                &mut self.0
            }
        }
        impl Optimizer for $name {
            fn update(&mut self, params: &mut [&mut Tensor], grads: &Gradients) -> Result<()> {
                self.0.update(params, grads)
            }
        }
    };
}

optimizer!(
    Sgd,
    LarsOptions,
    lr,
    LarsOptions {
        lr,
        momentum: 0.,
        weight_decay: 0.,
        classic: false,
        pre_wd: true,
        tcoef: 0.,
        nesterov: false,
        ns_steps: 0,
        ns_coefficients: None
    }
);
optimizer!(
    LARS,
    LarsOptions,
    lr,
    LarsOptions {
        momentum: 0.9,
        weight_decay: 1e-4,
        classic: true,
        tcoef: 0.001,
        ..Sgd::new(lr).0.rule
    }
);
optimizer!(
    Muon,
    LarsOptions,
    lr,
    LarsOptions {
        momentum: 0.95,
        weight_decay: 0.1,
        pre_wd: false,
        nesterov: true,
        ns_steps: 5,
        ns_coefficients: Some(vec![3.4445, -4.775, 2.0315]),
        ..Sgd::new(lr).0.rule
    }
);
optimizer!(
    Adam,
    LambOptions,
    lr,
    LambOptions {
        lr,
        betas: [0.9, 0.999],
        eps: 1e-8,
        weight_decay: 0.,
        adam: true
    }
);
optimizer!(
    AdamW,
    LambOptions,
    lr,
    LambOptions {
        weight_decay: 0.01,
        ..Adam::new(lr).0.rule
    }
);
optimizer!(
    LAMB,
    LambOptions,
    lr,
    LambOptions {
        eps: 1e-6,
        adam: false,
        ..Adam::new(lr).0.rule
    }
);

/// Each optimizer handles a contiguous group in the supplied parameter list.
#[derive(Default)]
pub struct OptimizerGroup(Vec<(usize, Box<dyn Optimizer>)>);

impl OptimizerGroup {
    pub fn push(&mut self, count: usize, optimizer: impl Optimizer + 'static) {
        assert!(count > 0);
        self.0.push((count, Box::new(optimizer)));
    }
    pub fn step<'a>(
        &mut self,
        params: impl IntoIterator<Item = &'a mut Tensor>,
        grads: &Gradients,
    ) -> Result<()> {
        self.update(&mut params.into_iter().collect::<Vec<_>>(), grads)
    }
}
impl Optimizer for OptimizerGroup {
    fn update(&mut self, mut params: &mut [&mut Tensor], grads: &Gradients) -> Result<()> {
        if self.0.iter().map(|(count, _)| count).sum::<usize>() != params.len() {
            return Err("incorrect group sizes".into());
        }
        if params
            .iter()
            .any(|p| p.is_param() && grads.get(p).is_none())
        {
            return Err("missing parameter gradient".into());
        }
        for (n, opt) in &mut self.0 {
            let (current, rest) = params.split_at_mut(*n);
            opt.update(current, grads)?;
            params = rest;
        }
        Ok(())
    }
}

/// A compiled forward, backward and optimizer update. Model parameters and
/// optimizer buffers are explicit graph arguments. Replay replaces them with
/// fresh leaves only after every output has executed successfully.
pub struct TrainStep<R, const N: usize> {
    program: crate::Compiled,
    params: Vec<Tensor>,
    moments: Vec<Tensor>,
    rule: R,
    powers: [f32; 2],
}

impl<R: Rule> Optim<R> {
    pub fn capture<const N: usize>(
        &self,
        examples: [&Tensor; N],
        params: &[&Tensor],
        loss: impl FnOnce([Tensor; N], &[Tensor]) -> Result<Tensor>,
    ) -> Result<TrainStep<R, N>> {
        let first = params.first().ok_or("missing training parameters")?;
        if !self.ids.is_empty() && self.ids.iter().copied().ne(params.iter().map(|p| p.0.id)) {
            return Err("optimizer parameter sequence changed".into());
        }
        if params
            .iter()
            .any(|p| !p.is_param() || p.device() != first.device() || p.shards().is_some())
        {
            return Err("compiled training expects single-device trainable parameters".into());
        }
        let mut specs: Vec<_> = examples.iter().map(|&t| t.clone()).collect();
        let inputs = std::array::from_fn(|i| examples[i].as_param(i));
        let weights: Vec<_> = params
            .iter()
            .enumerate()
            .map(|(i, t)| t.as_param(N + i))
            .collect();
        specs.extend(weights.iter().cloned());
        let loss = loss(inputs, &weights)?;
        if loss.ndim() != 0 || !loss.is_floating_point() {
            return Err("expected a floating point scalar loss".into());
        }
        let grads = loss.backward();
        let gs: Vec<_> = weights
            .iter()
            .map(|p| {
                grads
                    .get(p)
                    .map(Tensor::detach)
                    .ok_or("missing parameter gradient")
            })
            .collect::<std::result::Result<_, _>>()?;
        let ps: Vec<_> = weights.iter().map(Tensor::detach).collect();
        let (ps, gs) = if self.fused {
            (vec![flatten(&ps)], vec![flatten(&gs)])
        } else {
            (ps, gs)
        };
        let mut rule = self.rule.clone();
        let correction = rule
            .begin(&mut self.powers.clone(), first)
            .as_param(specs.len());
        specs.push(correction.clone());
        let mut moments = vec![];
        let mut new_moments = vec![];
        let mut deltas = vec![];
        if !self.state.is_empty() && self.state.len() != ps.len() {
            return Err("fusion settings changed".into());
        }
        for (i, (p, g)) in ps.iter().zip(gs).enumerate() {
            let mut state = vec![];
            for j in 0..rule.state_len() {
                let value = match self.state.get(i) {
                    None => p.float().zeros_like(),
                    Some(current) => current.get(j).ok_or("state size changed")?.clone(),
                };
                let slot = value.as_param(specs.len());
                specs.push(slot.clone());
                state.push(slot);
                moments.push(value.materialize()?);
            }
            deltas.push(rule.delta(p, &g, &mut state, &correction)?);
            new_moments.extend(state);
        }
        if moments.len() != new_moments.len() {
            return Err("unstable optimizer state count".into());
        }
        if self.fused {
            deltas[0] = deltas[0].contiguous();
        }
        let mut outputs = vec![loss];
        let mut offset = 0;
        for (i, p) in weights.iter().enumerate() {
            let delta = if self.fused {
                let part = deltas[0].narrow(0, offset, p.numel()).reshape(p.shape());
                offset += p.numel();
                part
            } else {
                deltas[i].clone()
            };
            outputs.push(p.detach() - delta.cast(p.dtype()));
        }
        outputs.extend(new_moments);
        let program = Tensor::compile(crate::Export::from_params(&specs, outputs))?;
        let params = params
            .iter()
            .map(|p| p.materialize())
            .collect::<Result<_>>()?;
        Ok(TrainStep {
            program,
            params,
            moments,
            rule,
            powers: self.powers,
        })
    }
}

impl<R: Rule, const N: usize> TrainStep<R, N> {
    pub fn parameters(&self) -> &[Tensor] {
        &self.params
    }
    pub fn step(&mut self, inputs: [&Tensor; N]) -> Result<Tensor> {
        let mut powers = self.powers;
        let correction = self.rule.begin(&mut powers, &self.params[0]);
        let args: Vec<_> = inputs
            .into_iter()
            .chain(&self.params)
            .chain([&correction])
            .chain(&self.moments)
            .collect();
        let mut results = Tensor::run(&self.program, &args)?.into_iter();
        let loss = results.next().unwrap();
        self.params = results.by_ref().take(self.params.len()).collect();
        self.moments = results.collect();
        self.powers = powers;
        Ok(loss)
    }
}
