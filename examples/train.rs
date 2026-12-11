//! Pure-Rust NNUE trainer for Wustite's `(768 -> 128) x 2 -> 1` SCReLU network.
//!
//! Reads `fen;score;wdl` files produced by `examples/datagen.rs`. Scores are
//! side-to-move centipawns; WDL values are `0` (loss), `1` (draw), or `2` (win)
//! from that perspective. It trains float weights with Adam and exponentially
//! decayed learning rate against MSE on sigmoid targets. `--lambda` weights
//! the score target; `1 - --lambda` weights the game result.
//! Each epoch writes a quantized `.nnue` network and a raw little-endian float
//! checkpoint (`<out>.params`).
//!
//! At the end of training, prints the mean and worst-case centipawn difference
//! between the float model and the quantized `i16` network on a validation sample.
//!
//! Example:
//! ```text
//! RUSTFLAGS="-C target-cpu=native" cargo run --release --example train -- \
//!     --data data.txt --out net.nnue --epochs 150 --threads 4
//! ```

use std::env;
use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use wustite::Position;
use wustite::nnue::{self, HIDDEN, INPUTS, QA, QB, SCALE};

// A legal chess position contains at most 32 pieces.
const MAX_POSITION_PIECES: usize = 32;
// Retain only this many FENs for the quantized-vs-float report.
const MAX_VALIDATION_FENS: usize = 3000;
const WEIGHT_LIMIT: f32 = 1.98;
const OUTPUT_WEIGHT_LIMIT: f32 = 127.0 / QB as f32;
// Search scores are in centipawns; this scale sets the sigmoid's softness.
const LABEL_SCALE: f32 = 400.0;

/// Deterministic XorShift64* stream for initialization, splitting, and shuffling.
struct TrainingRng(u64);

impl TrainingRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn unit_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn index_below(&mut self, upper_bound: usize) -> usize {
        (self.next_u64() % upper_bound as u64) as usize
    }
}

/// Pre-extracted active feature indices for both perspectives plus the blended target.
#[derive(Clone, Copy)]
struct Sample {
    side_to_move_features: [u16; MAX_POSITION_PIECES],
    opponent_features: [u16; MAX_POSITION_PIECES],
    feature_count: u8,
    target: f32,
}

/// Float network weights trained by Adam before quantizing into `WNNU` v1 format.
#[derive(Clone)]
struct Params {
    feature_weights: Vec<f32>,
    feature_biases: Vec<f32>,
    output_weights: Vec<f32>,
    output_bias: f32,
}

impl Params {
    fn zeros() -> Self {
        Self {
            feature_weights: vec![0.0; INPUTS * HIDDEN],
            feature_biases: vec![0.0; HIDDEN],
            output_weights: vec![0.0; 2 * HIDDEN],
            output_bias: 0.0,
        }
    }

    fn random(rng: &mut TrainingRng) -> Self {
        let mut params = Self::zeros();
        for weight in &mut params.feature_weights {
            *weight = (rng.unit_f32() * 2.0 - 1.0) * 0.1;
        }
        params.feature_biases.fill(0.1);
        for weight in &mut params.output_weights {
            *weight = (rng.unit_f32() * 2.0 - 1.0) * 0.1;
        }
        params
    }

    // Bound updates; output weights must also stay within the engine's SIMD-safe range.
    fn clamp(&mut self) {
        for weight in self
            .feature_weights
            .iter_mut()
            .chain(self.feature_biases.iter_mut())
        {
            *weight = weight.clamp(-WEIGHT_LIMIT, WEIGHT_LIMIT);
        }
        for weight in &mut self.output_weights {
            *weight = weight.clamp(-OUTPUT_WEIGHT_LIMIT, OUTPUT_WEIGHT_LIMIT);
        }
    }

    /// Quantize float weights (`QA`, `QB`) and serialize them as a `WNNU` v1 `.nnue` file.
    fn to_bytes(&self) -> Vec<u8> {
        let feature_weights_i16: Vec<i16> = self
            .feature_weights
            .iter()
            .map(|w| (w * QA as f32).round().clamp(-32767.0, 32767.0) as i16)
            .collect();
        let feature_biases_i16: Vec<i16> = self
            .feature_biases
            .iter()
            .map(|w| (w * QA as f32).round().clamp(-32767.0, 32767.0) as i16)
            .collect();
        let output_weights_i16: Vec<i16> = self
            .output_weights
            .iter()
            .map(|w| (w * QB as f32).round().clamp(-127.0, 127.0) as i16)
            .collect();
        let output_bias_i32 = (self.output_bias * (QA * QB) as f32).round() as i32;
        nnue::serialize(
            &feature_weights_i16,
            &feature_biases_i16,
            &output_weights_i16,
            output_bias_i32,
        )
    }

    /// Dump raw little-endian `f32` weights so training can be resumed with `--resume`.
    fn save_raw(&self, path: &str) -> std::io::Result<()> {
        let mut bytes = Vec::with_capacity(
            (self.feature_weights.len()
                + self.feature_biases.len()
                + self.output_weights.len()
                + 1)
                * 4,
        );
        for value in self
            .feature_weights
            .iter()
            .chain(&self.feature_biases)
            .chain(&self.output_weights)
        {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&self.output_bias.to_le_bytes());
        fs::write(path, bytes)
    }

    /// Load a `.params` float checkpoint previously saved by [`Params::save_raw`].
    fn load_raw(path: &str) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let expected = (INPUTS * HIDDEN + HIDDEN + 2 * HIDDEN + 1) * 4;
        if bytes.len() != expected {
            return Err(format!(
                "{path}: expected {expected} bytes, found {}",
                bytes.len()
            ));
        }
        let mut values = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        let mut params = Self::zeros();
        for weight in params
            .feature_weights
            .iter_mut()
            .chain(params.feature_biases.iter_mut())
            .chain(params.output_weights.iter_mut())
        {
            *weight = values.next().expect("checkpoint length was validated");
        }
        params.output_bias = values.next().expect("checkpoint length was validated");
        Ok(params)
    }
}

/// Accumulated gradients and MSE loss over a mini-batch shard.
struct Grad {
    feature_weights: Vec<f32>,
    feature_biases: Vec<f32>,
    output_weights: Vec<f32>,
    output_bias: f32,
    loss: f64,
    sample_count: usize,
}

impl Grad {
    fn zeros() -> Self {
        Self {
            feature_weights: vec![0.0; INPUTS * HIDDEN],
            feature_biases: vec![0.0; HIDDEN],
            output_weights: vec![0.0; 2 * HIDDEN],
            output_bias: 0.0,
            loss: 0.0,
            sample_count: 0,
        }
    }

    fn merge(&mut self, other: &Grad) {
        for (total, value) in self.feature_weights.iter_mut().zip(&other.feature_weights) {
            *total += *value;
        }
        for (total, value) in self.feature_biases.iter_mut().zip(&other.feature_biases) {
            *total += *value;
        }
        for (total, value) in self.output_weights.iter_mut().zip(&other.output_weights) {
            *total += *value;
        }
        self.output_bias += other.output_bias;
        self.loss += other.loss;
        self.sample_count += other.sample_count;
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn accumulate_features(params: &Params, features: &[u16], accumulator: &mut [f32; HIDDEN]) {
    accumulator.copy_from_slice(&params.feature_biases);
    for &f in features {
        let start = f as usize * HIDDEN;
        let column = &params.feature_weights[start..start + HIDDEN];
        for (sum, weight) in accumulator.iter_mut().zip(column) {
            *sum += *weight;
        }
    }
}

// Returns the raw logit; training applies the sigmoid when comparing to targets.
fn forward(params: &Params, sample: &Sample) -> f32 {
    let feature_count = sample.feature_count as usize;
    let mut side_to_move = [0f32; HIDDEN];
    let mut opponent = [0f32; HIDDEN];
    accumulate_features(
        params,
        &sample.side_to_move_features[..feature_count],
        &mut side_to_move,
    );
    accumulate_features(
        params,
        &sample.opponent_features[..feature_count],
        &mut opponent,
    );
    let mut output = params.output_bias;
    for h in 0..HIDDEN {
        let own_activation = side_to_move[h].clamp(0.0, 1.0);
        let opponent_activation = opponent[h].clamp(0.0, 1.0);
        output += params.output_weights[h] * own_activation * own_activation
            + params.output_weights[HIDDEN + h] * opponent_activation * opponent_activation;
    }
    output
}

/// Compute MSE loss and accumulate analytical gradients for one sample.
fn backward(params: &Params, sample: &Sample, grad: &mut Grad) {
    let feature_count = sample.feature_count as usize;
    let mut side_to_move = [0f32; HIDDEN];
    let mut opponent = [0f32; HIDDEN];
    accumulate_features(
        params,
        &sample.side_to_move_features[..feature_count],
        &mut side_to_move,
    );
    accumulate_features(
        params,
        &sample.opponent_features[..feature_count],
        &mut opponent,
    );

    let mut output = params.output_bias;
    for h in 0..HIDDEN {
        let own_activation = side_to_move[h].clamp(0.0, 1.0);
        let opponent_activation = opponent[h].clamp(0.0, 1.0);
        output += params.output_weights[h] * own_activation * own_activation
            + params.output_weights[HIDDEN + h] * opponent_activation * opponent_activation;
    }
    let prediction = sigmoid(output);
    let error = prediction - sample.target;
    grad.loss += (error * error) as f64;
    grad.sample_count += 1;
    let output_gradient = 2.0 * error * prediction * (1.0 - prediction);
    grad.output_bias += output_gradient;

    let mut side_to_move_gradient = [0f32; HIDDEN];
    let mut opponent_gradient = [0f32; HIDDEN];
    for h in 0..HIDDEN {
        let own_activation = side_to_move[h].clamp(0.0, 1.0);
        let opponent_activation = opponent[h].clamp(0.0, 1.0);
        grad.output_weights[h] += output_gradient * own_activation * own_activation;
        grad.output_weights[HIDDEN + h] +=
            output_gradient * opponent_activation * opponent_activation;
        if side_to_move[h] > 0.0 && side_to_move[h] < 1.0 {
            side_to_move_gradient[h] =
                output_gradient * params.output_weights[h] * 2.0 * own_activation;
        }
        if opponent[h] > 0.0 && opponent[h] < 1.0 {
            opponent_gradient[h] =
                output_gradient * params.output_weights[HIDDEN + h] * 2.0 * opponent_activation;
        }
    }
    for h in 0..HIDDEN {
        grad.feature_biases[h] += side_to_move_gradient[h] + opponent_gradient[h];
    }
    for &feature in &sample.side_to_move_features[..feature_count] {
        let start = feature as usize * HIDDEN;
        let column = &mut grad.feature_weights[start..start + HIDDEN];
        for (weight_gradient, activation_gradient) in column.iter_mut().zip(&side_to_move_gradient)
        {
            *weight_gradient += *activation_gradient;
        }
    }
    for &feature in &sample.opponent_features[..feature_count] {
        let start = feature as usize * HIDDEN;
        let column = &mut grad.feature_weights[start..start + HIDDEN];
        for (weight_gradient, activation_gradient) in column.iter_mut().zip(&opponent_gradient) {
            *weight_gradient += *activation_gradient;
        }
    }
}

/// Standard Adam optimizer state (first/second moments and step counter).
struct Adam {
    m: Params,
    v: Params,
    step: i32,
}

impl Adam {
    fn new() -> Self {
        Self {
            m: Params::zeros(),
            v: Params::zeros(),
            step: 0,
        }
    }

    fn apply(&mut self, params: &mut Params, grad: &Grad, learning_rate: f32, gradient_scale: f32) {
        const BETA1: f32 = 0.9;
        const BETA2: f32 = 0.999;
        const EPS: f32 = 1e-8;
        self.step += 1;
        let c1 = 1.0 - BETA1.powi(self.step);
        let c2 = 1.0 - BETA2.powi(self.step);
        let update_parameter = |parameter: &mut f32,
                                gradient: f32,
                                first_moment: &mut f32,
                                second_moment: &mut f32| {
            let gradient = gradient * gradient_scale;
            *first_moment = BETA1 * *first_moment + (1.0 - BETA1) * gradient;
            *second_moment = BETA2 * *second_moment + (1.0 - BETA2) * gradient * gradient;
            *parameter -=
                learning_rate * (*first_moment / c1) / ((*second_moment / c2).sqrt() + EPS);
        };
        for index in 0..params.feature_weights.len() {
            update_parameter(
                &mut params.feature_weights[index],
                grad.feature_weights[index],
                &mut self.m.feature_weights[index],
                &mut self.v.feature_weights[index],
            );
        }
        for index in 0..params.feature_biases.len() {
            update_parameter(
                &mut params.feature_biases[index],
                grad.feature_biases[index],
                &mut self.m.feature_biases[index],
                &mut self.v.feature_biases[index],
            );
        }
        for index in 0..params.output_weights.len() {
            update_parameter(
                &mut params.output_weights[index],
                grad.output_weights[index],
                &mut self.m.output_weights[index],
                &mut self.v.output_weights[index],
            );
        }
        update_parameter(
            &mut params.output_bias,
            grad.output_bias,
            &mut self.m.output_bias,
            &mut self.v.output_bias,
        );
        params.clamp();
    }
}

fn build_sample(position: &Position, target: f32) -> Sample {
    let side_to_move = position.side_to_move();
    let mut sample = Sample {
        side_to_move_features: [0; MAX_POSITION_PIECES],
        opponent_features: [0; MAX_POSITION_PIECES],
        feature_count: 0,
        target,
    };
    let mut feature_count = 0;
    for square in position.occupied() {
        if let Some(piece) = position.piece_on(square) {
            if feature_count < MAX_POSITION_PIECES {
                sample.side_to_move_features[feature_count] =
                    nnue::feature_index(side_to_move, piece, square) as u16;
                sample.opponent_features[feature_count] =
                    nnue::feature_index(side_to_move.flip(), piece, square) as u16;
                feature_count += 1;
            }
        }
    }
    sample.feature_count = feature_count as u8;
    sample
}

struct Line<'a> {
    fen: &'a str,
    score_cp: f32,
    wdl_target: f32,
}

fn parse_line(line: &str) -> Option<Line<'_>> {
    let mut parts = line.split(';');
    let fen = parts.next()?;
    let score_cp: f32 = parts.next()?.trim().parse().ok()?;
    // Convert datagen's 0/1/2 labels to loss/draw/win targets in 0.0..=1.0.
    let wdl_target: f32 = parts.next()?.trim().parse::<f32>().ok()? / 2.0;
    Some(Line {
        fen,
        score_cp,
        wdl_target,
    })
}

fn target_from_line(line: &Line, score_weight: f32) -> f32 {
    score_weight * sigmoid(line.score_cp / LABEL_SCALE) + (1.0 - score_weight) * line.wdl_target
}

struct Settings {
    data_paths: Vec<String>,
    output_path: String,
    epochs: usize,
    batch_size: usize,
    learning_rate: f32,
    final_learning_rate: f32,
    score_weight: f32,
    thread_count: usize,
    seed: u64,
    position_limit: usize,
    validation_fraction: f32,
    resume_path: Option<String>,
}

fn parse_settings() -> Result<Settings, String> {
    let mut settings = Settings {
        data_paths: Vec::new(),
        output_path: String::from("net.nnue"),
        epochs: 150,
        batch_size: 16384,
        learning_rate: 0.008,
        final_learning_rate: 0.0001,
        score_weight: 1.0,
        thread_count: 2,
        seed: 1,
        position_limit: usize::MAX,
        validation_fraction: 0.02,
        resume_path: None,
    };
    let mut args = env::args().skip(1);
    while let Some(option) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {option}"))?;
        match option.as_str() {
            "--data" => settings.data_paths = value.split(',').map(str::to_string).collect(),
            "--out" => settings.output_path = value,
            "--epochs" => settings.epochs = value.parse().map_err(|_| "bad --epochs")?,
            "--batch" => settings.batch_size = value.parse().map_err(|_| "bad --batch")?,
            "--lr" => settings.learning_rate = value.parse().map_err(|_| "bad --lr")?,
            "--lr-final" => {
                settings.final_learning_rate = value.parse().map_err(|_| "bad --lr-final")?
            }
            "--lambda" => settings.score_weight = value.parse().map_err(|_| "bad --lambda")?,
            "--threads" => settings.thread_count = value.parse().map_err(|_| "bad --threads")?,
            "--seed" => settings.seed = value.parse().map_err(|_| "bad --seed")?,
            "--limit" => settings.position_limit = value.parse().map_err(|_| "bad --limit")?,
            "--validation" => {
                settings.validation_fraction = value.parse().map_err(|_| "bad --validation")?
            }
            "--resume" => settings.resume_path = Some(value),
            _ => return Err(format!("unknown option {option}")),
        }
    }
    if settings.data_paths.is_empty() {
        return Err(String::from("--data is required"));
    }
    if settings.epochs == 0 {
        return Err(String::from("--epochs must be at least 1"));
    }
    if !(0.0..=1.0).contains(&settings.score_weight) {
        return Err(String::from("--lambda must be between 0 and 1"));
    }
    if !(0.0..=1.0).contains(&settings.validation_fraction) {
        return Err(String::from("--validation must be between 0 and 1"));
    }
    if !settings.learning_rate.is_finite() || settings.learning_rate <= 0.0 {
        return Err(String::from("--lr must be finite and greater than 0"));
    }
    if !settings.final_learning_rate.is_finite() || settings.final_learning_rate < 0.0 {
        return Err(String::from("--lr-final must be finite and non-negative"));
    }
    settings.thread_count = settings.thread_count.max(1);
    settings.batch_size = settings.batch_size.max(1);
    Ok(settings)
}

fn evaluate_set(params: &Params, samples: &[Sample], thread_count: usize) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let samples_per_worker = samples.len().div_ceil(thread_count);
    let total: f64 = std::thread::scope(|scope| {
        let handles: Vec<_> = samples
            .chunks(samples_per_worker)
            .map(|part| {
                scope.spawn(move || {
                    let mut sum = 0.0f64;
                    for sample in part {
                        let error = sigmoid(forward(params, sample)) - sample.target;
                        sum += (error * error) as f64;
                    }
                    sum
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("evaluation worker panicked"))
            .sum()
    });
    total / samples.len() as f64
}

fn quantization_report(params: &Params, validation_fens: &[String]) {
    let Ok(net) = nnue::Network::from_bytes(&params.to_bytes()) else {
        eprintln!("exported network failed to load");
        return;
    };
    let mut total_absolute_difference_cp = 0.0f64;
    let mut worst_difference_cp = 0.0f64;
    let mut compared_positions = 0usize;
    for fen in validation_fens {
        let Ok(pos) = Position::from_fen(fen) else {
            continue;
        };
        let sample = build_sample(&pos, 0.0);
        let float_cp = forward(params, &sample) as f64 * SCALE as f64;
        let mut acc = nnue::Accumulator::default();
        nnue::refresh(&net, &mut acc, &pos);
        let int_cp = nnue::evaluate(&net, &acc, pos.side_to_move()) as f64;
        let diff = (float_cp - int_cp).abs();
        total_absolute_difference_cp += diff;
        worst_difference_cp = worst_difference_cp.max(diff);
        compared_positions += 1;
    }
    if compared_positions > 0 {
        eprintln!(
            "quantization: mean |float - int| = {:.2} cp, worst {:.1} cp over {compared_positions} positions",
            total_absolute_difference_cp / compared_positions as f64,
            worst_difference_cp
        );
    }
}

fn main() -> ExitCode {
    let settings = match parse_settings() {
        Ok(s) => s,
        Err(message) => {
            eprintln!("{message}");
            eprintln!(
                "usage: train --data FILE[,FILE] [--out NET] [--epochs N] [--batch N] [--lr X] [--lr-final X] [--lambda X] [--threads N] [--limit N] [--validation X] [--resume RAW]"
            );
            return ExitCode::from(2);
        }
    };

    let started = Instant::now();
    let mut texts = Vec::new();
    for path in &settings.data_paths {
        match fs::read_to_string(path) {
            Ok(text) => texts.push(text),
            Err(error) => {
                eprintln!("cannot read {path}: {error}");
                return ExitCode::from(2);
            }
        }
    }

    let mut validation_fens: Vec<String> = Vec::new();
    let mut rng = TrainingRng::new(settings.seed);
    let mut train: Vec<Sample> = Vec::new();
    let mut validation: Vec<Sample> = Vec::new();
    'outer: for text in &texts {
        for raw in text.lines() {
            if train.len() + validation.len() >= settings.position_limit {
                break 'outer;
            }
            let Some(line) = parse_line(raw) else {
                continue;
            };
            let Ok(pos) = Position::from_fen(line.fen) else {
                continue;
            };
            let sample = build_sample(&pos, target_from_line(&line, settings.score_weight));
            if rng.unit_f32() < settings.validation_fraction {
                if validation_fens.len() < MAX_VALIDATION_FENS {
                    validation_fens.push(line.fen.to_string());
                }
                validation.push(sample);
            } else {
                train.push(sample);
            }
        }
    }
    drop(texts);
    eprintln!(
        "loaded {} training and {} validation positions in {:.1}s",
        train.len(),
        validation.len(),
        started.elapsed().as_secs_f64()
    );
    if train.is_empty() {
        eprintln!("no training data");
        return ExitCode::from(2);
    }

    let mut params = match &settings.resume_path {
        Some(path) => match Params::load_raw(path) {
            Ok(p) => p,
            Err(message) => {
                eprintln!("{message}");
                return ExitCode::from(2);
            }
        },
        None => Params::random(&mut rng),
    };
    let mut adam = Adam::new();
    let raw_path = format!("{}.params", settings.output_path);

    let mut order: Vec<usize> = (0..train.len()).collect();
    for epoch in 0..settings.epochs {
        let progress = if settings.epochs > 1 {
            epoch as f32 / (settings.epochs - 1) as f32
        } else {
            0.0
        };
        let learning_rate = settings.learning_rate
            * (settings.final_learning_rate / settings.learning_rate).powf(progress);

        for index in (1..order.len()).rev() {
            let swap_index = rng.index_below(index + 1);
            order.swap(index, swap_index);
        }

        let mut epoch_loss = 0.0f64;
        let mut epoch_count = 0usize;
        for batch in order.chunks(settings.batch_size) {
            let chunk_size = batch.len().div_ceil(settings.thread_count);
            let mut total = Grad::zeros();
            let current_params = &params;
            let training_samples = &train;
            let grads: Vec<Grad> = std::thread::scope(|scope| {
                let handles: Vec<_> = batch
                    .chunks(chunk_size)
                    .map(|part| {
                        scope.spawn(move || {
                            let mut grad = Grad::zeros();
                            for &index in part {
                                backward(current_params, &training_samples[index], &mut grad);
                            }
                            grad
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| handle.join().expect("gradient worker panicked"))
                    .collect()
            });
            for grad in &grads {
                total.merge(grad);
            }
            epoch_loss += total.loss;
            epoch_count += total.sample_count;
            let gradient_scale = 1.0 / total.sample_count.max(1) as f32;
            adam.apply(&mut params, &total, learning_rate, gradient_scale);
        }

        let validation_loss = evaluate_set(&params, &validation, settings.thread_count);
        eprintln!(
            "epoch {:>3}/{} lr {:.6} train {:.6} validation {:.6} ({:.0}s)",
            epoch + 1,
            settings.epochs,
            learning_rate,
            epoch_loss / epoch_count.max(1) as f64,
            validation_loss,
            started.elapsed().as_secs_f64()
        );

        if let Err(error) = fs::write(&settings.output_path, params.to_bytes()) {
            eprintln!("cannot write {}: {error}", settings.output_path);
            return ExitCode::from(2);
        }
        if let Err(error) = params.save_raw(&raw_path) {
            eprintln!("cannot write {raw_path}: {error}");
        }
    }

    quantization_report(&params, &validation_fens);
    eprintln!("wrote {}", settings.output_path);
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_params(seed: u64) -> Params {
        let mut rng = TrainingRng::new(seed);
        let mut p = Params::random(&mut rng);
        for weight in &mut p.feature_weights {
            *weight *= 3.0;
        }
        p.clamp();
        p
    }

    fn sample_for(fen: &str, target: f32) -> Sample {
        build_sample(&Position::from_fen(fen).expect("fen"), target)
    }

    #[test]
    fn analytic_gradient_matches_numeric_gradient() {
        let fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";
        let sample = sample_for(fen, 0.62);
        let params = small_params(5);
        let mut grad = Grad::zeros();
        backward(&params, &sample, &mut grad);

        let loss = |p: &Params| {
            let e = sigmoid(forward(p, &sample)) - sample.target;
            (e * e) as f64
        };
        let eps = 1e-3f32;
        let mut checked = 0;
        let mut worst = 0.0f64;
        let touched: Vec<usize> = sample.side_to_move_features[..sample.feature_count as usize]
            .iter()
            .map(|&f| f as usize * HIDDEN)
            .collect();
        for &base in touched.iter().take(4) {
            for h in (0..HIDDEN).step_by(11) {
                let mut plus = params.clone();
                let mut minus = params.clone();
                plus.feature_weights[base + h] += eps;
                minus.feature_weights[base + h] -= eps;
                let numeric = (loss(&plus) - loss(&minus)) / (2.0 * eps as f64);
                let analytic = grad.feature_weights[base + h] as f64;
                worst = worst.max((numeric - analytic).abs());
                checked += 1;
            }
        }
        for h in (0..2 * HIDDEN).step_by(17) {
            let mut plus = params.clone();
            let mut minus = params.clone();
            plus.output_weights[h] += eps;
            minus.output_weights[h] -= eps;
            let numeric = (loss(&plus) - loss(&minus)) / (2.0 * eps as f64);
            worst = worst.max((numeric - grad.output_weights[h] as f64).abs());
            checked += 1;
        }
        let mut plus = params.clone();
        let mut minus = params.clone();
        plus.output_bias += eps;
        minus.output_bias -= eps;
        let numeric = (loss(&plus) - loss(&minus)) / (2.0 * eps as f64);
        worst = worst.max((numeric - grad.output_bias as f64).abs());
        assert!(checked > 20);
        assert!(worst < 2e-3, "worst gradient difference {worst}");
    }

    #[test]
    fn exported_network_matches_the_float_model() {
        let mut params = small_params(9);
        for weight in params
            .feature_weights
            .iter_mut()
            .chain(params.feature_biases.iter_mut())
        {
            *weight = (*weight * QA as f32).round() / QA as f32;
        }
        for weight in &mut params.output_weights {
            *weight = (*weight * QB as f32).round() / QB as f32;
        }
        params.output_bias = (params.output_bias * (QA * QB) as f32).round() / (QA * QB) as f32;
        let net = nnue::Network::from_bytes(&params.to_bytes()).expect("export loads");
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
            "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen).expect("fen");
            let sample = build_sample(&pos, 0.5);
            let float_cp = forward(&params, &sample) * SCALE as f32;
            let mut acc = nnue::Accumulator::default();
            nnue::refresh(&net, &mut acc, &pos);
            let int_cp = nnue::evaluate(&net, &acc, pos.side_to_move()) as f32;
            assert!(
                (float_cp - int_cp).abs() < 2.0,
                "{fen}: float {float_cp} vs integer {int_cp}"
            );
        }
    }

    #[test]
    fn adam_reduces_loss_on_a_small_fixed_set() {
        let fens = [
            ("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", 0.8),
            ("4k3/4p3/8/8/8/8/8/4K3 w - - 0 1", 0.2),
            ("4k3/8/8/8/8/8/8/3QK3 w - - 0 1", 0.95),
            ("3qk3/8/8/8/8/8/8/4K3 w - - 0 1", 0.05),
        ];
        let samples: Vec<Sample> = fens.iter().map(|(f, t)| sample_for(f, *t)).collect();
        let mut rng = TrainingRng::new(3);
        let mut params = Params::random(&mut rng);
        let mut adam = Adam::new();
        let before = evaluate_set(&params, &samples, 1);
        for _ in 0..200 {
            let mut grad = Grad::zeros();
            for s in &samples {
                backward(&params, s, &mut grad);
            }
            adam.apply(&mut params, &grad, 0.01, 1.0 / samples.len() as f32);
        }
        let after = evaluate_set(&params, &samples, 1);
        assert!(after < before * 0.2, "loss {before} -> {after}");
    }
}
