//! Выделение вокала моделью UVR MDX-Net Voc_FT в ONNX Runtime.
//!
//! Модель принимает комплексную STFT стереосигнала 44,1 кГц. Параметры модели
//! взяты из таблицы UVR (ключ 77d07b2667ddf05b9e3175941b4454a0).

use ort::{session::Session, value::Tensor};
use rustfft::{num_complex::Complex32, FftPlanner};
use std::{f32::consts::TAU, path::Path};

pub const VOCALS_MODEL_FILENAME: &str = "UVR-MDX-NET-Voc_FT.onnx";
pub const VOCALS_MODEL_URL: &str =
    "https://huggingface.co/Anjok/model-repo/resolve/main/UVR-MDX-NET-Voc_FT.onnx";
pub const VOCALS_MODEL_SHA256: &str =
    "534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111";

const FFT_SIZE: usize = 7680;
const HOP: usize = 1024;
const FREQUENCIES: usize = 3072;
const FRAMES: usize = 256;
const TENSOR_SIZE: usize = 4 * FREQUENCIES * FRAMES;
const CHUNK: usize = HOP * (FRAMES - 1);
const TRIM: usize = FFT_SIZE / 2;
const USABLE: usize = CHUNK - 2 * TRIM;
const OVERLAP: usize = 16 * HOP;
const STRIDE: usize = USABLE - OVERLAP;
const COMPENSATION: f32 = 1.021;

fn offset(channel: usize, frequency: usize, frame: usize) -> usize {
    (channel * FREQUENCIES + frequency) * FRAMES + frame
}

/// Периодическое окно Ханна, такое же, как у STFT при обучении модели.
fn hann() -> Vec<f32> {
    (0..FFT_SIZE)
        .map(|i| 0.5 - 0.5 * (TAU * i as f32 / FFT_SIZE as f32).cos())
        .collect()
}

fn input_sample(stereo: &[f32], sample: isize, channel: usize) -> f32 {
    let value = if sample >= 0 {
        stereo
            .get(sample as usize * 2 + channel)
            .copied()
            .unwrap_or(0.0)
    } else {
        0.0
    };
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

/// Комплексные спектры L/R укладываются в [1, 4, частота, время].
fn spectrum(stereo: &[f32], start: usize, window: &[f32], fft: &dyn rustfft::Fft<f32>) -> Vec<f32> {
    let mut result = vec![0.0; TENSOR_SIZE];
    let mut bins = vec![Complex32::default(); FFT_SIZE];
    let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
    for channel in 0..2 {
        for frame in 0..FRAMES {
            let center = frame * HOP;
            for (i, bin) in bins.iter_mut().enumerate() {
                // STFT с отражением на границах входного фрагмента.
                let local = center as isize + i as isize - TRIM as isize;
                let local = if local < 0 {
                    -local
                } else if local >= CHUNK as isize {
                    2 * CHUNK as isize - 2 - local
                } else {
                    local
                };
                let sample = start as isize + local - TRIM as isize;
                *bin = Complex32::new(input_sample(stereo, sample, channel) * window[i], 0.0);
            }
            fft.process_with_scratch(&mut bins, &mut scratch);
            for (frequency, bin) in bins[..FREQUENCIES].iter().enumerate() {
                result[offset(channel * 2, frequency, frame)] = bin.re;
                result[offset(channel * 2 + 1, frequency, frame)] = bin.im;
            }
        }
    }
    result
}

/// Восстановление моно через обратную STFT с нормализацией перекрывающихся окон.
fn waveform(spectrogram: &[f32], window: &[f32], fft: &dyn rustfft::Fft<f32>) -> Vec<f32> {
    let mut waveform = vec![0.0; CHUNK];
    let mut weights = vec![0.0; CHUNK];
    let mut bins = vec![Complex32::default(); FFT_SIZE];
    let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
    for frame in 0..FRAMES {
        bins.fill(Complex32::default());
        for frequency in 0..FREQUENCIES {
            // Линейность обратного FFT позволяет сложить L/R до вычисления.
            let real = (spectrogram[offset(0, frequency, frame)]
                + spectrogram[offset(2, frequency, frame)])
                * 0.5;
            let imaginary = (spectrogram[offset(1, frequency, frame)]
                + spectrogram[offset(3, frequency, frame)])
                * 0.5;
            bins[frequency] = Complex32::new(real, imaginary);
            if frequency != 0 {
                bins[FFT_SIZE - frequency] = bins[frequency].conj();
            }
        }
        fft.process_with_scratch(&mut bins, &mut scratch);
        let center = frame * HOP;
        for (i, bin) in bins.iter().enumerate() {
            let index = center as isize + i as isize - TRIM as isize;
            if index >= 0 && index < CHUNK as isize {
                let index = index as usize;
                waveform[index] += bin.re * window[i] / FFT_SIZE as f32;
                weights[index] += window[i] * window[i];
            }
        }
    }
    for (sample, weight) in waveform.iter_mut().zip(weights) {
        *sample = if weight > 1e-8 { *sample / weight } else { 0.0 };
    }
    waveform
}

/// Выделяет вокал из интерливированного стерео f32, 44 100 сэмплов/с.
/// Возвращает моно той же длительности и частоты дискретизации.
pub fn separate_vocals(
    stereo_44100: &[f32],
    model: &Path,
    gpu: bool,
    progress: &mut dyn FnMut(f32, bool),
    cancelled: &dyn Fn() -> bool,
) -> Result<Vec<f32>, String> {
    if stereo_44100.is_empty() || !stereo_44100.len().is_multiple_of(2) {
        return Err("Некорректное стерео для выделения вокала".into());
    }
    if cancelled() {
        return Err("Выделение вокала отменено".into());
    }
    let gpu_session = gpu.then(|| create_session(model, true));
    let (mut session, mut gpu_active) = match gpu_session {
        Some(Ok(session)) => (session, true),
        Some(Err(error)) => {
            crate::config::log(format!("Выделение вокала на GPU недоступно: {error}"));
            (create_session(model, false)?, false)
        }
        None => (create_session(model, false)?, false),
    };

    let mut planner = FftPlanner::<f32>::new();
    let forward = planner.plan_fft_forward(FFT_SIZE);
    let inverse = planner.plan_fft_inverse(FFT_SIZE);
    let window = hann();
    let samples = stereo_44100.len() / 2;
    let mut result = vec![0.0; samples];
    let mut start = 0;
    progress(0.0, gpu_active);
    loop {
        if cancelled() {
            return Err("Выделение вокала отменено".into());
        }
        let spectrum = spectrum(stereo_44100, start, &window, &*forward);
        let input = Tensor::from_array(([1, 4, FREQUENCIES, FRAMES], spectrum))
            .map_err(|e| format!("Подготовка спектра: {e}"))?;
        let mut mono = infer_chunk(&mut session, &input, &window, &*inverse);
        if let Some(error) = mono.as_ref().err().filter(|_| gpu_active && !cancelled()) {
            crate::config::log(format!("Выделение вокала продолжится на CPU: {error}"));
            session = create_session(model, false)?;
            gpu_active = false;
            progress(start as f32 / samples as f32, false);
            mono = infer_chunk(&mut session, &input, &window, &*inverse);
        }
        if cancelled() {
            return Err("Выделение вокала отменено".into());
        }
        let mono = mono?;
        let remaining = samples - start;
        let count = remaining.min(USABLE);
        for i in 0..count {
            let sample = mono[TRIM + i] * COMPENSATION;
            if !sample.is_finite() {
                return Err("Модель выделения вокала вернула некорректный результат".into());
            }
            // Смешиваем края соседних фрагментов, не меняя длину и тайминг.
            if start != 0 && i < OVERLAP {
                let alpha = i as f32 / OVERLAP as f32;
                result[start + i] = result[start + i] * (1.0 - alpha) + sample * alpha;
            } else {
                result[start + i] = sample;
            }
        }
        progress((start + count) as f32 / samples as f32, gpu_active);
        if remaining <= USABLE {
            break;
        }
        start += STRIDE;
    }
    Ok(result)
}

pub(super) fn create_session(model: &Path, gpu: bool) -> Result<Session, String> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 4))
        .unwrap_or(1);
    let builder = Session::builder()
        .and_then(|builder| builder.with_intra_threads(threads))
        .map_err(|e| format!("ONNX Runtime: {e}"))?;
    let builder = if gpu {
        #[cfg(target_os = "windows")]
        {
            use ort::execution_providers::DirectMLExecutionProvider;
            builder
                .with_parallel_execution(false)
                .and_then(|builder| builder.with_memory_pattern(false))
                .and_then(|builder| {
                    builder.with_execution_providers([DirectMLExecutionProvider::default()
                        .build()
                        .error_on_failure()])
                })
                .map_err(|e| format!("DirectML: {e}"))?
        }
        #[cfg(not(target_os = "windows"))]
        return Err("DirectML доступен только на Windows".into());
    } else {
        builder
    };
    builder
        .commit_from_file(model)
        .map_err(|e| format!("ONNX Runtime: {e}"))
}

fn infer_chunk(
    session: &mut Session,
    input: &Tensor<f32>,
    window: &[f32],
    inverse: &dyn rustfft::Fft<f32>,
) -> Result<Vec<f32>, String> {
    let outputs = session
        .run(ort::inputs![input])
        .map_err(|e| format!("Выделение вокала: {e}"))?;
    let (shape, output) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("Спектр вокала: {e}"))?;
    if **shape != [1, 4, FREQUENCIES as i64, FRAMES as i64] || output.len() != TENSOR_SIZE {
        return Err("Неожиданный размер спектра вокала".into());
    }
    if !output.iter().all(|sample| sample.is_finite()) {
        return Err("Модель выделения вокала вернула некорректный результат".into());
    }
    Ok(waveform(output, window, inverse))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stft_roundtrip_preserves_stereo_downmix_and_time() {
        let mut planner = FftPlanner::<f32>::new();
        let window = hann();
        let forward = planner.plan_fft_forward(FFT_SIZE);
        let inverse = planner.plan_fft_inverse(FFT_SIZE);
        let signal: Vec<f32> = (0..USABLE)
            .flat_map(|i| {
                let x = (TAU * 440.0 * i as f32 / 44_100.0).sin();
                [x * 0.5, x * 0.25]
            })
            .collect();
        let spectrogram = spectrum(&signal, 0, &window, &*forward);
        let restored = waveform(&spectrogram, &window, &*inverse);
        // Отсекается только верх спектра, поэтому 440 Гц восстанавливается точно.
        for i in 4096..(USABLE - 4096) {
            let expected = (signal[2 * i] + signal[2 * i + 1]) * 0.5;
            assert!((restored[TRIM + i] - expected).abs() < 0.002);
        }
    }
}
