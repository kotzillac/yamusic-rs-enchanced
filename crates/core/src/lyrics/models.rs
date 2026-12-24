//! Локальные модели распознавания и выделения вокала. Модели скачиваются
//! только по запросу, через временный файл с проверкой SHA-256 до публикации.

use super::vocals;
use crate::config::{self, Config};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{Mutex, MutexGuard, TryLockError},
    thread,
    time::Duration,
};

const WHISPER_REPO: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/";
static MODELS_LOCK: Mutex<()> = Mutex::new(());

struct Model {
    filename: &'static str,
    sha256: &'static str,
    size: Option<u64>,
}

const BASE: Model = Model {
    filename: "ggml-base-q5_1.bin",
    sha256: "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898",
    size: Some(59_707_625),
};
const SMALL: Model = Model {
    filename: "ggml-small-q5_1.bin",
    sha256: "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb",
    size: Some(190_085_487),
};
const LARGE: Model = Model {
    filename: "ggml-large-v3-turbo-q5_0.bin",
    sha256: "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
    size: Some(574_041_195),
};
const ENCODER_BASE: Model = Model {
    filename: "whisper-base-fp16.onnx",
    sha256: "ffba51b20185377c1b89362b1128148d0132de936a32b200af973da2a11a5369",
    size: Some(41_332_612),
};
const ENCODER_SMALL: Model = Model {
    filename: "whisper-small-fp16.onnx",
    sha256: "5549cd8666ff4b694ceb128bfa48b95bdcceec29075cf2c2212f90002cc058de",
    size: Some(176_607_756),
};
const ENCODER_LARGE: Model = Model {
    filename: "whisper-large-v3-turbo-fp16.onnx",
    sha256: "fdadc70836e6b028fd5e580417c312208dad073d2d01e509e2d127c1373399d8",
    size: Some(1_274_342_603),
};
const RU: Model = Model {
    filename: "wav2vec2-ru.onnx",
    sha256: "027f226a26c4ad2bb8cd6e4f56038b9013afc3cf6ccf2cdf9aecb092c3726344",
    size: Some(317_349_970),
};
const EN: Model = Model {
    filename: "wav2vec2-en.onnx",
    sha256: "1d9a366c27b2966625cd5035ac3db8847c53bba617169912bb251b42975a3a22",
    size: Some(95_212_816),
};
const ALIGNMENT: [&Model; 2] = [&RU, &EN];

const VOCALS: Model = Model {
    filename: vocals::VOCALS_MODEL_FILENAME,
    sha256: vocals::VOCALS_MODEL_SHA256,
    size: Some(66_762_490),
};

fn whisper_model(cfg: &Config) -> &'static Model {
    match cfg.ai_lyrics_quality.as_str() {
        "fast" => &BASE,
        "balanced" => &SMALL,
        _ => &LARGE,
    }
}

fn encoder_model(cfg: &Config) -> &'static Model {
    match cfg.ai_lyrics_quality.as_str() {
        "fast" => &ENCODER_BASE,
        "balanced" => &ENCODER_SMALL,
        _ => &ENCODER_LARGE,
    }
}

fn encoder_enabled(cfg: &Config) -> bool {
    cfg!(windows) && !cfg!(feature = "cuda") && cfg.ai_lyrics_device != "cpu"
}

fn models_dir() -> PathBuf {
    config::dir().join("lyrics-models")
}

fn model_path(model: &Model) -> PathBuf {
    models_dir().join(model.filename)
}

pub(super) fn whisper_path(cfg: &Config) -> PathBuf {
    model_path(whisper_model(cfg))
}

pub(super) fn vocals_path() -> PathBuf {
    model_path(&VOCALS)
}

fn recognition_models(cfg: &Config) -> Vec<&'static Model> {
    let mut models = vec![whisper_model(cfg)];
    if cfg.ai_lyrics_vocals {
        models.push(&VOCALS);
    }
    models
}

fn selected_models(cfg: &Config) -> Vec<&'static Model> {
    let mut models = recognition_models(cfg);
    if encoder_enabled(cfg) {
        models.push(encoder_model(cfg));
    }
    if cfg.ai_lyrics_quality == "precise" {
        models.extend(ALIGNMENT);
    }
    models
}

fn alignment_models(lang: &str) -> Option<&'static [&'static Model]> {
    match lang {
        "ru" => Some(&[&RU]),
        "en" => Some(&[&EN]),
        _ => None,
    }
}

fn has_expected_size(model: &Model) -> bool {
    let Ok(metadata) = fs::metadata(model_path(model)) else {
        return false;
    };
    metadata.is_file()
        && match model.size {
            Some(size) => metadata.len() == size,
            None => (1..=100_000_000).contains(&metadata.len()),
        }
}

/// Быстрая проверка для UI. Полная проверка SHA выполняется в фоновом задании.
pub fn model_status(cfg: &Config) -> String {
    let Ok(_guard) = MODELS_LOCK.try_lock() else {
        return "Обработка моделей…".into();
    };
    let missing_recognition_bytes: u64 = recognition_models(cfg)
        .iter()
        .filter(|model| !has_expected_size(model))
        .filter_map(|model| model.size)
        .sum();
    let missing_alignment = cfg.ai_lyrics_quality == "precise"
        && ALIGNMENT.iter().any(|model| !has_expected_size(model));
    let mut status = if missing_recognition_bytes == 0 {
        "Модели распознавания загружены".into()
    } else {
        format!(
            "Загрузка при первом распознавании · {} МБ",
            missing_recognition_bytes.div_ceil(1_000_000)
        )
    };
    if missing_alignment {
        status.push_str("\nМодель выравнивания загрузится по языку песни");
    }
    if encoder_enabled(cfg) {
        let encoder = encoder_model(cfg);
        if has_expected_size(encoder) {
            status.push_str("\nМодель DirectML загружена");
        } else {
            status.push_str(&format!(
                "\nЗагрузка модели DirectML при первом распознавании · {} МБ",
                encoder.size.unwrap_or_default().div_ceil(1_000_000)
            ));
        }
    }
    status
}

fn check_cancelled(cancelled: &dyn Fn() -> bool) -> Result<(), String> {
    if cancelled() {
        Err("Загрузка моделей отменена".into())
    } else {
        Ok(())
    }
}

fn lock_models(cancelled: &dyn Fn() -> bool) -> Result<MutexGuard<'static, ()>, String> {
    loop {
        check_cancelled(cancelled)?;
        match MODELS_LOCK.try_lock() {
            Ok(guard) => return Ok(guard),
            Err(TryLockError::WouldBlock) => thread::sleep(Duration::from_millis(50)),
            Err(TryLockError::Poisoned(_)) => return Err("Ошибка доступа к моделям".into()),
        }
    }
}

fn digest_file(model: &Model, cancelled: &dyn Fn() -> bool) -> Result<bool, String> {
    if !has_expected_size(model) {
        return Ok(false);
    }
    let mut file = File::open(model_path(model))
        .map_err(|e| format!("Чтение модели {}: {e}", model.filename))?;
    let mut digest = Sha256::new();
    let mut buf = vec![0; 256 * 1024];
    loop {
        check_cancelled(cancelled)?;
        let count = file
            .read(&mut buf)
            .map_err(|e| format!("Чтение модели {}: {e}", model.filename))?;
        if count == 0 {
            break;
        }
        digest.update(&buf[..count]);
    }
    Ok(format!("{:x}", digest.finalize()) == model.sha256)
}

fn model_url(model: &Model) -> String {
    let encoder = match model.filename {
        name if name == ENCODER_BASE.filename => {
            Some(("base", "27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c"))
        }
        name if name == ENCODER_SMALL.filename => {
            Some(("small", "36050c46d777d46dc4b5f43f6d90574fc38f8732"))
        }
        name if name == ENCODER_LARGE.filename => {
            Some(("large-v3-turbo", "360ebcde2559d60bb474678be3c1de9ef347d01a"))
        }
        _ => None,
    };
    if let Some((name, revision)) = encoder {
        return format!("https://huggingface.co/onnx-community/whisper-{name}/resolve/{revision}/onnx/encoder_model_fp16.onnx");
    }
    if model.filename == RU.filename {
        return "https://huggingface.co/onnx-community/wav2vec2-large-xlsr-53-russian-ONNX/resolve/df5ba1d9e0f9a34c44eec437b441f4ae43c842eb/onnx/model_quantized.onnx".into();
    }
    if model.filename == EN.filename {
        return "https://huggingface.co/onnx-community/wav2vec2-base-960h-ONNX/resolve/729c1a6730fb549c20a1c73a3d3f96f11020225e/onnx/model_quantized.onnx".into();
    }
    if model.filename == vocals::VOCALS_MODEL_FILENAME {
        vocals::VOCALS_MODEL_URL.into()
    } else {
        format!("{WHISPER_REPO}{}", model.filename)
    }
}

fn download(
    client: &reqwest::blocking::Client,
    model: &Model,
    temporary: &Path,
    cancelled: &dyn Fn() -> bool,
) -> Result<(), String> {
    check_cancelled(cancelled)?;
    let mut response = client
        .get(model_url(model))
        .send()
        .and_then(reqwest::blocking::Response::error_for_status)
        .map_err(|e| format!("Загрузка модели {}: {e}", model.filename))?;
    let mut file = File::create(temporary)
        .map_err(|e| format!("Создание файла модели {}: {e}", model.filename))?;
    let mut digest = Sha256::new();
    let mut buf = vec![0; 256 * 1024];
    let mut total = 0u64;
    loop {
        check_cancelled(cancelled)?;
        let count = response
            .read(&mut buf)
            .map_err(|e| format!("Загрузка модели {}: {e}", model.filename))?;
        if count == 0 {
            break;
        }
        total += count as u64;
        if total > model.size.unwrap_or(100_000_000) {
            return Err(format!("Неожиданный размер модели {}", model.filename));
        }
        digest.update(&buf[..count]);
        file.write_all(&buf[..count])
            .map_err(|e| format!("Запись модели {}: {e}", model.filename))?;
    }
    if model.size.is_some_and(|expected| expected != total)
        || format!("{:x}", digest.finalize()) != model.sha256
    {
        return Err(format!(
            "Контрольная сумма модели {} не совпадает",
            model.filename
        ));
    }
    file.sync_all()
        .map_err(|e| format!("Сохранение модели {}: {e}", model.filename))?;
    drop(file);
    check_cancelled(cancelled)?;
    fs::rename(temporary, model_path(model))
        .map_err(|e| format!("Сохранение модели {}: {e}", model.filename))
}

fn ensure_models(models: &[&Model], cancelled: &dyn Fn() -> bool) -> Result<(), String> {
    let _guard = lock_models(cancelled)?;
    fs::create_dir_all(models_dir()).map_err(|e| format!("Папка моделей: {e}"))?;
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(30 * 60))
        .build()
        .map_err(|e| format!("Подготовка загрузки моделей: {e}"))?;
    for model in models {
        if digest_file(model, cancelled)? {
            continue;
        }
        let temporary = models_dir().join(format!("{}.part", model.filename));
        let result = download(&client, model, &temporary, cancelled);
        if result.is_err() {
            let _ = fs::remove_file(&temporary);
        }
        result?;
    }
    Ok(())
}

pub(super) fn ensure(cfg: &Config, cancelled: &dyn Fn() -> bool) -> Result<(), String> {
    ensure_models(&recognition_models(cfg), cancelled)
}

#[cfg(all(windows, not(feature = "cuda")))]
pub(super) fn ensure_encoder(
    cfg: &Config,
    cancelled: &dyn Fn() -> bool,
) -> Result<PathBuf, String> {
    if !encoder_enabled(cfg) {
        return Err("Модель DirectML недоступна для выбранного устройства".into());
    }
    let encoder = encoder_model(cfg);
    ensure_models(&[encoder], cancelled)?;
    Ok(model_path(encoder))
}

pub(super) fn ensure_alignment(
    lang: &str,
    cancelled: &dyn Fn() -> bool,
) -> Result<PathBuf, String> {
    let models = alignment_models(lang)
        .ok_or_else(|| format!("Для языка {lang} нет модели выравнивания"))?;
    ensure_models(models, cancelled)?;
    Ok(model_path(models[0]))
}

pub fn download_models(cfg: &Config) -> Result<(), String> {
    ensure_models(&selected_models(cfg), &|| false)
}

pub fn remove_models(cfg: &Config) -> Result<(), String> {
    super::configure(cfg);
    let _guard = lock_models(&|| false)?;
    for model in selected_models(cfg) {
        for path in [
            model_path(model),
            models_dir().join(format!("{}.part", model.filename)),
        ] {
            match fs::remove_file(path) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(format!("Удаление модели {}: {e}", model.filename)),
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filenames(models: &[&Model]) -> Vec<&'static str> {
        models.iter().map(|model| model.filename).collect()
    }

    #[test]
    fn precise_mode_downloads_alignment_models_only_on_demand_or_manually() {
        let mut cfg = Config::default();
        cfg.ai_lyrics_quality = "precise".into();
        cfg.ai_lyrics_vocals = false;
        cfg.ai_lyrics_device = "cpu".into();
        assert_eq!(filenames(&recognition_models(&cfg)), [LARGE.filename]);
        assert_eq!(
            filenames(&selected_models(&cfg)),
            [LARGE.filename, RU.filename, EN.filename]
        );
        cfg.ai_lyrics_quality = "high".into();
        assert_eq!(filenames(&selected_models(&cfg)), [LARGE.filename]);
    }

    #[test]
    fn directml_encoder_is_selected_manually_and_on_demand_for_each_quality() {
        let mut cfg = Config::default();
        cfg.ai_lyrics_vocals = false;
        let windows_directml = cfg!(windows) && !cfg!(feature = "cuda");
        for (quality, whisper, encoder) in [
            ("fast", &BASE, &ENCODER_BASE),
            ("balanced", &SMALL, &ENCODER_SMALL),
            ("high", &LARGE, &ENCODER_LARGE),
            ("precise", &LARGE, &ENCODER_LARGE),
        ] {
            cfg.ai_lyrics_quality = quality.into();
            assert_eq!(encoder_model(&cfg).filename, encoder.filename);
            assert!(model_url(encoder).ends_with("/onnx/encoder_model_fp16.onnx"));
            for device in ["auto", "gpu", "cpu"] {
                cfg.ai_lyrics_device = device.into();
                let selected = filenames(&selected_models(&cfg));
                assert_eq!(filenames(&recognition_models(&cfg)), [whisper.filename]);
                assert_eq!(
                    selected.contains(&encoder.filename),
                    windows_directml && device != "cpu"
                );
            }
        }
    }

    #[test]
    fn alignment_downloads_only_models_for_the_selected_language() {
        assert_eq!(filenames(alignment_models("ru").unwrap()), [RU.filename]);
        assert_eq!(filenames(alignment_models("en").unwrap()), [EN.filename]);
        assert!(alignment_models("zh").is_none());
        assert!(alignment_models("fr").is_none());
    }
}
