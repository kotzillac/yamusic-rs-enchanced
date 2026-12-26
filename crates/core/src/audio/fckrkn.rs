mod remote;

use super::inserts::Clip;
use crate::config::{dir, log};
use opus_decoder::OpusDecoder;
use std::io::Read;

const MAX_BYTES: usize = 4_000_000;
const BASE_URL: Option<&str> = option_env!("YAMUSIC_FCKRKN_BASE_URL");

pub(crate) fn load(id: &str, rate: u32, channels: u16) -> Vec<Clip> {
    let id = id.split(':').next().unwrap_or_default();
    if id.is_empty() || !id.bytes().all(|b| b.is_ascii_digit()) {
        return vec![];
    }
    let path = dir().join("fckrkn").join(format!("{id}.fckrkn"));
    load_from(&path, rate, channels, || {
        remote::fetch(BASE_URL?.trim(), id)
    })
}

fn load_from(
    path: &std::path::Path,
    rate: u32,
    channels: u16,
    fetch: impl FnOnce() -> Option<Vec<u8>>,
) -> Vec<Clip> {
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return fetch()
                .and_then(|bytes| parse(&bytes, rate, channels))
                .unwrap_or_default();
        }
        Err(e) => {
            log(format!("{}: {e}", path.display()));
            return vec![];
        }
    };
    let mut bytes = Vec::new();
    // 3000 пакетов за минуту плюс задержка кодера и округление каждого фрагмента.
    if file
        .take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .is_ok()
        && bytes.len() <= MAX_BYTES
    {
        if let Some(clips) = parse(&bytes, rate, channels) {
            return clips;
        }
    }
    log(format!(
        "FCKRKN: не удалось прочитать вставки {}",
        path.display()
    ));
    vec![]
}

fn word(data: &mut &[u8]) -> Option<usize> {
    Some(u16::from_le_bytes(data.split_off(..2)?.try_into().ok()?) as usize)
}

fn millis(data: &mut &[u8]) -> Option<u64> {
    Some(u32::from_le_bytes(data.split_off(..4)?.try_into().ok()?) as u64)
}

fn parse(mut data: &[u8], rate: u32, channels: u16) -> Option<Vec<Clip>> {
    data = data.strip_prefix(b"FCKRKN\x01\x00")?;
    let count = word(&mut data)?;
    if !(1..=64).contains(&count) || !(8000..=192000).contains(&rate) || !matches!(channels, 1 | 2)
    {
        return None;
    }
    let mut clips = Vec::with_capacity(count);
    let mut previous_end = 0;
    let mut total = 0;
    for _ in 0..count {
        let start = millis(&mut data)?;
        let end = millis(&mut data)?;
        let skip = word(&mut data)?;
        let packets = word(&mut data)?;
        if start < previous_end || end <= start || skip > 960 {
            return None;
        }
        previous_end = end;
        total += end - start;
        if total > 60000 || packets != (skip + (end - start) as usize * 48).div_ceil(960) {
            return None;
        }
        let mut decoder = OpusDecoder::new(48000, 2).ok()?;
        let mut pcm = vec![0.0; packets * 1920];
        for frame in pcm.as_chunks_mut::<1920>().0 {
            let size = word(&mut data)?;
            if !(1..=1275).contains(&size) {
                return None;
            }
            let packet = data.split_off(..size)?;
            if decoder.decode_float(packet, frame, false).ok()? != 960 {
                return None;
            }
        }
        // Убираем задержку Opus. Округляем обе границы независимо для смежных вставок.
        let pcm = &pcm[skip * 2..];
        let rate = u64::from(rate);
        let first = start * rate / 1000;
        let frames = end * rate / 1000 - first;
        let mut samples = Vec::with_capacity(frames as usize * channels as usize);
        for i in 0..frames {
            let pos = i * 48000;
            let a = ((pos / rate) as usize * 2).min(pcm.len() - 2);
            let b = (a + 2).min(pcm.len() - 2);
            let frac = (pos % rate) as f32 / rate as f32;
            let sample = |c: usize| pcm[a + c] + (pcm[b + c] - pcm[a + c]) * frac;
            if channels == 1 {
                samples.push((sample(0) + sample(1)) * 0.5);
            } else {
                samples.extend([sample(0), sample(1)]);
            }
        }
        clips.push(Clip {
            start: first * u64::from(channels),
            samples,
        });
    }
    data.is_empty().then_some(clips)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Один пакет тишины Opus, 20 мс. Интервал [1, 11) мс.
    const SILENCE: &[u8] =
        b"FCKRKN\x01\0\x01\0\x01\0\0\0\x0b\0\0\0\x38\x01\x01\0\x03\0\xfc\xff\xfe";

    #[test]
    fn remote_is_memory_only_and_local_takes_priority() {
        let path = std::env::temp_dir().join(format!("fckrkn-{}.test", std::process::id()));
        assert!(!path.exists());
        assert!(load_from(&path, 44100, 2, || None).is_empty());
        assert!(load_from(&path, 44100, 2, || Some(b"wrong".to_vec())).is_empty());
        let clips = load_from(&path, 44100, 2, || Some(SILENCE.to_vec()));
        assert_eq!(clips[0].samples.len(), 882);
        assert!(!path.exists());
        std::fs::write(&path, SILENCE).unwrap();
        let local = load_from(&path, 44100, 2, || panic!("unexpected network request"));
        std::fs::remove_file(path).unwrap();
        assert_eq!(local[0].samples, clips[0].samples);
    }

    #[test]
    fn silence_and_invalid_containers() {
        let mut data = SILENCE.to_vec();
        let clips = parse(&data, 44100, 1).unwrap();
        assert_eq!(clips[0].start, 44);
        assert_eq!(clips[0].samples.len(), 441);
        assert!(clips[0].samples.iter().all(|v| v.abs() < 0.001));
        for len in 0..data.len() {
            assert!(parse(&data[..len], 48000, 2).is_none());
        }
        data[8] = 2;
        data.extend_from_within(10..);
        assert!(parse(&data, 48000, 2).is_none());
        data[6] = 2;
        assert!(parse(&data, 48000, 2).is_none());
    }
}
