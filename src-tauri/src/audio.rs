//! Microphone capture with cpal. The stream lives on its own thread (cpal
//! streams aren't Send on every platform); samples are downmixed to mono and
//! resampled to 16 kHz when recording stops.

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

pub const TARGET_RATE: u32 = 16_000;
/// Hard cap so a stuck key can't record forever (5 minutes).
const MAX_SECONDS: usize = 300;

pub struct Recorder {
    stop_tx: mpsc::Sender<()>,
    handle: JoinHandle<Result<(Vec<f32>, u32), String>>,
}

impl Recorder {
    pub fn start(device_name: Option<String>) -> Result<Recorder, String> {
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let handle = std::thread::Builder::new()
            .name("frost-mic".into())
            .spawn(move || record_thread(device_name, stop_rx, ready_tx))
            .map_err(|e| e.to_string())?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Recorder { stop_tx, handle }),
            Ok(Err(e)) => {
                let _ = handle.join();
                Err(e)
            }
            Err(_) => Err("Microphone thread stopped unexpectedly".into()),
        }
    }

    /// Stop and return 16 kHz mono samples.
    pub fn stop(self) -> Result<Vec<f32>, String> {
        let _ = self.stop_tx.send(());
        let (samples, rate) = self.handle.join().map_err(|_| "Microphone thread crashed".to_string())??;
        Ok(resample(&samples, rate))
    }
}

fn pick_device(host: &cpal::Host, name: Option<&str>) -> Option<cpal::Device> {
    if let Some(want) = name.map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty()) {
        if let Ok(devs) = host.input_devices() {
            for d in devs {
                if let Ok(n) = d.name() {
                    let n = n.to_lowercase();
                    if n == want || want.contains(&n) || n.contains(&want) {
                        return Some(d);
                    }
                }
            }
        }
    }
    host.default_input_device()
}

fn record_thread(
    device_name: Option<String>,
    stop_rx: mpsc::Receiver<()>,
    ready_tx: mpsc::Sender<Result<(), String>>,
) -> Result<(Vec<f32>, u32), String> {
    let host = cpal::default_host();
    let device = match pick_device(&host, device_name.as_deref()) {
        Some(d) => d,
        None => {
            let e = "No microphone found".to_string();
            let _ = ready_tx.send(Err(e.clone()));
            return Err(e);
        }
    };
    let config = match device.default_input_config() {
        Ok(c) => c,
        Err(e) => {
            let e = format!("Couldn't open the microphone: {e}");
            let _ = ready_tx.send(Err(e.clone()));
            return Err(e);
        }
    };
    let rate = config.sample_rate().0;
    let channels = config.channels() as usize;
    let max_len = rate as usize * MAX_SECONDS;
    let buf: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::with_capacity(rate as usize * 10)));
    let err_fn = |e| eprintln!("[frost] mic stream error: {e}");

    macro_rules! build {
        ($t:ty, $conv:expr) => {{
            let b = buf.clone();
            device.build_input_stream(
                &config.clone().into(),
                move |data: &[$t], _: &cpal::InputCallbackInfo| {
                    let mut v = b.lock().unwrap();
                    if v.len() >= max_len {
                        return;
                    }
                    for frame in data.chunks(channels.max(1)) {
                        let mut s = 0.0f32;
                        for x in frame {
                            s += $conv(*x);
                        }
                        v.push(s / frame.len() as f32);
                    }
                },
                err_fn,
                None,
            )
        }};
    }

    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => build!(f32, |x: f32| x),
        cpal::SampleFormat::I16 => build!(i16, |x: i16| x as f32 / 32768.0),
        cpal::SampleFormat::U16 => build!(u16, |x: u16| (x as f32 - 32768.0) / 32768.0),
        cpal::SampleFormat::I32 => build!(i32, |x: i32| x as f32 / 2147483648.0),
        cpal::SampleFormat::U8 => build!(u8, |x: u8| (x as f32 - 128.0) / 128.0),
        other => {
            let e = format!("Unsupported microphone format {other:?}");
            let _ = ready_tx.send(Err(e.clone()));
            return Err(e);
        }
    };
    let stream = match stream {
        Ok(s) => s,
        Err(e) => {
            let e = format!("Couldn't start the microphone: {e}");
            let _ = ready_tx.send(Err(e.clone()));
            return Err(e);
        }
    };
    if let Err(e) = stream.play() {
        let e = format!("Couldn't start the microphone: {e}");
        let _ = ready_tx.send(Err(e.clone()));
        return Err(e);
    }
    let _ = ready_tx.send(Ok(()));
    let _ = stop_rx.recv();
    drop(stream);
    let samples = std::mem::take(&mut *buf.lock().unwrap());
    Ok((samples, rate))
}

/// Resample mono audio to 16 kHz with sherpa-onnx's linear resampler
/// (it low-pass filters first, so it is fine for speech).
pub fn resample(samples: &[f32], rate: u32) -> Vec<f32> {
    if rate == TARGET_RATE || samples.is_empty() {
        return samples.to_vec();
    }
    match sherpa_onnx::LinearResampler::create(rate as i32, TARGET_RATE as i32) {
        Some(r) => r.resample(samples, true),
        None => samples.to_vec(),
    }
}
