use super::*;
use crate::{
    label_window::{SIZE, save_jpeg},
    live::{Frames, Source, preview},
    read::FrameLoop,
};
use cube_capture::{VideoOptions, VideoReader};
use cube_decode::{
    FrameReadings, Motion,
    pipeline::{AnalyzeOptions, analyze_readings},
    state::MOVES,
};
use cube_infer::{Frame, device::Device, geometry::square_crop, models::Models};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

#[derive(Default)]
pub(super) struct Progress {
    pub preview: Option<(Vec<u8>, usize, usize)>,
    pub status: String,
    pub ms: u64,
    pub count: usize,
    pub read: usize,
    pub dropped: u64,
    pub prompt: usize,
    pub warning: String,
}
#[derive(Default)]
pub(super) struct Controls {
    pub view: Mutex<Progress>,
    pub stop: AtomicBool,
    pub cancel: AtomicBool,
    pub skip: AtomicBool,
}

fn sample(r: &FrameReadings) -> Sample {
    Sample {
        ms: r.t.round() as u64,
        ordered: r.faces.len() > 1 && r.faces.iter().all(|face| face.rotation.is_some()),
        faces: r
            .faces
            .iter()
            .map(|f| (f.center, f.stickers.map(|p| p.map_or(6, |a| (0..6).max_by(|&i, &j| a[i].total_cmp(&a[j])).unwrap() as u8))))
            .collect(),
        turning: r.turning,
        orientation: r.orientation,
        motion: if let Motion::Change(m) = r.motion { Some(m) } else { None },
        ..Sample::default()
    }
}
fn quality(crop: &[u8]) -> (u8, f32) {
    let mut sum = 0u32;
    let mut delta = 0u32;
    for (i, p) in crop.chunks_exact(4).enumerate() {
        sum += (p[0] as u32 + 2 * p[1] as u32 + p[2] as u32) / 4;
        if i % SIZE > 0 {
            delta += p[1].abs_diff(crop[4 * i - 3]) as u32;
        }
    }
    ((sum / (SIZE * SIZE) as u32) as u8, delta as f32 / (SIZE * SIZE) as f32)
}
fn decode(take: &mut Take, read: &[FrameReadings]) {
    if take.plan.mode.quiet() {
        let s = states(&take.plan.scramble, std::iter::empty())[0];
        let bad = take.frames.iter().filter(|f| f.fit(&s).is_some_and(|x| x < 0.7)).count();
        if bad > 2 {
            take.warnings.push(format!("{bad} frames disagree with the fixed state. Verify before accepting."));
        }
    } else if !take.plan.expected.trim().is_empty() {
        take.marks = align::guided(&take.frames, &take.plan.scramble, &take.plan.expected);
    } else if let Some(result) = analyze_readings(read, &take.plan.scramble, &AnalyzeOptions::default()) {
        if crate::json::mismatch(&result) {
            take.warnings.push("Start mismatch. Check scramble and holding colours.".into());
        }
        if !result.solved || !result.gaps.is_empty() {
            take.warnings.push("Incomplete reconstruction. Check gaps and final state.".into());
        }
        // The free decoder and constrained alignment must agree on time. Neither
        // is ground truth; bulk review remains an explicit human action.
        let transcript = result.timed.iter().map(|m| m.token.as_str()).collect::<Vec<_>>().join(" ");
        let aligned = if result.solved && result.gaps.is_empty() && result.timed.len() <= 256 {
            align::guided(&take.frames, &take.plan.scramble, &transcript)
        } else {
            vec![]
        };
        let mut last = 0;
        for (i, m) in result.timed.into_iter().enumerate() {
            let end = (m.t.round() as u64).clamp(last, take.duration());
            let start = read
                .iter()
                .rev()
                .skip_while(|r| r.t > m.t)
                .skip(1)
                .find(|r| !r.faces.is_empty())
                .map_or(last, |r| r.t.round() as u64)
                .clamp(last, end);
            let support = aligned.get(i).filter(|a| a.status == Status::Candidate && a.end_ms.abs_diff(end) <= 100 && end > start);
            take.marks.push(Mark {
                start_ms: start,
                end_ms: end,
                token: m.token,
                status: if support.is_some() { Status::Candidate } else { Status::Review },
                evidence: if support.is_some() { "Decoder and alignment agree" } else { "Video decoder estimate" }.into(),
                alternative: None,
            });
            last = end;
        }
    }
    if !take.plan.mode.quiet() && take.marks.is_empty() {
        take.warnings.push("No reliable moves found. Add moves manually or repeat the take.".into());
    }
}

pub(super) struct Capture {
    pub plan: Plan,
    pub source: Source,
    pub models: PathBuf,
    pub device: Option<Device>,
    pub out: PathBuf,
}
impl Capture {
    pub fn run(self, ctrl: Arc<Controls>) -> Result<Take> {
        self.plan.validate()?;
        ctrl.view.lock().unwrap().status = "Loading reader".into();
        let models = Models::load(&self.models, self.device)?;
        let device = models.device.name().to_owned();
        let reader = fs::read(self.models.join("cube-reader.json"))
            .map(|bytes| {
                use sha2::{Digest, Sha256};
                format!("{:x}", Sha256::digest(bytes))
            })
            .unwrap_or_default();
        ctrl.view.lock().unwrap().status = "Opening source".into();
        let (mut video, mut camera, source) = match &self.source {
            Source::Camera(_) => {
                let (c, name) = Frames::open(&self.source)?;
                (None, Some(c), name)
            }
            Source::Video(p) => (
                Some(VideoReader::open(p, &VideoOptions::default())?),
                None,
                p.file_name().unwrap_or_default().to_string_lossy().to_string(),
            ),
        };
        fs::create_dir_all(&self.out)?;
        ensure!(!self.out.join("session.json").exists(), "This folder already contains a session");
        fs::create_dir(self.out.join("images")).context("Folder already used. Pick a new session folder.")?;
        let mut pipe = FrameLoop::new(models.detector, models.reader, &self.plan.scramble, Some(""), 1);
        let mut samples = vec![];
        let mut resolution = [0; 2];
        let mut first = None;
        let mut step = 0;
        let mut gate = align::Gate::default();
        let seq = states(&self.plan.scramble, self.plan.expected.split_whitespace());
        let mut wrong = None;
        let mut consecutive = 0;
        let mut warning = String::new();
        let mut dropped = 0;
        let mut warnings = Vec::new();
        if let Some(reason) = models.fallback {
            warnings.push(reason);
        }
        let mut flagged = Vec::new();
        let mut complete = None;
        while !ctrl.stop.load(Ordering::Relaxed) && !ctrl.cancel.load(Ordering::Relaxed) {
            let mut image = if let Some(v) = video.as_mut() {
                let Some(img) = v.next_image()? else { break };
                img
            } else {
                let c = camera.as_mut().unwrap();
                let Some(img) = c.next()? else { continue };
                dropped = c.dropped();
                img
            };
            image.t = (image.t - *first.get_or_insert(image.t)).max(0.);
            let ms = image.t.round() as u64;
            resolution = [image.width, image.height];
            let seen = pipe.push(&image)?;
            let mut f = sample(pipe.frames().last().unwrap());
            if let Some(b) = seen.boxed {
                let crop = square_crop(&Frame { data: &image.data, width: image.width, height: image.height }, &b, SIZE);
                let path = format!("images/{:06}.jpg", samples.len());
                save_jpeg(&self.out.join(&path), &crop, SIZE)?;
                let (light, sharpness) = quality(&crop);
                f.light = Some(light);
                f.sharpness = Some(sharpness);
                f.bbox = Some([b.x, b.y, b.w, b.h]);
                f.image = Some(path);
            }
            if camera.is_some() && self.plan.mode == Mode::Single && step + 1 < seq.len() {
                let (a, b) = (&seq[step], &seq[step + 1]);
                let (x, y) = f.scores(a, b);
                let alt = f.alternative(a, b);
                gate.push(ms, x, y, f.turning.filter(|_| alt.is_none()));
                consecutive = if alt == wrong { consecutive + 1 } else { 1 };
                wrong = alt;
                if let Some(k) = wrong
                    && consecutive >= 3
                {
                    warning = format!("Looks like {}. Undo it or flag this turn.", MOVES[k]);
                }
                if x.is_some_and(|v| v > 0.9) {
                    warning.clear();
                }
                let skip = ctrl.skip.swap(false, Ordering::Relaxed);
                if gate.window().is_some() || skip {
                    if skip {
                        flagged.push(step);
                        warnings.push(format!("Manual advance at turn {}", step + 1));
                    }
                    step += 1;
                    gate = align::Gate::default();
                    warning.clear();
                    if step + 1 == seq.len() {
                        complete = Some(ms);
                    }
                }
            }
            let mut p = ctrl.view.lock().unwrap();
            p.count += 1;
            p.ms = ms;
            p.dropped = dropped;
            p.prompt = step;
            if !f.faces.is_empty() {
                p.read += 1;
            }
            p.warning = if f.image.is_none() {
                "Cube outside the frame".into()
            } else if f.light.unwrap_or(100) < 45 {
                "Low light".into()
            } else {
                warning.clone()
            };
            p.status = if camera.is_some() { "Recording" } else { "Reading video" }.into();
            if p.preview.is_none() {
                p.preview = Some(preview(&image, camera.is_some()));
            }
            drop(p);
            samples.push(f);
            if complete.is_some_and(|t| ms > t + 650)
                || (camera.is_some() && self.plan.guided.is_some() && self.plan.mode == Mode::Static && ms >= 10_000)
            {
                break;
            }
        }
        ensure!(!ctrl.cancel.load(Ordering::Relaxed), "Cancelled");
        ensure!(!samples.is_empty(), "No frames captured");
        ctrl.view.lock().unwrap().status = "Aligning moves".into();
        drop(camera);
        drop(video);
        let read = pipe.finish();
        // Mirror detection may have replaced some of the first observations.
        for (f, r) in samples.iter_mut().zip(&read.frames) {
            let obs = sample(r);
            f.faces = obs.faces;
            f.ordered = obs.ordered;
            f.orientation = obs.orientation;
            f.turning = obs.turning;
        }
        if read.found == 0 {
            warnings.push("No cube detected. No crops saved.".into());
        }
        let mut take = Take {
            version: 2,
            plan: self.plan,
            source,
            reader,
            device,
            resolution,
            mirrored: read.mirrored,
            dropped,
            warnings,
            frames: samples,
            marks: vec![],
            quiet_confirmed: false,
        };
        decode(&mut take, &read.frames);
        for i in flagged {
            if let Some(m) = take.marks.get_mut(i) {
                m.status = Status::Review;
                m.evidence = "Flagged during capture".into();
            }
        }
        take.save(&self.out)?;
        Ok(take)
    }
}
