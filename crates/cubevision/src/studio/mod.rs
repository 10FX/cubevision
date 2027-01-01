//! Dataset Studio. The instruction, the camera observations and the reviewed
//! transcript are independent. Never turn a failed prompt into ground truth.
mod align;
mod capture;
mod course;
mod dataset;
pub use course::ContextInfo;
mod picks;
mod ui;
use crate::label::state_text;
use anyhow::{Context, Result, bail, ensure};
use cube_core::{Cube, ORIENTATIONS};
use cube_decode::State;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
pub use ui::Studio;

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize, clap::ValueEnum)]
pub enum Mode {
    Calibration,
    Static,
    Single,
    Burst,
    Oll,
    Pll,
    F2l,
    Tempo,
    Free,
    Errors,
    Negative,
    Import,
}

impl Mode {
    fn open(self) -> bool {
        matches!(self, Self::Import | Self::Free)
    }
    fn quiet(self) -> bool {
        matches!(self, Self::Calibration | Self::Static | Self::Negative)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Plan {
    pub mode: Mode,
    pub scramble: String,
    pub expected: String,
    pub note: String,
    pub pace: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guided: Option<ContextInfo>,
}
impl Plan {
    pub fn validate(&self) -> Result<()> {
        for s in [&self.scramble, &self.expected] {
            ensure!(s.split_whitespace().count() <= 256, "At most 256 moves per take");
            if !s.trim().is_empty() {
                crate::colours::scramble(s)?;
            }
        }
        if self.mode.open() && self.expected.trim().is_empty() {
            ensure!(!self.scramble.trim().is_empty(), "Enter the scramble or a known sequence");
        } else if self.mode.quiet() {
            ensure!(self.expected.trim().is_empty(), "This mode expects no layer turns");
        } else {
            ensure!(!self.expected.trim().is_empty(), "Enter the requested moves");
        }
        Ok(())
    }
}

/// Normalize by centre colours: a whole-cube rotation does not change the stickers' state.
fn canonical(cube: &Cube) -> State {
    centred(cube).colors()
}
fn centred(cube: &Cube) -> Cube {
    for rot in ORIENTATIONS {
        let c = cube.apply(rot);
        if (0..6).all(|f| c.color(f, 1, 1) == f as u8) {
            return c;
        }
    }
    cube.clone()
}
fn states<'a>(scramble: &str, moves: impl Iterator<Item = &'a str>) -> Vec<State> {
    let mut c = Cube::solved().apply(scramble);
    let mut s = vec![canonical(&c)];
    for m in moves {
        c = c.apply(m);
        s.push(canonical(&c));
    }
    s
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Pick {
    #[default]
    Default,
    Keep,
    Skip,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
struct Sample {
    #[serde(default)]
    pick: Pick,
    ms: u64,
    image: Option<String>,
    bbox: Option<[f64; 4]>,
    // Face centre and nine colours in camera reading order. 6 = unknown or hidden.
    faces: Vec<(u8, [u8; 9])>,
    #[serde(default)]
    ordered: bool,
    turning: Option<f64>,
    orientation: Option<[f64; 9]>,
    motion: Option<f64>,
    light: Option<u8>,
    sharpness: Option<f32>,
}
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq)]
enum Status {
    Candidate,
    Review,
    Confirmed,
    Ignored,
}
#[derive(Serialize, Deserialize, Clone, Debug)]
struct Mark {
    token: String,
    start_ms: u64,
    end_ms: u64,
    status: Status,
    evidence: String,
    alternative: Option<String>,
}
#[derive(Serialize, Deserialize, Debug)]
struct Take {
    version: u8,
    plan: Plan,
    source: String,
    reader: String,
    device: String,
    resolution: [usize; 2],
    mirrored: bool,
    dropped: u64,
    warnings: Vec<String>,
    frames: Vec<Sample>,
    marks: Vec<Mark>,
    // Only read this flag when importing sessions made by the first beta.
    #[serde(default, skip_serializing)]
    quiet_confirmed: bool,
}
impl Take {
    fn validate(&self) -> Result<()> {
        ensure!(self.version == 2, "Unknown studio format");
        self.plan.validate()?;
        ensure!(!self.frames.is_empty(), "No frames in this recording");
        ensure!(self.frames.windows(2).all(|p| p[0].ms <= p[1].ms), "Frame timestamps out of order");
        for (i, f) in self.frames.iter().enumerate() {
            ensure!(f.faces.iter().all(|(c, cs)| *c < 6 && cs.iter().all(|x| *x <= 6)), "Unknown sticker");
            if let Some(path) = &f.image {
                ensure!(path == &format!("images/{i:06}.jpg"), "Invalid crop path");
            }
        }
        ensure!(!self.plan.mode.quiet() || self.marks.is_empty(), "Unexpected moves in a no-turn take");
        ensure!(self.marks.len() <= 1024, "Too many segments for one take");
        let mut last = 0;
        for m in &self.marks {
            ensure!(cube_core::parse_move(&m.token).is_some(), "Invalid move {}", m.token);
            ensure!(last <= m.start_ms && m.start_ms <= m.end_ms && m.end_ms <= self.duration(), "Check move timing near {}", m.token);
            last = m.end_ms;
        }
        Ok(())
    }
    fn duration(&self) -> u64 {
        self.frames.last().map_or(0, |f| f.ms)
    }
    fn save(&self, dir: &Path) -> Result<()> {
        self.validate()?;
        let tmp = dir.join("session.json.tmp");
        fs::write(&tmp, serde_json::to_vec(self)?)?;
        fs::rename(tmp, dir.join("session.json"))?;
        Ok(())
    }
    fn load(dir: &Path) -> Result<Self> {
        let mut s: Self = serde_json::from_reader(BufReader::new(fs::File::open(dir.join("session.json"))?))?;
        if s.version == 1 {
            if s.quiet_confirmed && s.plan.mode.quiet() {
                for f in &mut s.frames {
                    if f.image.is_some() {
                        f.pick = Pick::Keep;
                    }
                }
            }
            s.version = 2;
            s.quiet_confirmed = false;
        }
        s.validate()?;
        Ok(s)
    }
    fn export(&self, dir: &Path) -> Result<PathBuf> {
        self.validate()?;
        dataset::publish(self, dir)
    }
    fn write_labels(&self, dir: &Path, staging: &Path) -> Result<()> {
        let confirmed = self.marks.iter().filter(|m| m.status != Status::Ignored).collect::<Vec<_>>();
        if !self.plan.mode.quiet() {
            ensure!(
                !confirmed.is_empty() && confirmed.iter().all(|m| m.status == Status::Confirmed) && confirmed.len() == self.marks.len(),
                "Confirm all segments first. Remove incorrect prompts or correct them. Ignored gaps block export."
            );
        }
        let included = self.frames.iter().filter(|f| f.included(self.plan.mode));
        let kept = included.clone().count();
        ensure!(kept > 0, "Keep at least one usable frame before exporting.");
        let s = states(&self.plan.scramble, confirmed.iter().map(|m| m.token.as_str()));
        ensure!(confirmed.iter().all(|m| m.end_ms > m.start_ms), "Give every turn a non-empty time window before export.");
        for f in included {
            if let Some(path) = &f.image {
                ensure!(dir.join(path).is_file(), "Missing crop {path}");
                fs::copy(dir.join(path), staging.join(path)).with_context(|| format!("Cannot copy {path}"))?;
            }
        }
        let mut out = fs::File::create(staging.join("reviewed.jsonl"))?;
        writeln!(
            out,
            "{}",
            json!({"type":"take","schema":"cubevision.temporal.v1","plan":self.plan,"source":self.source,
            "reader":self.reader,"device":self.device,"resolution":self.resolution,"mirrored":self.mirrored,"warnings":self.warnings,
            "prompt_edits":align::differences(&self.plan.expected,&self.marks),
            "ends_solved":s.last()==Some(&Cube::solved().colors()),
            "selection":"explicit","total_frames":self.frames.len(),"included_frames":kept,
            "review":"user","time_unit":"ms","moves":self.marks,"dropped":self.dropped})
        )?;
        for (index, f) in self.frames.iter().enumerate().filter(|(_, f)| f.included(self.plan.mode)) {
            let i = confirmed.partition_point(|m| m.end_ms <= f.ms);
            let active = confirmed.get(i).filter(|m| m.start_ms <= f.ms);
            let state =
                if f.image.is_some() && active.is_none() && self.plan.mode != Mode::Negative { Some(state_text(&s[i])) } else { None };
            writeln!(
                out,
                "{}",
                json!({"type":"frame","frame_index":index,"ms":f.ms,"image":f.image,"state":state,"move_index":active.map(|_|i),
                "before":active.map(|_|state_text(&s[i])),"after":active.map(|_|state_text(&s[i+1])),
                "observations":f})
            )?;
        }
        out.sync_all()?;
        Ok(())
    }
}

/// Recover only checked, non-discarded sequences from the original Label log.
/// The old log has agreement scores but no sticker probabilities. Never infer
/// another move from these two scores or treat a Space press as a turn time.
pub fn audit_label(file: &Path) -> Result<Value> {
    use std::collections::{BTreeMap, BTreeSet};
    let mut valid = BTreeSet::new();
    let mut discarded = BTreeSet::new();
    let mut groups = BTreeMap::<(u64, u64, u64), Vec<Value>>::new();
    for line in BufReader::new(fs::File::open(file)?).lines() {
        let r: Value = serde_json::from_str(&line?)?;
        match r["type"].as_str() {
            Some("sequence") if r["ok"] == true => {
                valid.insert(r["index"].as_u64().context("missing index")?);
            }
            Some("discard") => {
                for x in r["segments"].as_array().context("missing segments")? {
                    discarded.insert(x.as_u64().context("bad segment")?);
                }
            }
            Some("frame") if r["phase"] == "move" => groups
                .entry((
                    r["sequence"].as_u64().context("sequence")?,
                    r["step"].as_u64().context("step")?,
                    r["segment"].as_u64().context("segment")?,
                ))
                .or_default()
                .push(r),
            _ => {}
        }
    }
    let mut rows = vec![];
    for ((seq, step, segment), g) in groups {
        if !valid.contains(&seq) || discarded.contains(&segment) {
            continue;
        }
        let mut detector = align::Gate::default();
        for f in &g {
            let r = &f["read"];
            detector.push(
                (f["t"].as_f64().context("time")? * 1000.).round() as u64,
                r["fit"].as_f64(),
                r["fit_after"].as_f64(),
                r["turning"].as_f64(),
            );
        }
        rows.push(json!({"sequence":seq,"step":step,"segment":segment,"prompt":g[0]["move"],"window_ms":detector.window(),
            "status":if detector.window().is_some(){"candidate"}else{"review"}}));
    }
    if rows.is_empty() {
        bail!("No completed guided sequence found")
    }
    Ok(json!({"candidates":rows.iter().filter(|r|r["status"]=="candidate").count(),"total":rows.len(),"segments":rows}))
}

/// Process a complete video without opening a window. No camera, no writes to the input.
pub fn import(plan: Plan, video: PathBuf, models: PathBuf, device: Option<cube_infer::device::Device>, out: PathBuf) -> Result<Value> {
    let take = capture::Capture { plan, source: crate::live::Source::Video(video), models, device, out }.run(Default::default())?;
    Ok(json!({"frames":take.frames.len(),"segments":take.marks.len(),"warnings":take.warnings,
        "candidates":take.marks.iter().filter(|m|m.status==Status::Candidate).count()}))
}

#[cfg(test)]
mod tests;
