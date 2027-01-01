//! Dataset Studio runs inference on a worker; the UI only consumes the latest preview.
mod guided;
mod strip;
use super::capture::{Capture, Controls};
use super::*;
use crate::{
    live::Source,
    theme as t,
    window::{Next, Screen},
};
use cube_capture::CameraRequest;
use cube_infer::device::Device;
use cube_view::CubeView;
use eframe::egui::{self, RichText, Ui};
use std::sync::{Arc, atomic::Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MODES: [(Mode, &str, &str); 12] = [
    (Mode::Calibration, "Calibration", "Show all six centres. Tilt the cube, then vary light and distance. Keep the layers fixed."),
    (Mode::Static, "Still cube", "Show the same known state from different angles. Enter the scramble if needed."),
    (
        Mode::Single,
        "Single turns",
        "Follow one prompt at a time. Hold each state steady. Three clear reads on each side advance the prompt.",
    ),
    (Mode::Burst, "Bursts", "Perform the entire sequence without stopping. Hold still briefly before and after."),
    (Mode::Oll, "OLL", "Start solved. Apply the setup below, then record the algorithm in one continuous take."),
    (Mode::Pll, "PLL", "Set up the case from solved, then perform your own PLL at normal speed."),
    (Mode::F2l, "F2L", "Prepare the pair with the inverse algorithm. Edit the moves to match your own insert."),
    (Mode::Tempo, "Speed ladder", "Repeat one sequence at different speeds. Keep the setup identical for all takes."),
    (Mode::Free, "Free solve", "Apply your scramble with white on top, green in front. Solve normally. Stop once solved."),
    (
        Mode::Errors,
        "Deliberate errors",
        "Perform a variant of the prompt. After capture, correct the transcript to what actually happened.",
    ),
    (Mode::Negative, "No turn", "Regrip, inspect, hide or move the cube without a layer turn. Missed detections have no saved image."),
    (
        Mode::Import,
        "Import video",
        "Choose a clip and provide its scramble. A known transcript enables guided alignment instead of free decoding.",
    ),
];
fn name(mode: Mode) -> &'static str {
    MODES.iter().find(|r| r.0 == mode).unwrap().1
}
fn stamp() -> u128 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis()
}
fn directory() -> PathBuf {
    PathBuf::from("cubevision-studio")
}

pub struct Studio {
    models: PathBuf,
    device: Option<Device>,
    camera: CameraRequest,
    plan: Plan,
    course: course::Course,
    course_load_error: Option<String>,
    guided_menu: bool,
    step: Option<usize>,
    review_later: bool,
    previous_step: Option<(usize, usize)>,
    case: usize,
    video: String,
    folder: String,
    dir: PathBuf,
    using_video: bool,
    ctrl: Arc<Controls>,
    worker: Option<JoinHandle<Result<Take>>>,
    take: Option<Take>,
    texture: Option<egui::TextureHandle>,
    frame_index: Option<usize>,
    strip: strip::Strip,
    cube: CubeView,
    selected: usize,
    edit: String,
    cursor: u64,
    playing: Option<Instant>,
    speed: f32,
    notice: String,
    error: String,
    recent: Vec<PathBuf>,
    audit: Option<Value>,
    dirty: bool,
}
impl Studio {
    pub fn new(models: PathBuf, device: Option<Device>, camera: CameraRequest, dir: Option<PathBuf>) -> Self {
        let (course, course_load_error) = match course::Course::load(&directory()) {
            Ok(c) => (c, None),
            Err(e) => (course::Course::default(), Some(format!("Cannot load course.json. {e:#}"))),
        };
        let mut s = Self {
            models,
            device,
            camera,
            plan: Plan {
                mode: Mode::Single,
                scramble: String::new(),
                expected: String::new(),
                note: String::new(),
                guided: None,
                pace: String::new(),
            },
            course,
            course_load_error,
            guided_menu: false,
            step: None,
            review_later: true,
            previous_step: None,
            case: 0,
            video: String::new(),
            folder: String::new(),
            dir: PathBuf::new(),
            using_video: false,
            ctrl: Arc::default(),
            worker: None,
            take: None,
            texture: None,
            frame_index: None,
            strip: strip::Strip::default(),
            cube: CubeView::new(Cube::solved()),
            selected: 0,
            edit: String::new(),
            cursor: 0,
            playing: None,
            speed: 0.5,
            notice: String::new(),
            error: String::new(),
            recent: vec![],
            audit: None,
            dirty: false,
        };
        s.configure(Mode::Single);
        s.guided_menu = dir.is_none();
        s.refresh();
        if let Some(p) = dir {
            s.open(p);
        }
        s
    }
    fn refresh(&mut self) {
        self.recent = fs::read_dir(directory())
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.join("session.json").exists())
            .collect();
        self.recent.sort();
        self.recent.reverse();
    }
    fn configure(&mut self, m: Mode) {
        self.guided_menu = false;
        self.step = None;
        if self.plan.guided.take().is_some() {
            self.plan.note.clear();
        }
        self.plan.mode = m;
        self.case = 0;
        self.using_video = m == Mode::Import;
        self.plan.scramble.clear();
        self.plan.pace.clear();
        self.plan.expected = match m {
            Mode::Single => "R U F D L B R2 U2 F2 D2 L2 B2 R' U' F' D' L' B'",
            Mode::Burst | Mode::Errors | Mode::Tempo => "R U R' U'",
            _ => "",
        }
        .into();
        if m == Mode::Tempo {
            self.plan.pace = "Slow".into();
        }
        self.choose_case(0);
        if m == Mode::Static {
            self.plan.scramble = course::random(stamp() as u64, 5);
        }
        self.audit = None;
        self.error.clear();
        self.notice.clear();
    }
    fn start(&mut self) -> Result<()> {
        self.plan.validate()?;
        let source = if self.using_video {
            let path = PathBuf::from(self.video.trim());
            ensure!(path.is_file(), "Choose a readable video");
            Source::Video(path)
        } else {
            Source::Camera(self.camera.clone())
        };
        self.dir = directory().join(format!("take-{}", stamp()));
        fs::create_dir_all(directory())?;
        fs::create_dir(&self.dir).context("Could not reserve a fresh take folder")?;
        let cap = Capture { plan: self.plan.clone(), source, models: self.models.clone(), device: self.device, out: self.dir.clone() };
        self.ctrl = Arc::default();
        let ctrl = self.ctrl.clone();
        self.error.clear();
        self.notice.clear();
        self.texture = None;
        self.audit = None;
        self.worker = Some(std::thread::spawn(move || cap.run(ctrl)));
        Ok(())
    }
    fn open(&mut self, mut path: PathBuf) {
        self.error.clear();
        self.notice.clear();
        self.audit = None;
        if path.ends_with("log.jsonl") {
            match audit_label(&path) {
                Ok(rows) => self.audit = Some(rows),
                Err(e) => self.error = format!("{e:#}"),
            }
            return;
        }
        if path.ends_with("session.json") {
            path.pop();
        }
        match Take::load(&path) {
            Ok(take) => {
                self.step = None;
                self.case = course::cases(take.plan.mode).iter().position(|c| c.variants.contains(&take.plan.expected)).unwrap_or(0);
                self.dir = path;
                self.plan = take.plan.clone();
                self.using_video = self.plan.mode == Mode::Import;
                self.review(take);
            }
            Err(e) => self.error = format!("Cannot open session: {e:#}"),
        }
    }
    fn review(&mut self, take: Take) {
        self.texture = None;
        self.cube.yaw = 0.;
        self.cube.pitch = 0.;
        self.frame_index = None;
        self.strip = strip::Strip::default();
        self.cursor = 0;
        self.playing = None;
        self.dirty = false;
        self.selected = 0;
        self.edit.clear();
        self.take = Some(take);
        self.select(0);
    }
    fn select(&mut self, i: usize) {
        self.playing = None;
        if let Some(m) = self.take.as_ref().and_then(|t| t.marks.get(i)) {
            self.selected = i;
            self.edit = m.token.clone();
            self.cursor = m.end_ms;
            self.strip.exact = None;
        }
    }
    fn save(&mut self) -> bool {
        if !self.dirty {
            return true;
        }
        if let Some(take) = &self.take
            && let Err(e) = take.save(&self.dir).and_then(|_| {
                if dataset::withdraw(&self.dir)?.is_some() {
                    self.notice = "Previous selection withdrawn. Export again after review.".into();
                }
                Ok(())
            })
        {
            self.error = format!("{e:#}");
            return false;
        }
        self.dirty = false;
        self.error.clear();
        true
    }
    fn setup(&mut self, ui: &mut Ui) {
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(206.);
                if t::primary(ui, true, "Guided session", t::LABEL).clicked() {
                    self.pause();
                }
                if ui.button("Review recordings").clicked() {
                    self.configure(Mode::Import);
                }
                ui.label(t::faint("CAPTURE MODE"));
                for (m, title, _) in MODES {
                    if ui.add_sized([204., 30.], egui::Button::selectable(!self.guided_menu && self.plan.mode == m, title)).clicked() {
                        self.configure(m);
                    }
                }
            });
            ui.add_space(16.);
            ui.vertical(|ui| {
                ui.set_width(ui.available_width().min(900.));
                if self.guided_menu {
                    t::card(ui, Some(t::LABEL), |ui| {
                        ui.set_width(ui.available_width());
                        self.guided_menu(ui);
                    });
                    return;
                }
                t::card(ui, Some(t::LABEL), |ui| {
                    ui.set_width(ui.available_width());
                    if self.progress(ui) {
                        return;
                    }
                    ui.label(t::strong(name(self.plan.mode), 26.));
                    ui.label(t::muted(MODES.iter().find(|m| m.0 == self.plan.mode).unwrap().2));
                    ui.add_space(6.);
                    self.variants(ui);
                    if self.plan.mode == Mode::Static {
                        ui.horizontal_wrapped(|ui| {
                            if ui.button("New 5-move setup").clicked() {
                                self.plan.scramble = course::random(stamp() as u64, 5);
                            }
                            if ui.button("Use solved cube").clicked() {
                                self.plan.scramble.clear();
                            }
                            if self.step.is_some() {
                                ui.label(t::muted("Camera stops after 10 s"));
                            }
                        });
                    }
                    if self.plan.mode == Mode::Tempo {
                        ui.horizontal(|ui| {
                            for pace in ["Slow", "Normal", "Fast", "Max"] {
                                ui.selectable_value(&mut self.plan.pace, pace.to_owned(), pace);
                            }
                        });
                    }
                    if !self.plan.mode.quiet() {
                        ui.horizontal(|ui| {
                            ui.label("Expected moves");
                            if matches!(self.plan.mode, Mode::Burst | Mode::Single) && ui.button("Shuffle").clicked() {
                                let n = self.plan.expected.split_whitespace().count().clamp(2, 32);
                                self.plan.expected = crate::label::plan(stamp() as u64, n)[..n]
                                    .iter()
                                    .map(|&m| cube_decode::state::MOVES[m])
                                    .collect::<Vec<_>>()
                                    .join(" ");
                            }
                            if !self.plan.expected.is_empty() && ui.button("Use inverse setup").clicked() {
                                self.plan.scramble = cube_core::invert_alg(&self.plan.expected);
                            }
                        });
                        if ui.add(t::field(&mut self.plan.expected, "Leave empty to reconstruct a free solve")).changed()
                            && !course::cases(self.plan.mode).is_empty()
                            && crate::colours::scramble(&self.plan.expected).is_ok()
                        {
                            self.plan.scramble = cube_core::invert_alg(&self.plan.expected);
                            if let Some(info) = &mut self.plan.guided {
                                info.case = None;
                            }
                        }
                    }
                    if self.step.is_some() && self.plan.mode == Mode::Free && ui.button("New scramble").clicked() {
                        self.plan.scramble = course::random(stamp() as u64, 20);
                    }
                    ui.label("Setup from solved   ·   white on top, green in front");
                    ui.add(t::field(&mut self.plan.scramble, "Already solved"));
                    ui.add(t::field(&mut self.plan.note, "Session notes • lighting, cube, grip"));
                    ui.horizontal(|ui| {
                        if self.plan.mode != Mode::Import {
                            ui.selectable_value(&mut self.using_video, false, "Camera");
                        }
                        ui.selectable_value(&mut self.using_video, true, "Video file");
                        #[cfg(windows)]
                        if self.using_video
                            && ui.button("Browse").clicked()
                            && let Some(p) = rfd::FileDialog::new().add_filter("Video", &["mp4", "mkv", "webm", "mov", "avi"]).pick_file()
                        {
                            self.video = p.display().to_string();
                        }
                    });
                    if self.using_video {
                        ui.add(t::field(&mut self.video, "Drop the video here or paste its path"));
                    }
                    let ready = self.plan.validate();
                    if let Err(e) = &ready {
                        ui.colored_label(t::WARNING, e.to_string());
                    }
                    ui.horizontal_wrapped(|ui| {
                        if t::primary(ui, ready.is_ok(), if self.using_video { "Analyse clip" } else { "Start recording" }, t::LABEL)
                            .clicked()
                            && let Err(e) = self.start()
                        {
                            self.error = e.to_string();
                        }
                        ui.label(t::faint("Local only • 256 px crops and model observations"));
                    });
                });
                if self.step.is_some() {
                    return;
                }
                ui.add_space(10.);
                t::card(ui, None, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(t::title("Review a session"));
                    ui.horizontal(|ui| {
                        if ui.button("Open").clicked() {
                            self.open(self.folder.trim().into());
                        }
                        #[cfg(windows)]
                        if ui.button("Browse").clicked()
                            && let Some(p) = rfd::FileDialog::new().add_filter("Studio or Label", &["json", "jsonl"]).pick_file()
                        {
                            self.open(p);
                        }
                        ui.add(t::field(&mut self.folder, "session.json or a classic log.jsonl"));
                    });
                    if let Some(rows) = &self.audit {
                        ui.label(format!("{} / {} transitions with before and after evidence", rows["candidates"], rows["total"]));
                        for r in rows["segments"].as_array().unwrap().iter().filter(|r| r["status"] == "review") {
                            ui.colored_label(
                                t::WARNING,
                                format!("Check sequence {} • step {} • {}", r["sequence"], r["step"].as_u64().unwrap() + 1, r["prompt"]),
                            );
                        }
                    }
                    for p in self.recent.clone().into_iter().take(12) {
                        if ui.link(p.display().to_string()).clicked() {
                            self.open(p);
                        }
                    }
                });
            });
        });
    }
    fn recording(&mut self, ui: &mut Ui) {
        let mut p = self.ctrl.view.lock().unwrap();
        ui.horizontal_wrapped(|ui| {
            ui.label(t::title(&p.status));
            ui.label(format!("{:.2} s    {} frames    {} readable    {} dropped", p.ms as f64 / 1000., p.count, p.read, p.dropped));
            if !self.using_video && t::primary(ui, p.count > 0, "Finish take", t::LABEL).clicked() {
                self.ctrl.stop.store(true, Ordering::Relaxed);
            }
            if ui.button("Cancel & retry").on_hover_text("Discard this recording and return to the same setup. Esc also cancels.").clicked()
            {
                self.ctrl.cancel.store(true, Ordering::Relaxed);
            }
        });
        if !p.warning.is_empty() {
            ui.colored_label(t::WARNING, &p.warning);
        }
        if let Some((raw, w, h)) = p.preview.take() {
            update_texture(ui, &mut self.texture, egui::ColorImage::from_rgba_unmultiplied([w, h], &raw));
        }
        if let Some(info) = &self.plan.guided {
            ui.label(t::strong(
                format!("{}    •    {}    •    {}    •    {}", info.place, info.cube, name(self.plan.mode), self.plan.pace),
                17.,
            ));
            if !self.plan.note.is_empty() {
                ui.label(&self.plan.note);
            }
            if self.plan.mode == Mode::Static && !self.using_video {
                ui.add(egui::ProgressBar::new((p.ms as f32 / 10000.).min(1.)));
            }
        }
        let moves: Vec<_> = self.plan.expected.split_whitespace().collect();
        if self.plan.mode == Mode::Single && !self.using_video {
            ui.horizontal(|ui| {
                if let Some(m) = moves.get(p.prompt) {
                    ui.label(t::strong(*m, 46.).color(t::face_colour(m)));
                    ui.label(format!("{} / {}  •  Hold still after the turn", p.prompt + 1, moves.len()));
                    if ui.button("Flag & advance").clicked() {
                        self.ctrl.skip.store(true, Ordering::Relaxed);
                    }
                } else {
                    ui.label("Finishing…");
                }
            });
        }
        ui.horizontal_wrapped(|ui| {
            for (i, m) in moves.iter().enumerate() {
                t::chip(ui, m, if i == p.prompt && self.plan.mode == Mode::Single { t::Chip::Now } else { t::Chip::Ahead });
            }
        });
        if let Some(tx) = &self.texture {
            let size = tx.size_vec2();
            let factor = (ui.available_width() / size.x).min(390. / size.y);
            ui.image(egui::load::SizedTexture::new(tx, size * factor));
        }
    }

    fn editor(&mut self, ui: &mut Ui) {
        let take = self.take.as_mut().unwrap();
        let duration = take.duration();
        let count = take.frames.len();
        let usable = take.frames.iter().filter(|s| !s.faces.is_empty()).count();
        let confirmed = take.marks.iter().filter(|m| m.status == Status::Confirmed).count();
        let still = take.plan.mode.quiet();
        ui.horizontal_wrapped(|ui| {
            ui.label(t::title(name(take.plan.mode)));
            ui.label(t::muted(format!(
                "{}  •  {} × {}   •   {} readable / {}   •   {:.1} fps   •   {} dropped",
                take.device,
                take.resolution[0],
                take.resolution[1],
                usable,
                count,
                1000. * count.saturating_sub(1) as f64 / duration.max(1) as f64,
                take.dropped
            )));
            if !still {
                ui.label(t::strong(format!("{confirmed}/{} confirmed", take.marks.len()), 16.));
            }
        });
        for w in &take.warnings {
            ui.colored_label(t::WARNING, w);
        }
        if !still && take.plan.expected.trim().is_empty() {
            let mut end = Cube::solved().apply(&take.plan.scramble);
            for m in take.marks.iter().filter(|m| m.status != Status::Ignored) {
                end = end.apply(&m.token);
            }
            if canonical(&end) != Cube::solved().colors() {
                ui.colored_label(t::WARNING, "Transcript ends unsolved. Check the scramble and any missed turns.");
            }
        } else if !still {
            let edits = align::differences(&take.plan.expected, &take.marks);
            if !edits.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    ui.label(t::muted("Changes from prompt"));
                    for e in edits {
                        let from = e["expected"].as_str().unwrap_or("–");
                        let to = e["actual"].as_str().unwrap_or("–");
                        ui.colored_label(t::WARNING, format!("{from} → {to}"));
                    }
                });
            }
        }
        if let Some(last) = self.playing {
            let passed = (last.elapsed().as_secs_f32() * 1000. * self.speed) as u64;
            if passed > 0 {
                self.cursor = (self.cursor + passed).min(duration);
                self.playing = if self.cursor >= duration { None } else { Some(Instant::now()) };
            }
            ui.ctx().request_repaint();
        }
        let ix = self
            .strip
            .exact
            .filter(|&i| take.frames[i].ms == self.cursor && self.playing.is_none())
            .unwrap_or_else(|| take.frames.partition_point(|f| f.ms <= self.cursor).saturating_sub(1));
        let frame = &take.frames[ix];
        if self.frame_index != Some(ix) {
            self.frame_index = Some(ix);
            if let Some(path) = &frame.image
                && let Ok(img) = image::open(self.dir.join(path))
            {
                let img = if take.mirrored { img.fliph() } else { img };
                let img = img.into_rgb8();
                update_texture(
                    ui,
                    &mut self.texture,
                    egui::ColorImage::from_rgb([img.width() as usize, img.height() as usize], img.as_raw()),
                );
            } else {
                self.texture = None;
            }
        }
        let mut c = Cube::solved().apply(&take.plan.scramble);
        for m in take.marks.iter().take_while(|m| m.end_ms <= self.cursor) {
            if m.status != Status::Ignored {
                c = c.apply(&m.token);
            }
        }
        self.cube.set(centred(&c));
        self.cube.held = frame
            .orientation
            .map_or(cube_view::geometry::IDENTITY, |o| std::array::from_fn(|i| std::array::from_fn(|j| o[3 * i + j] as f32)));
        let side = (ui.available_width() * 0.27).min(264.);
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(side);
                ui.horizontal(|ui| {
                    ui.label(t::faint("CAPTURE  /  CROP"));
                    if frame.selectable(take.plan.mode) {
                        if frame.included(take.plan.mode) {
                            ui.colored_label(t::GOOD, "Kept");
                        } else if frame.pick == Pick::Skip {
                            ui.colored_label(t::ERROR, "Skipped");
                        } else {
                            ui.colored_label(t::MUTED, "Undecided");
                        }
                    }
                });
                if let Some(tex) = &self.texture {
                    ui.image(egui::load::SizedTexture::new(tex, egui::Vec2::splat(side)));
                } else {
                    ui.allocate_ui(egui::Vec2::splat(side), |ui| {
                        ui.label("No crop for this frame");
                    });
                }
            });
            ui.vertical(|ui| {
                ui.set_width(side);
                ui.label(t::faint("TRANSCRIPT  /  CUBE"));
                self.cube.show(ui, side);
            });
            ui.vertical(|ui| {
                ui.set_width(ui.available_width());
                t::card(ui, None, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        ui.label(t::title("Frame evidence"));
                        if ui.small_button("Reset view").clicked() {
                            self.cube.yaw = 0.;
                            self.cube.pitch = 0.;
                        }
                    });
                    ui.label(format!("{} / {}   •   {} ms", ix + 1, count, frame.ms));
                    ui.label(format!("{} readable faces", frame.faces.len()));
                    if let Some(p) = frame.turning {
                        ui.label(format!("Mid-turn  {:.0} %", 100. * p));
                    }
                    if let (Some(light), Some(sharp)) = (frame.light, frame.sharpness) {
                        ui.label(format!("Light  {light}/255    Detail  {sharp:.1}"));
                    }
                    if let Some(fit) = frame.fit(&canonical(&self.cube.cube())) {
                        ui.label(format!("State agreement  {:.0} %", 100. * fit));
                    }
                    if still {
                        let centres = (0..6).filter(|c| take.frames.iter().any(|f| f.faces.iter().any(|(face, _)| face == c))).count();
                        ui.label(format!("Centres seen in take  {centres}/6"));
                    }
                });
            });
        });
        ui.horizontal(|ui| {
            if ui.button(if self.playing.is_none() { "Play" } else { "Pause" }).clicked() {
                self.playing = if self.playing.is_some() {
                    None
                } else {
                    if self.cursor >= duration {
                        self.cursor = 0;
                    }
                    Some(Instant::now())
                };
            }
            for speed in [0.25, 0.5, 1.] {
                ui.selectable_value(&mut self.speed, speed, format!("{speed}×"));
            }
            if ui.button("Prev").clicked() {
                self.cursor = take.frames[ix.saturating_sub(1)].ms;
                self.strip.exact = Some(ix.saturating_sub(1));
                self.playing = None;
            }
            if ui.button("Next").clicked() {
                self.cursor = take.frames[(ix + 1).min(count - 1)].ms;
                self.strip.exact = Some((ix + 1).min(count - 1));
                self.playing = None;
            }
            ui.spacing_mut().slider_width = (ui.available_width() - 100.).max(100.);
            if ui.add(egui::Slider::new(&mut self.cursor, 0..=duration).suffix(" ms")).changed() {
                self.playing = None;
            }
        });
        let review = self.strip.show(ui, &self.dir, take, ix);
        self.dirty |= review.changed;
        if review.changed || review.seek.is_some() {
            self.playing = None;
            if let Some(i) = review.seek {
                self.cursor = take.frames[i].ms;
                self.strip.exact = Some(i);
                if !take.marks.is_empty() {
                    let new_mark = take.mark_at(self.cursor);
                    if new_mark != self.selected {
                        self.selected = new_mark;
                        self.edit = take.marks[new_mark].token.clone();
                    }
                }
            }
            ui.ctx().request_repaint();
        }
        let mut pick = None;
        if !still {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(t::GOOD, "Confirmed");
                ui.colored_label(t::BLUE, "Candidate");
                ui.colored_label(t::WARNING, "Review");
                ui.colored_label(t::MUTED, "Ignored");
                if ui.button("Next issue").clicked() {
                    pick = (1..=take.marks.len())
                        .map(|k| (self.selected + k) % take.marks.len())
                        .find(|&i| take.marks[i].status == Status::Review);
                }
                if ui.button("Accept candidates").on_hover_text("Accept only turns supported on both sides. Inspect first.").clicked() {
                    for m in &mut take.marks {
                        if m.status == Status::Candidate {
                            m.status = Status::Confirmed;
                        }
                    }
                    self.dirty = true;
                }
            });
            ui.horizontal_wrapped(|ui| {
                for (i, m) in take.marks.iter().enumerate() {
                    let col = match m.status {
                        Status::Confirmed => t::GOOD,
                        Status::Candidate => t::BLUE,
                        Status::Review => t::WARNING,
                        Status::Ignored => t::MUTED,
                    };
                    let b = if i == self.selected {
                        egui::Button::new(RichText::new(&m.token).color(t::PLASTIC).strong()).fill(col)
                    } else {
                        egui::Button::new(RichText::new(&m.token).color(col).strong())
                    };
                    if ui.add(b).on_hover_text(&m.evidence).clicked() {
                        pick = Some(i);
                    }
                }
            });
            let i = self.selected;
            let mut changed = false;
            let mut remove = false;
            let mut insert = false;
            let total = take.marks.len();
            if let Some(m) = take.marks.get_mut(i) {
                ui.horizontal_wrapped(|ui| {
                    ui.label(t::strong(format!("#{}   {}", i + 1, m.token), 18.));
                    ui.label(t::muted(&m.evidence));
                    if let Some(alt) = &m.alternative
                        && ui.button(format!("Try {alt}")).clicked()
                    {
                        self.edit = alt.clone();
                    }
                    ui.label("Start");
                    changed |= ui.add(egui::DragValue::new(&mut m.start_ms).range(0..=duration)).changed();
                    if ui.button("In here").clicked() {
                        m.start_ms = self.cursor;
                        changed = true;
                    }
                    ui.label("End");
                    changed |= ui.add(egui::DragValue::new(&mut m.end_ms).range(0..=duration)).changed();
                    if ui.button("Out here").clicked() {
                        m.end_ms = self.cursor;
                        changed = true;
                    }
                });
            }
            ui.horizontal_wrapped(|ui| {
                ui.add(egui::TextEdit::singleline(&mut self.edit).desired_width(65.).hint_text("Move"));
                let valid = cube_core::parse_move(&self.edit).is_some();
                if let Some(m) = take.marks.get_mut(i) {
                    if ui.add_enabled(valid, egui::Button::new("Replace")).clicked() {
                        m.token = self.edit.clone();
                        changed = true;
                    }
                    if ui.button("Delete").clicked() {
                        remove = true;
                    }
                    if ui.button("Ignore").clicked() {
                        m.status = Status::Ignored;
                        changed = true;
                    }
                    if t::primary(ui, !changed && self.edit == m.token, "Confirm", t::GOOD).clicked() {
                        m.status = Status::Confirmed;
                        self.dirty = true;
                        pick = Some((i + 1).min(total - 1));
                    }
                }
                if ui.add_enabled(valid, egui::Button::new("Insert at cursor")).clicked() {
                    insert = true;
                }
            });
            let mut invalidate = i;
            if remove {
                take.marks.remove(i);
                pick = Some(i.min(take.marks.len().saturating_sub(1)));
                changed = true;
            }
            if insert {
                invalidate = take.marks.partition_point(|m| m.end_ms <= self.cursor);
                let min = if invalidate == 0 { 0 } else { take.marks[invalidate - 1].end_ms };
                let max = take.marks.get(invalidate).map_or(duration, |m| m.start_ms);
                if self.cursor > max {
                    self.error = "Choose a gap between moves, or adjust the boundaries first.".into();
                } else {
                    take.marks.insert(
                        invalidate,
                        Mark {
                            token: self.edit.clone(),
                            start_ms: min,
                            end_ms: self.cursor,
                            status: Status::Review,
                            evidence: "Manual insertion".into(),
                            alternative: None,
                        },
                    );
                    pick = Some(invalidate);
                    changed = true;
                }
            }
            if changed {
                for m in take.marks.iter_mut().skip(invalidate) {
                    if m.status != Status::Ignored {
                        m.status = Status::Review;
                    }
                    m.evidence = "Check after edit".into();
                    m.alternative = None;
                }
                self.dirty = true;
            }
            if ui.button("Realign edited sequence").on_hover_text("Recompute timings and clear confirmations").clicked() {
                let text =
                    take.marks.iter().filter(|m| m.status != Status::Ignored).map(|m| m.token.as_str()).collect::<Vec<_>>().join(" ");
                if !text.is_empty() {
                    take.marks = align::guided(&take.frames, &take.plan.scramble, &text);
                    pick = Some(0);
                    self.dirty = true;
                }
            }
        }
        if let Some(i) = pick {
            self.select(i);
        }
        if self.dirty {
            self.notice.clear();
            self.save();
        }
        ui.horizontal_wrapped(|ui| {
            if self.guided_menu
                && self.take.is_some()
                && let Some(i) = self.course.passes[self.course.current]
                    .saved
                    .iter()
                    .position(|slot| slot.as_ref().is_some_and(|s| directory().join(s) == self.dir))
                && ui
                    .button("Redo this slot")
                    .on_hover_text("The new recording replaces this link. The old folder stays on disk.")
                    .clicked()
                && self.save()
            {
                self.take = None;
                self.prepare(i);
            }
            if self.take.is_some() && self.step.is_some() && ui.button("Next exercise").clicked() && self.save() {
                self.take = None;
                self.advance();
            }
            let again = if self.step.is_some() {
                "Retry exercise"
            } else if self.guided_menu {
                "Back to pass"
            } else {
                "New take"
            };
            if self.take.is_some() && ui.button(again).clicked() && self.save() {
                self.take = None;
                if self.step.is_none() && self.plan.mode == Mode::Tempo {
                    self.plan.pace = match self.plan.pace.as_str() {
                        "Slow" => "Normal",
                        "Normal" => "Fast",
                        "Fast" => "Max",
                        _ => "Slow",
                    }
                    .into();
                }
                if self.plan.mode == Mode::Static && self.step.is_none() {
                    self.plan.scramble = course::random(stamp() as u64, 5);
                }
                if self.step.is_none() {
                    self.plan.guided = None;
                }
                self.playing = None;
                self.refresh();
                self.notice.clear();
            }
            if self.take.is_some() && t::primary(ui, true, "Export selection", t::LABEL).clicked() && self.save() {
                match self.take.as_ref().unwrap().export(&self.dir) {
                    Ok(path) => self.notice = format!("Saved {}", path.display()),
                    Err(e) => self.error = format!("{e:#}"),
                }
            }
            ui.label(t::faint(self.dir.display().to_string()));
        });
    }
}
fn update_texture(ui: &Ui, tex: &mut Option<egui::TextureHandle>, img: egui::ColorImage) {
    if let Some(t) = tex {
        t.set(img, egui::TextureOptions::LINEAR);
    } else {
        *tex = Some(ui.ctx().load_texture("studio", img, egui::TextureOptions::LINEAR));
    }
}

impl Screen for Studio {
    fn show(&mut self, ctx: &egui::Context) -> Next {
        if self.worker.as_ref().is_some_and(|j| j.is_finished()) {
            let result = self.worker.take().unwrap().join();
            if self.ctrl.cancel.load(Ordering::Relaxed) {
                self.notice = match fs::remove_dir_all(&self.dir) {
                    Ok(()) => "Cancelled. Same exercise and setup ready to retry.".into(),
                    Err(e) => format!("Cancelled. Failed to remove partial draft in {} ({e}).", self.dir.display()),
                };
            } else {
                match result {
                    Ok(Ok(take)) => self.captured(take),
                    Ok(Err(e)) => self.error = format!("{e:#}"),
                    Err(_) => self.error = "Capture worker stopped".into(),
                }
            }
        }
        let home = t::top_bar(ctx, "Dataset Studio", t::LABEL, |ui| {
            ui.label(t::muted("Local workspace"));
        });
        if home || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            if self.worker.is_some() {
                self.ctrl.cancel.store(true, Ordering::Relaxed);
            } else if self.save() {
                return Next::Home;
            }
        }
        if self.take.is_none()
            && self.worker.is_none()
            && let Some(path) = ctx.input(|i| i.raw.dropped_files.first().and_then(|f| f.path.clone()))
        {
            if self.guided_menu || self.step.is_some() {
                self.configure(Mode::Import);
            }
            if path.is_dir() || path.ends_with("session.json") || path.ends_with("log.jsonl") {
                self.open(path);
            } else {
                self.video = path.display().to_string();
                self.using_video = true;
            }
        }
        let frame = egui::Frame::new().fill(t::PLASTIC).inner_margin(egui::Margin::symmetric(20, 12));
        egui::CentralPanel::default().frame(frame).show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                if self.worker.is_some() {
                    ctx.request_repaint_after(Duration::from_millis(32));
                    self.recording(ui);
                } else if self.take.is_some() {
                    self.editor(ui);
                } else {
                    self.setup(ui);
                }
                if !self.error.is_empty() {
                    ui.colored_label(t::ERROR, &self.error);
                }
                if !self.notice.is_empty() {
                    ui.colored_label(t::GOOD, &self.notice);
                }
            });
        });
        Next::Stay
    }
    fn leave(&mut self) {
        if let Some(worker) = self.worker.take() {
            self.ctrl.cancel.store(true, Ordering::Relaxed);
            let _ = worker.join();
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn guided_sequence_prepares_every_screen_and_remembers_variants() {
        let mut studio = Studio::new(PathBuf::new(), None, Default::default(), None);
        studio.course = course::Course::default();
        let p = &mut studio.course.passes[0];
        p.cube = "Test cube".into();
        p.place = "Test location".into();
        p.saved.resize(course::STEPS, None);
        studio.course.preferred.insert("OLL 26".into(), 2);
        let ctx = egui::Context::default();
        t::install(&ctx);
        let draw = |s: &mut Studio| {
            let _ = ctx.run(Default::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| s.setup(ui));
            });
        };
        draw(&mut studio);
        studio.prepare(0);
        for i in 0..course::STEPS {
            assert_eq!(studio.step, Some(i));
            draw(&mut studio);
            let meta = studio.plan.guided.as_ref().unwrap();
            assert_eq!(meta.step, i + 1);
            if meta.case.as_deref() == Some("OLL 26") {
                assert_eq!(studio.plan.expected, course::cases(Mode::Oll)[0].variants[2]);
                assert_eq!(studio.plan.scramble, cube_core::invert_alg(&studio.plan.expected));
            }
            studio.course.passes[0].saved[i] = Some(format!("take-{i}"));
            studio.advance();
        }
        draw(&mut studio);
        assert!(studio.guided_menu && studio.step.is_none());
    }
    #[test]
    fn cancelled_take_leaves_the_same_exercise_ready() {
        let root = std::env::temp_dir().join(format!("cubevision-cancel-{}-{}", std::process::id(), stamp()));
        let mut studio = Studio::new(PathBuf::new(), None, Default::default(), None);
        studio.course = course::Course::default();
        studio.course.passes[0].saved.resize(course::STEPS, None);
        studio.prepare(1);
        let setup = studio.plan.scramble.clone();
        studio.dir = root.join("take-10");
        fs::create_dir_all(studio.dir.join("images")).unwrap();
        fs::write(studio.dir.join("images/000000.jpg"), b"partial").unwrap();
        fs::write(root.join("previous"), b"keep").unwrap();
        studio.ctrl.cancel.store(true, Ordering::Relaxed);
        studio.worker = Some(std::thread::spawn(|| Err(anyhow::anyhow!("cancelled"))));
        while !studio.worker.as_ref().unwrap().is_finished() {
            std::thread::yield_now();
        }
        let ctx = egui::Context::default();
        t::install(&ctx);
        let _ = ctx.run(Default::default(), |ctx| {
            studio.show(ctx);
        });
        assert_eq!(studio.step, Some(1));
        assert_eq!(studio.plan.scramble, setup);
        assert!(studio.worker.is_none() && !studio.dir.exists());
        assert_eq!(studio.course.passes[0].count(), 0);
        assert_eq!(fs::read(root.join("previous")).unwrap(), b"keep");
        fs::remove_dir_all(root).unwrap();
    }
}
