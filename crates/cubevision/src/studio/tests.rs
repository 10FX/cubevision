use super::*;
use cube_core::invert_alg;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir() -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "studio-{}-{}",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
    ));
    fs::create_dir(&p).unwrap();
    p
}
fn frames(alg: &str) -> Vec<Sample> {
    let mut frames = vec![];
    for s in states("", alg.split_whitespace()) {
        for _ in 0..6 {
            let faces = (0..6).map(|i| (i as u8, s[i * 9..i * 9 + 9].try_into().unwrap())).collect();
            frames.push(Sample { ordered: true, ms: frames.len() as u64 * 40, faces, turning: Some(0.), ..Sample::default() });
        }
    }
    frames
}
fn take() -> Take {
    let mut frames = frames("R");
    frames[0].image = Some("images/000000.jpg".into());
    Take {
        version: 2,
        plan: Plan { mode: Mode::Single, scramble: "".into(), expected: "R".into(), note: "".into(), guided: None, pace: "".into() },
        marks: align::guided(&frames, "", "R"),
        frames,
        reader: "test".into(),
        resolution: [320, 240],
        source: "test".into(),
        device: "test".into(),
        quiet_confirmed: false,
        dropped: 0,
        mirrored: false,
        warnings: vec![],
    }
}
#[test]
fn gate_requires_consecutive_support_in_order() {
    let mut g = align::Gate::default();
    for i in 0..3 {
        g.push(i, Some(0.5), Some(1.), Some(0.));
    }
    for i in 3..6 {
        g.push(i, Some(1.), Some(0.4), Some(0.));
    }
    for i in 6..8 {
        g.push(i, Some(0.4), Some(1.), Some(0.));
    }
    g.push(8, Some(0.4), Some(1.), Some(0.9));
    for i in 9..11 {
        g.push(i, Some(0.4), Some(1.), Some(0.));
    }
    assert!(g.window().is_none());
    g.push(11, Some(0.4), Some(1.), Some(0.));
    assert_eq!(g.window(), Some((5, 9)));
}
#[test]
fn align_clean_and_occluded() {
    let mut f = frames("R U F2");
    let good = align::guided(&f, "", "R U F2");
    assert_eq!(good.iter().map(|m| m.end_ms).collect::<Vec<_>>(), [240, 480, 720]);
    assert!(good.iter().all(|m| m.status == Status::Candidate));
    for s in &mut f[6..12] {
        s.faces.clear();
    }
    let weak = align::guided(&f, "", "R U F2");
    assert!(weak.iter().any(|m| m.status == Status::Review));
    assert!(weak.windows(2).all(|p| p[0].end_ms <= p[1].start_ms));
}
#[test]
fn wrong_direction_or_wrong_face_gets_flagged() {
    for wrong in ["R'", "R2", "F"] {
        let f = frames(wrong);
        let marks = align::guided(&f, "", "R");
        assert_eq!(marks[0].status, Status::Review);
        assert_eq!(marks[0].alternative.as_deref(), Some(wrong));
    }
}
#[test]
fn no_evidence_never_confirms_or_panics() {
    let f = [Sample::default()];
    for mark in align::guided(&f, "", "R U R' U'") {
        assert_eq!(mark.status, Status::Review);
    }
    assert!(align::guided(&[], "", "U").is_empty());
    let f = frames("x");
    assert_eq!(align::guided(&f, "", "x")[0].status, Status::Review);
}
#[test]
fn whole_cube_rotations_preserve_fixed_centres() {
    let cube = Cube::solved().apply("R U L' F");
    for r in ORIENTATIONS {
        assert_eq!(canonical(&cube.apply(r)), cube.colors())
    }
}
#[test]
fn presets_are_valid_and_invertible() {
    let lib: Value = serde_json::from_str(include_str!("../../../../training/cubevision/render/algs.json")).unwrap();
    for name in ["oll", "pll", "f2l"] {
        for entry in lib[name].as_array().unwrap() {
            let alg = entry.as_str().unwrap();
            crate::colours::scramble(alg).unwrap();
            assert_eq!(Cube::solved().apply(&invert_alg(alg)).apply(alg), Cube::solved());
        }
    }
}
#[test]
fn review_and_export_require_consistent_data() {
    let t = take();
    let dir = temp_dir();
    t.save(&dir).unwrap();
    let mut t = Take::load(&dir).unwrap();
    assert!(t.export(&dir).is_err());
    t.marks[0].status = Status::Ignored;
    assert!(t.export(&dir).is_err());
    t.marks[0].status = Status::Confirmed;
    assert!(t.export(&dir).is_err());
    fs::create_dir(dir.join("images")).unwrap();
    fs::write(dir.join("images/000000.jpg"), b"jpeg").unwrap();
    assert!(t.export(&dir).is_err());
    t.frames[0].pick = Pick::Keep;
    t.frames[5].pick = Pick::Keep;
    t.frames[5].image = Some("images/000005.jpg".into());
    fs::write(dir.join("images/000005.jpg"), b"jpeg").unwrap();
    let out = t.export(&dir).unwrap();
    let lines: Vec<Value> = fs::read_to_string(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[1]["state"], state_text(&Cube::solved().colors()));
    assert_eq!(lines[2]["move_index"], 0);
    assert!(lines[2]["state"].is_null());
    t.frames[0].image = Some("../bad.jpg".into());
    assert!(t.validate().is_err());
    t.frames[0].image = None;
    t.marks[0].start_ms = 1000;
    assert!(t.save(&dir).is_err());
    t.plan.expected = "no".into();
    assert!(t.plan.validate().is_err());
    fs::remove_dir_all(dir).unwrap();
}
#[test]
fn discarded_or_incomplete_takes_are_excluded() {
    let dir = temp_dir();
    let path = dir.join("log.jsonl");
    let mut file = fs::File::create(&path).unwrap();
    for (segment, sequence) in [(1, 0), (2, 0), (3, 1)] {
        for i in 0..6 {
            let (before, after) = if i < 3 { (1., 0.4) } else { (0.4, 1.) };
            writeln!(
                file,
                "{}",
                json!({"type":"frame","phase":"move","sequence":sequence,"step":0,"segment":segment,
              "move":"R","t":i as f64/30.,"read":{"turning":0,"fit":before,"fit_after":after}})
            )
            .unwrap();
        }
    }
    writeln!(file, "{}", json!({"type":"sequence","index":0,"ok":true})).unwrap();
    writeln!(file, "{}", json!({"type":"discard","segments":[1]})).unwrap();
    drop(file);
    let r = audit_label(&path).unwrap();
    assert_eq!(r["total"], 1);
    assert_eq!(r["candidates"], 1);
    assert_eq!(r["segments"][0]["segment"], 2);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn edits_distinguish_omissions_insertions_direction_and_amount() {
    for (actual, kind) in
        [("U F", "missing"), ("R L U F", "extra"), ("R' U F", "direction"), ("R2 U F", "turn_size"), ("B U F", "different_move")]
    {
        let marks = align::guided(&[Sample::default()], "", actual);
        let edits = align::differences("R U F", &marks);
        assert_eq!(edits.len(), 1);
        assert_eq!(edits[0]["kind"], kind);
        assert!(align::differences("", &marks).is_empty());
    }
}

fn still() -> Take {
    let mut t = take();
    t.marks.clear();
    t.plan.mode = Mode::Static;
    t.plan.expected.clear();
    t.frames = (0..60)
        .map(|i| {
            let mut f = t.frames[0].clone();
            f.ms = i * 1000 / 30;
            f.image = Some(format!("images/{i:06}.jpg"));
            f.sharpness = Some(i as f32);
            f
        })
        .collect();
    t
}

#[test]
fn keep_only_selected_stills_and_undo_across_groups() {
    let mut t = still();
    let dir = temp_dir();
    fs::create_dir(dir.join("images")).unwrap();
    assert!(t.export(&dir).is_err());
    let mut h = picks::History::default();
    let group = t.frame_group(29).1;
    assert_eq!(group, 0..30);
    assert_eq!(t.frame_group(30).1, 30..60);
    assert!(h.apply(&mut t, group, Pick::Keep));
    assert!(h.apply(&mut t, [4, 8], Pick::Skip));
    assert!(h.undo(&mut t));
    assert_eq!(t.frames[4].pick, Pick::Keep);
    assert!(h.undo(&mut t));
    assert!(!h.can_undo());
    assert!(h.apply(&mut t, [4, 34], Pick::Keep));
    assert!(h.apply(&mut t, [20], Pick::Skip));
    t.save(&dir).unwrap();
    let t = Take::load(&dir).unwrap();
    assert_eq!(t.frames[20].pick, Pick::Skip);
    assert!(t.export(&dir).is_err());
    for i in [4, 34] {
        fs::write(dir.join(t.frames[i].image.as_ref().unwrap()), b"crop").unwrap();
    }
    let out = t.export(&dir).unwrap();
    let data: Vec<Value> = fs::read_to_string(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(data.len(), 3);
    assert_eq!(data[0]["included_frames"], 2);
    assert_eq!(data[1]["frame_index"], 4);
    assert_eq!(data[2]["ms"], 1133);
    assert_eq!(data[2]["image"], "images/000034.jpg");
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn sparse_sampling_respects_manual_picks_and_turns() {
    let mut t = still();
    let s = Cube::solved().colors();
    t.frames[7].pick = Pick::Skip;
    t.frames[10].pick = Pick::Keep;
    for f in &mut t.frames[15..23] {
        f.turning = Some(0.9);
    }
    t.frames[29].faces.clear();
    let choices = t.best_stills(&s);
    assert_eq!(choices, [6, 28, 37, 44, 52, 59]);
    picks::History::default().apply(&mut t, choices, Pick::Keep);
    assert!(t.best_stills(&s).is_empty());
    assert_eq!(t.frames[7].pick, Pick::Skip);
    assert!(take().best_stills(&s).is_empty());
}

#[test]
fn skipping_a_crop_preserves_move_timing_and_confirmation_checks() {
    let mut t = take();
    let dir = temp_dir();
    fs::create_dir(dir.join("images")).unwrap();
    fs::write(dir.join("images/000000.jpg"), b"crop").unwrap();
    t.frames[5].image = Some("images/000005.jpg".into());
    t.frames[0].pick = Pick::Keep;
    t.frames[5].pick = Pick::Skip;
    assert!(t.export(&dir).is_err());
    t.marks[0].status = Status::Confirmed;
    let data = fs::read_to_string(t.export(&dir).unwrap()).unwrap();
    assert!(!data.contains("000005.jpg"));
    let first: Value = serde_json::from_str(data.lines().next().unwrap()).unwrap();
    assert_eq!(first["moves"][0]["end_ms"], 240);
    t.frames[0].pick = Pick::Skip;
    assert!(t.export(&dir).is_err());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn first_beta_imports_whole_take_decisions_without_rewriting_original() {
    let dir = temp_dir();
    let t = still();
    let mut data = serde_json::to_value(t).unwrap();
    data["version"] = json!(1);
    for f in data["frames"].as_array_mut().unwrap() {
        f.as_object_mut().unwrap().remove("pick");
    }
    for decided in [true, false] {
        data["quiet_confirmed"] = json!(decided);
        let path = dir.join("session.json");
        let bytes = serde_json::to_vec(&data).unwrap();
        fs::write(&path, &bytes).unwrap();
        let t = Take::load(&dir).unwrap();
        assert_eq!(t.version, 2);
        assert!(t.frames.iter().all(|f| f.included(t.plan.mode) == decided));
        assert_eq!(fs::read(path).unwrap(), bytes);
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn move_groups_cover_intro_transition_and_last_hold() {
    let mut t = take();
    t.frames = frames("R U");
    t.marks = align::guided(&t.frames, "", "R U");
    let boundary = t.marks[1].start_ms;
    let first = t.frame_group(0).1;
    assert_eq!(t.frames[first.end].ms, boundary);
    assert_eq!(t.frame_group(first.end).1, first.end..t.frames.len());
    t.plan.mode = Mode::Negative;
    t.marks.clear();
    t.plan.expected.clear();
    t.frames[0].image = None;
    t.frames[0].pick = Pick::Keep;
    let dir = temp_dir();
    assert!(t.export(&dir).is_err());
    t.frames[0].image = Some("images/000000.jpg".into());
    fs::create_dir(dir.join("images")).unwrap();
    fs::write(dir.join("images/000000.jpg"), b"crop").unwrap();
    let data = fs::read_to_string(t.export(&dir).unwrap()).unwrap();
    assert_eq!(data.lines().count(), 2);
    let frame: Value = serde_json::from_str(data.lines().last().unwrap()).unwrap();
    assert!(frame["state"].is_null());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn keyboard_review_saves_and_advances_even_on_equal_timestamps() {
    use crate::window::Screen;
    use eframe::egui;
    let dir = temp_dir();
    let mut t = still();
    t.frames[2].ms = t.frames[1].ms;
    t.save(&dir).unwrap();
    let mut studio = Studio::new(dir.clone(), None, Default::default(), Some(dir.clone()));
    let ctx = egui::Context::default();
    crate::theme::install(&ctx);
    for key in [egui::Key::K, egui::Key::X, egui::Key::K] {
        let mut input = egui::RawInput::default();
        input.events.push(egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() });
        let _ = ctx.run(input, |ctx| {
            studio.show(ctx);
        });
    }
    let saved = Take::load(&dir).unwrap();
    assert_eq!(saved.frames[0].pick, Pick::Keep);
    assert_eq!(saved.frames[1].pick, Pick::Skip);
    assert_eq!(saved.frames[2].pick, Pick::Keep);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn guided_totals_and_setups() {
    use course::*;
    assert_eq!(COUNTS.iter().map(|x| x.1).sum::<usize>(), STEPS);
    let mut totals = std::collections::BTreeMap::new();
    let mut unique = std::collections::BTreeSet::new();
    for pass in 0..PLACES {
        let p = Pass { place: format!("place {pass}"), cube: "cube".into(), seed: pass as u64 * 100, ..Default::default() };
        for i in 0..STEPS {
            let (plan, _) = p.prepare(pass, i);
            plan.validate().unwrap();
            let info = plan.guided.as_ref().unwrap();
            assert_eq!(info.pass, pass + 1);
            assert_eq!(info.step, i + 1);
            *totals.entry(format!("{:?}", plan.mode)).or_insert(0) += 1;
            if plan.mode == Mode::Static {
                assert_eq!(plan.scramble.split_whitespace().count(), 5);
                assert!(unique.insert(plan.scramble.clone()));
            }
            if plan.mode == Mode::Single {
                assert_eq!(plan.expected.split_whitespace().collect::<std::collections::BTreeSet<_>>().len(), 18);
            }
            if !plan.expected.is_empty() {
                assert_eq!(Cube::solved().apply(&plan.scramble).apply(&plan.expected), Cube::solved());
            }
        }
    }
    for k in ["Static", "F2l", "Oll", "Pll", "Free", "Errors"] {
        assert_eq!(totals[k], 30);
    }
    assert_eq!(totals["Burst"], 60);
    assert_eq!(totals["Single"], 12);
    assert_eq!(totals["Tempo"], 24);
    assert_eq!(totals["Negative"], 18);
    assert_eq!(totals["Calibration"], 6);
}

#[test]
fn course_resumes_and_recovers_missing_takes() {
    use course::*;
    let dir = temp_dir();
    let mut c = Course { current: 4, ..Default::default() };
    let p = &mut c.passes[4];
    p.saved.resize(STEPS, None);
    p.saved[0] = Some("take-1".into());
    p.saved[1] = Some("take-2".into());
    fs::create_dir(dir.join("take-1")).unwrap();
    still().save(&dir.join("take-1")).unwrap();
    c.preferred.insert("OLL 26".into(), 2);
    c.save(&dir).unwrap();
    let c = Course::load(&dir).unwrap();
    let p = &c.passes[c.current];
    assert_eq!(p.count(), 1);
    assert_eq!(p.next(STEPS), Some(1));
    assert_eq!(c.preferred["OLL 26"], 2);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn all_variants_solve_the_same_case_and_no_dots() {
    use cube_core::{cross, solved_slots};
    for (mode, n) in [(Mode::Oll, 49), (Mode::Pll, 21), (Mode::F2l, 41)] {
        let list = course::cases(mode);
        assert_eq!(list.len(), n);
        for case in list {
            let initial = Cube::solved().apply(&invert_alg(&case.variants[0]));
            assert_eq!(case.variants.iter().collect::<std::collections::BTreeSet<_>>().len(), 4);
            for s in &case.variants {
                crate::colours::scramble(s).unwrap();
                let setup = Cube::solved().apply(&invert_alg(s));
                let check = |c: &Cube| {
                    assert!(cross(c, true) && solved_slots(c, true) == 4, "{} {s} F2L", case.name);
                    if mode != Mode::F2l {
                        assert!((0..9).all(|i| c.color(0, i / 3, i % 3) == c.color(0, 1, 1)), "{} {s} OLL", case.name);
                    }
                    if mode == Mode::Pll {
                        assert_eq!(canonical(c), Cube::solved().colors(), "{} {s} PLL", case.name);
                    }
                };
                if mode == Mode::Oll {
                    let edges = [1, 3, 5, 7].into_iter().filter(|i| setup.color(0, i / 3, i % 3) == setup.color(0, 1, 1)).count();
                    assert!(edges > 0, "{} {s} dot", case.name);
                }
                check(&initial.apply(s));
                check(&setup.apply(&case.variants[0]));
                assert_eq!(setup.apply(s), Cube::solved());
            }
        }
    }
}

#[test]
fn final_folder_is_curated_and_reexport_replaces_old_images() {
    let root = temp_dir();
    let dir = root.join("cubevision-studio/take-143");
    fs::create_dir_all(dir.join("images")).unwrap();
    let mut t = still();
    for i in [0, 1, 2] {
        fs::write(dir.join(t.frames[i].image.as_ref().unwrap()), [i as u8]).unwrap();
    }
    t.frames[0].pick = Pick::Keep;
    t.frames[1].pick = Pick::Skip;
    let labels = t.export(&dir).unwrap();
    let clean = root.join("cubevision-studio/final/take-143");
    assert_eq!(labels, clean.join("reviewed.jsonl"));
    assert_eq!(fs::read_dir(clean.join("images")).unwrap().count(), 1);
    assert_eq!(fs::read(clean.join("images/000000.jpg")).unwrap(), [0]);
    assert!(!clean.join("session.json").exists());
    t.frames[0].pick = Pick::Skip;
    t.frames[3].pick = Pick::Keep;
    assert!(t.export(&dir).is_err());
    assert!(clean.join("images/000000.jpg").exists());
    t.frames[3].pick = Pick::Default;
    t.frames[2].pick = Pick::Keep;
    t.export(&dir).unwrap();
    assert_eq!(fs::read_dir(clean.join("images")).unwrap().count(), 1);
    assert!(!clean.join("images/000000.jpg").exists());
    assert!(clean.join("images/000002.jpg").exists());
    assert!(dir.join("images/000000.jpg").exists());
    let json = fs::read_to_string(labels).unwrap();
    assert!(!json.contains("000000.jpg") && !json.contains("000001.jpg"));
    assert!(dataset::withdraw(&dir).unwrap().is_some());
    assert!(!clean.exists());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn keeping_a_group_does_not_opt_in_other_turns() {
    let mut t = take();
    t.plan.expected = "R U".into();
    t.frames = frames("R U");
    t.marks = align::guided(&t.frames, "", "R U");
    for m in &mut t.marks {
        m.status = Status::Confirmed;
    }
    let dir = temp_dir();
    fs::create_dir(dir.join("images")).unwrap();
    for (i, f) in t.frames.iter_mut().enumerate() {
        let path = format!("images/{i:06}.jpg");
        fs::write(dir.join(&path), [i as u8]).unwrap();
        f.image = Some(path);
    }
    assert!(t.export(&dir).is_err());
    let group = t.frame_group(t.frames.len() - 1).1;
    picks::History::default().apply(&mut t, group.clone(), Pick::Keep);
    let path = t.export(&dir).unwrap();
    assert_eq!(fs::read_dir(path.parent().unwrap().join("images")).unwrap().count(), group.len());
    let rows = fs::read_to_string(path).unwrap();
    assert_eq!(rows.lines().count(), group.len() + 1);
    for line in rows.lines().skip(1) {
        let f: Value = serde_json::from_str(line).unwrap();
        assert!(group.contains(&(f["frame_index"].as_u64().unwrap() as usize)));
    }
    fs::remove_dir_all(dir).unwrap();
}
