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
        version: 1,
        plan: Plan { mode: Mode::Single, scramble: "".into(), expected: "R".into(), note: "".into(), pace: "".into() },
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
    let out = t.export(&dir).unwrap();
    let lines: Vec<Value> = fs::read_to_string(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), t.frames.len() + 1);
    assert_eq!(lines[1]["state"], state_text(&Cube::solved().colors()));
    assert_eq!(lines[6]["move_index"], 0);
    assert!(lines[6]["state"].is_null());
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
