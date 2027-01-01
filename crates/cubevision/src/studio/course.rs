//! A pass is one place/cube combination. Its schedule is deterministic across
//! restarts. Store links only after capture succeeds, separately from review.
use super::*;

pub(super) const COUNTS: [(Mode, usize); 11] = [
    (Mode::Calibration, 1),
    (Mode::Static, 5),
    (Mode::Single, 2),
    (Mode::Burst, 10),
    (Mode::F2l, 5),
    (Mode::Oll, 5),
    (Mode::Pll, 5),
    (Mode::Tempo, 4),
    (Mode::Errors, 5),
    (Mode::Negative, 3),
    (Mode::Free, 5),
];
pub(super) const STEPS: usize = 50;
pub(super) const PLACES: usize = 6;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContextInfo {
    pub place: String,
    pub cube: String,
    pub light: String,
    pub pass: usize,
    pub step: usize,
    pub case: Option<String>,
}
#[derive(Clone, Deserialize)]
pub(super) struct Case {
    pub name: String,
    pub variants: Vec<String>,
}
pub(super) fn cases(mode: Mode) -> &'static [Case] {
    #[derive(Deserialize)]
    struct Library {
        f2l: Vec<Case>,
        oll: Vec<Case>,
        pll: Vec<Case>,
    }
    static LIB: std::sync::OnceLock<Library> = std::sync::OnceLock::new();
    let l = LIB.get_or_init(|| serde_json::from_str(include_str!("cases.json")).expect("validated case library"));
    match mode {
        Mode::F2l => &l.f2l,
        Mode::Oll => &l.oll,
        Mode::Pll => &l.pll,
        _ => &[],
    }
}

pub(super) fn drill(mut index: usize) -> (Mode, usize, usize) {
    for (m, n) in COUNTS {
        if index < n {
            return (m, index, n);
        }
        index -= n;
    }
    unreachable!("invalid pass index")
}
pub(super) fn random(seed: u64, n: usize) -> String {
    crate::label::plan(seed, n)[..n].iter().map(|&i| cube_decode::state::MOVES[i]).collect::<Vec<_>>().join(" ")
}

#[derive(Clone, Serialize, Deserialize, Default)]
pub(super) struct Pass {
    pub place: String,
    pub cube: String,
    pub light: String,
    pub seed: u64,
    pub saved: Vec<Option<String>>,
}
impl Pass {
    pub fn ready(&self) -> bool {
        !self.place.trim().is_empty() && !self.cube.trim().is_empty()
    }
    pub fn count(&self) -> usize {
        self.saved.iter().flatten().count()
    }
    pub fn next(&self, from: usize) -> Option<usize> {
        (from..STEPS).chain(0..from).find(|&i| self.saved.get(i).is_none_or(Option::is_none))
    }
    pub fn prepare(&self, pass: usize, index: usize) -> (Plan, usize) {
        let (mode, i, n) = drill(index);
        let seed = self.seed.wrapping_add(index as u64);
        let library = cases(mode);
        let case = (pass * n + i) % library.len().max(1);
        let mut plan = Plan {
            mode,
            scramble: String::new(),
            expected: String::new(),
            note: String::new(),
            pace: String::new(),
            guided: Some(ContextInfo {
                place: self.place.clone(),
                cube: self.cube.clone(),
                light: self.light.clone(),
                pass: pass + 1,
                step: index + 1,
                case: library.get(case).map(|c| c.name.clone()),
            }),
        };
        match mode {
            Mode::Static => plan.scramble = random(seed, 5),
            Mode::Single => {
                plan.expected = if i == 0 {
                    "R U F D L B R2 U2 F2 D2 L2 B2 R' U' F' D' L' B'"
                } else {
                    "U' F' L' B' R' D' U2 F2 L2 B2 R2 D2 U F L B R D"
                }
                .into();
            }
            Mode::Burst => plan.expected = random(seed, 4 + i % 5),
            Mode::F2l | Mode::Oll | Mode::Pll => plan.expected = library[case].variants[0].clone(),
            Mode::Tempo => {
                plan.expected = ["R U R' U'", "R U2 R' U' R U' R'", "F R U R' U' F'"][pass % 3].into();
                plan.pace = ["Slow", "Normal", "Fast", "Max"][i].into();
            }
            Mode::Errors => {
                plan.expected = "R U R' U'".into();
                plan.note =
                    ["Reverse the first R", "Use U2 instead of U", "Use F instead of R", "Omit the last turn", "Add a final D"][i].into();
            }
            Mode::Negative => plan.note = ["Regrip", "Inspect from different angles", "Cover the cube briefly"][i].into(),
            Mode::Free => plan.scramble = random(seed, 20),
            Mode::Calibration => plan.note = "Show all six centres".into(),
            Mode::Import => unreachable!(),
        }
        if !plan.expected.is_empty() {
            plan.scramble = cube_core::invert_alg(&plan.expected);
        }
        (plan, case)
    }
}

#[derive(Default, Serialize, Deserialize)]
pub(super) struct Course {
    pub passes: [Pass; PLACES],
    pub current: usize,
    pub preferred: std::collections::BTreeMap<String, usize>,
}
impl Course {
    pub fn load(dir: &Path) -> Result<Self> {
        let file = dir.join("course.json");
        if !file.try_exists()? {
            return Ok(Self::default());
        }
        let mut c: Self = serde_json::from_slice(&fs::read(file)?)?;
        ensure!(c.current < PLACES, "Invalid pass number");
        for p in &mut c.passes {
            ensure!(p.saved.is_empty() || p.saved.len() == STEPS, "Invalid pass length");
            for item in &mut p.saved {
                if let Some(name) = item {
                    ensure!(name.strip_prefix("take-").is_some_and(|s| s.parse::<u128>().is_ok()), "Invalid session name");
                    if !dir.join(name).join("session.json").try_exists()? {
                        *item = None;
                    }
                }
            }
        }
        Ok(c)
    }
    pub fn save(&self, dir: &Path) -> Result<()> {
        fs::create_dir_all(dir)?;
        let tmp = dir.join("course.json.tmp");
        fs::write(&tmp, serde_json::to_vec_pretty(self)?)?;
        fs::rename(tmp, dir.join("course.json"))?;
        Ok(())
    }
}
