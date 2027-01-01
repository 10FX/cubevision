//! Constrained alignment. Stay on a state, advance, or skip states hidden by a
//! hand. A path supplies timings, never proof that the requested turns happened.
use super::{Mark, Sample, Status, states};
use cube_decode::State;
use cube_decode::state::{MOVES, ROT, apply_move};

#[derive(Default)]
pub(super) struct Gate {
    before: u32,
    after: u32,
    first_after: u64,
    last_before: Option<u64>,
    done: Option<(u64, u64)>,
}
impl Gate {
    pub fn push(&mut self, ms: u64, a: Option<f64>, b: Option<f64>, turning: Option<f64>) {
        if self.done.is_some() {
            return;
        }
        let pair = a.zip(b).filter(|_| turning.is_some_and(|p| p <= 0.5));
        if pair.is_some_and(|(x, y)| x >= 0.8 && x - y >= 0.1) {
            self.before += 1;
            if self.before >= 3 {
                self.last_before = Some(ms);
            }
        } else {
            self.before = 0;
        }
        if pair.is_some_and(|(x, y)| y >= 0.8 && y - x >= 0.1) {
            if self.after == 0 {
                self.first_after = ms;
            }
            self.after += 1;
            if self.after >= 3
                && let Some(start) = self.last_before
                && start < self.first_after
            {
                self.done = Some((start, self.first_after));
            }
        } else {
            self.after = 0;
        }
    }
    pub fn window(&self) -> Option<(u64, u64)> {
        self.done
    }
}

impl Sample {
    // Match up to rotation. Do not count centres: the model fills those in.
    pub(super) fn fit(&self, s: &State) -> Option<f64> {
        let mut n = 0;
        let mut correct = 0;
        for (face, cells) in &self.faces {
            let at = 9 * usize::from(*face);
            n += cells.iter().enumerate().filter(|(i, c)| *i != 4 && **c < 6).count();
            // A single face has four plausible orientations. With known order
            // rotating every face separately would confuse R' with L on a solved start.
            let rotations = if self.ordered { &ROT[..1] } else { &ROT[..] };
            correct += rotations.iter().map(|r| (0..9).filter(|&i| i != 4 && cells[i] == s[at + r[i]]).count()).max().unwrap_or(0);
        }
        (n >= 5).then(|| correct as f64 / n as f64)
    }
    pub(super) fn scores(&self, a: &State, b: &State) -> (Option<f64>, Option<f64>) {
        (self.fit(a), self.fit(b))
    }
    pub(super) fn alternative(&self, a: &State, b: &State) -> Option<usize> {
        if self.turning? > 0.5 {
            return None;
        }
        let base = self.fit(a)?.max(self.fit(b)?);
        let mut best = None;
        let (mut high, mut second) = (base, base);
        for i in 0..18 {
            let score = self.fit(&apply_move(a, i))?;
            if score > high {
                second = high;
                high = score;
                best = Some(i);
            } else {
                second = second.max(score);
            }
        }
        best.filter(|_| high >= 0.85 && high - second >= 0.10)
    }
}

pub(super) fn guided(frames: &[Sample], scramble: &str, transcript: &str) -> Vec<Mark> {
    let moves: Vec<_> = transcript.split_whitespace().collect();
    if frames.is_empty() || moves.is_empty() {
        return vec![];
    }
    let path = states(scramble, moves.iter().copied());
    let n = path.len();
    let mut costs = vec![f64::INFINITY; n];
    costs[0] = 0.;
    let mut back = Vec::with_capacity(frames.len() * n);
    for f in frames {
        let mut next = Vec::with_capacity(n);
        let mut advance = (f64::INFINITY, 0);
        for (i, s) in path.iter().enumerate() {
            let (mut cost, prev) = if costs[i] <= advance.0 { (costs[i], i) } else { advance };
            back.push(prev as u16);
            advance = if costs[i] < advance.0 + 0.8 { (costs[i], i) } else { (advance.0 + 0.8, advance.1) };
            if f.turning.is_some_and(|p| p <= 0.5)
                && let Some(fit) = f.fit(s)
            {
                cost += (1. - fit).min(0.55);
            }
            next.push(cost);
        }
        costs = next;
    }
    let mut pos = n - 1;
    let mut edge = vec![frames.len() - 1; n + 1];
    edge[0] = 0;
    for t in (0..frames.len()).rev() {
        let prev = back[t * n + pos] as usize;
        edge[prev + 1..=pos].fill(t);
        pos = prev;
    }
    let mut last = 0;
    moves
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let (a, b) = (&path[i], &path[i + 1]);
            let at = edge[i + 1];
            let mut gate = Gate::default();
            let mut votes = [0; 18];
            for (j, f) in frames.iter().enumerate().take((edge[i + 2] + 1).min(frames.len())).skip(edge[i]) {
                let (x, y) = f.scores(a, b);
                gate.push(f.ms, x, y, f.turning);
                if j.abs_diff(at) <= 12
                    && let Some(alt) = f.alternative(a, b)
                {
                    votes[alt] += 1;
                }
            }
            let alt = votes.iter().enumerate().max_by_key(|(_, v)| **v).filter(|(_, v)| **v >= 3).map(|(k, _)| MOVES[k].to_string());
            let (start, end) = gate.window().unwrap_or((frames[at.saturating_sub(1)].ms, frames[at].ms));
            let distinct_frames = frames[at].ms > frames[at.saturating_sub(1)].ms;
            let issue = if a == b {
                Some("Whole-cube rotation: inspect the pose")
            } else if alt.is_some() {
                Some("Another turn fits better")
            } else if !distinct_frames || gate.window().is_none() {
                Some("Missing before or after evidence")
            } else if start < last || end <= start || end - start > 800 {
                Some("Ambiguous timing")
            } else {
                None
            };
            let start_ms = start.max(last);
            last = end.max(start_ms);
            Mark {
                token: m.to_string(),
                start_ms,
                end_ms: last,
                status: if issue.is_some() { Status::Review } else { Status::Candidate },
                evidence: issue.unwrap_or("Both states supported").into(),
                alternative: alt,
            }
        })
        .collect()
}

/// Minimal token edits, preserving the prompt for error examples. Repeated turns
/// may admit several equally good alignments. These are differences, not proof.
pub(super) fn differences(prompt: &str, observed: &[Mark]) -> Vec<serde_json::Value> {
    let a: Vec<_> = prompt.split_whitespace().collect();
    if a.is_empty() {
        return vec![];
    }
    let b: Vec<_> = observed.iter().filter(|m| m.status != Status::Ignored).map(|m| m.token.as_str()).collect();
    if a == b {
        return vec![];
    }
    let (mut i, mut j) = (a.len(), b.len());
    let mut cost = vec![vec![0; j + 1]; i + 1];
    for (x, row) in cost.iter_mut().enumerate() {
        row[0] = x;
    }
    for (y, v) in cost[0].iter_mut().enumerate() {
        *v = y;
    }
    for x in 1..=i {
        for y in 1..=j {
            cost[x][y] = (cost[x - 1][y - 1] + usize::from(a[x - 1] != b[y - 1])).min(1 + cost[x - 1][y].min(cost[x][y - 1]));
        }
    }
    let mut edits = vec![];
    while i + j > 0 {
        if i > 0 && j > 0 && a[i - 1] == b[j - 1] {
            i -= 1;
            j -= 1;
        } else if i > 0 && j > 0 && cost[i][j] == cost[i - 1][j - 1] + 1 {
            i -= 1;
            j -= 1;
            let (expected, actual) = (a[i], b[j]);
            let kind = if expected.chars().next() != actual.chars().next() {
                "different_move"
            } else if expected.contains('2') != actual.contains('2') {
                "turn_size"
            } else {
                "direction"
            };
            edits.push(serde_json::json!({"kind":kind,"prompt_index":i,"move_index":j,"expected":expected,"actual":actual}));
        } else if i > 0 && cost[i][j] == cost[i - 1][j] + 1 {
            i -= 1;
            edits.push(serde_json::json!({"kind":"missing","prompt_index":i,"expected":a[i]}));
        } else {
            j -= 1;
            edits.push(serde_json::json!({"kind":"extra","move_index":j,"actual":b[j]}));
        }
    }
    edits.reverse();
    edits
}
