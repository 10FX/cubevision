//! Frame review is independent of the transcript. Keep original indices and times
//! even when the user changes turn boundaries or excludes the entire visible page.
use super::{Mode, Pick, Sample, Take};
use std::ops::Range;

impl Sample {
    pub(super) fn selectable(&self, mode: Mode) -> bool {
        self.image.is_some() || mode == Mode::Negative
    }

    pub(super) fn included(&self, mode: Mode) -> bool {
        match self.pick {
            Pick::Default => !mode.quiet(), // retain gap metadata in temporal exports
            Pick::Keep => self.selectable(mode),
            Pick::Skip => false,
        }
    }

    pub(super) fn matches_state(&self, state: &cube_decode::State) -> bool {
        self.image.is_some() && self.turning.is_some_and(|p| p <= 0.5) && self.fit(state).is_some_and(|fit| fit >= 0.8)
    }
}

impl Take {
    /// At most one proposal per 250 ms, preserving manual decisions. Do not
    /// downsample turns: those are exactly the frames temporal models need.
    pub(super) fn best_stills(&self, state: &cube_decode::State) -> Vec<usize> {
        if !matches!(self.plan.mode, Mode::Static | Mode::Calibration) {
            return vec![];
        }
        let mut picks = vec![];
        for window in self.frames.chunk_by(|a, b| a.ms / 250 == b.ms / 250) {
            if window.iter().any(|f| f.pick == Pick::Keep) {
                continue;
            }
            let best =
                window.iter().enumerate().filter(|(_, f)| f.pick == Pick::Default && f.matches_state(state)).max_by(|(_, a), (_, b)| {
                    a.fit(state)
                        .partial_cmp(&b.fit(state))
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.sharpness.unwrap_or_default().total_cmp(&b.sharpness.unwrap_or_default()))
                });
            if let Some((i, _)) = best {
                let start = self.frames.partition_point(|f| f.ms < window[0].ms);
                picks.push(start + i);
            }
        }
        picks
    }

    pub(super) fn mark_at(&self, ms: u64) -> usize {
        self.marks.iter().rposition(|m| m.start_ms <= ms).unwrap_or(0)
    }

    /// Split the take at the first frame of each turn, with the initial hold
    /// included in the first group. For stills, use seconds, not a fixed FPS.
    pub(super) fn frame_group(&self, index: usize) -> (String, Range<usize>) {
        let ms = self.frames[index].ms;
        let first = |at| self.frames.partition_point(|f| f.ms < at);
        if self.marks.is_empty() {
            let second = ms / 1000;
            let start = second * 1000;
            let end = start.checked_add(1000).map_or(self.frames.len(), first);
            return (format!("{}–{} s", second, second + 1), first(start)..end);
        }
        // During timing edits the marks may temporarily be unsorted.
        let i = self.mark_at(ms);
        let start = if i == 0 { 0 } else { first(self.marks[i].start_ms) };
        let end = self.marks.get(i + 1).map_or(self.frames.len(), |m| first(m.start_ms));
        (format!("#{}  {}", i + 1, self.marks[i].token), start..end)
    }
}

#[derive(Default)]
pub(super) struct History {
    // One edit can cover an entire range. Limit retained history for long takes.
    undo: std::collections::VecDeque<Vec<(usize, Pick)>>,
}
impl History {
    pub(super) fn apply(&mut self, take: &mut Take, indices: impl IntoIterator<Item = usize>, pick: Pick) -> bool {
        let mut delta = vec![];
        for i in indices {
            let f = &mut take.frames[i];
            if f.selectable(take.plan.mode) && f.pick != pick {
                delta.push((i, f.pick));
                f.pick = pick;
            }
        }
        if delta.is_empty() {
            return false;
        }
        if self.undo.len() >= 64 {
            self.undo.pop_front();
        }
        self.undo.push_back(delta);
        true
    }
    pub(super) fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }
    pub(super) fn undo(&mut self, take: &mut Take) -> bool {
        let Some(delta) = self.undo.pop_back() else { return false };
        for (i, pick) in delta {
            take.frames[i].pick = pick;
        }
        true
    }
}
