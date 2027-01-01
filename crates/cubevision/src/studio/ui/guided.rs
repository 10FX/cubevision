use super::*;
use course::{PLACES, STEPS, cases, drill};

impl Studio {
    fn persist_course(&mut self) -> bool {
        if let Some(message) = &self.course_load_error {
            self.error = message.clone();
            return false;
        }
        if let Err(e) = self.course.save(&directory()) {
            self.error = format!("Cannot save guided progress. {e:#}");
            return false;
        }
        true
    }
    pub(super) fn choose_case(&mut self, index: usize) {
        let options = cases(self.plan.mode);
        if options.is_empty() {
            return;
        }
        self.case = index % options.len();
        let c = &options[self.case];
        if let Some(info) = &mut self.plan.guided {
            info.case = Some(c.name.clone());
        }
        let v = self.course.preferred.get(&c.name).copied().unwrap_or(0).min(c.variants.len() - 1);
        self.plan.expected = c.variants[v].clone();
        self.plan.scramble = cube_core::invert_alg(&self.plan.expected);
    }

    pub(super) fn variants(&mut self, ui: &mut Ui) {
        let list = cases(self.plan.mode);
        if list.is_empty() {
            return;
        }
        let mut index = self.case.min(list.len() - 1);
        ui.horizontal_wrapped(|ui| {
            ui.label("Case");
            egui::ComboBox::from_id_salt("case").selected_text(&list[index].name).show_ui(ui, |ui| {
                for (i, c) in list.iter().enumerate() {
                    ui.selectable_value(&mut index, i, &c.name);
                }
            });
            if ui.button("Next case").clicked() {
                index = (index + 1) % list.len();
            }
            if self.plan.mode == Mode::Oll {
                ui.label(t::muted("49 cases • no dots"));
            }
        });
        if index != self.case {
            self.choose_case(index);
        }
        let c = &list[index];
        ui.label(t::faint("ALGORITHM   /   CHOICE SAVED FOR THIS CASE"));
        for (i, seq) in c.variants.iter().enumerate() {
            if ui.selectable_label(self.plan.expected == *seq, format!("{}     {seq}", i + 1)).clicked() {
                self.course.preferred.insert(c.name.clone(), i);
                self.choose_case(index);
                self.persist_course();
            }
        }
    }

    pub(super) fn prepare(&mut self, index: usize) {
        let pass = self.course.current;
        let (plan, case) = self.course.passes[pass].prepare(pass, index);
        self.plan = plan;
        self.case = case;
        self.choose_case(case);
        // Preserve the actual setup and any user edits when retaking a saved slot.
        if let Some(Some(folder)) = self.course.passes[pass].saved.get(index)
            && let Ok(old) = Take::load(&directory().join(folder))
            && old.plan.mode == self.plan.mode
            && old.plan.guided.as_ref().is_some_and(|info| info.pass == pass + 1 && info.step == index + 1)
        {
            self.plan = old.plan;
            self.case = cases(self.plan.mode).iter().position(|c| c.variants.contains(&self.plan.expected)).unwrap_or(case);
        }
        self.step = Some(index);
        self.guided_menu = false;
        self.using_video = false;
        self.error.clear();
        self.notice.clear();
    }

    pub(super) fn guided_menu(&mut self, ui: &mut Ui) {
        ui.label(t::title("Guided session"));
        ui.label(t::muted("One pass per location and cube. Record now and review your frames later."));
        if let Some(message) = &self.course_load_error {
            ui.colored_label(t::ERROR, message);
            return;
        }
        ui.horizontal_wrapped(|ui| {
            for n in 0..PLACES {
                let p = &self.course.passes[n];
                let label = format!("{}   {}/{}", n + 1, p.count(), STEPS);
                ui.selectable_value(&mut self.course.current, n, label);
            }
        });
        let pass = self.course.current;
        let p = &mut self.course.passes[pass];
        let count = p.count();
        let next = p.next(0);
        ui.add_enabled_ui(count == 0, |ui| {
            ui.columns(3, |cols| {
                cols[0].label("Location");
                cols[0].add(t::field(&mut p.place, "Desk, kitchen…"));
                cols[1].label("Cube");
                cols[1].add(t::field(&mut p.cube, "Model or nickname"));
                cols[2].label("Lighting");
                cols[2].add(t::field(&mut p.light, "Optional"));
            });
        });
        ui.add(egui::ProgressBar::new(count as f32 / STEPS as f32).text(format!("{count} / {STEPS} recorded")));
        let mut go = None;
        let mut open = None;
        ui.horizontal_wrapped(|ui| {
            if let Some(i) = next {
                if t::primary(ui, p.ready(), if count == 0 { "Prepare pass" } else { "Resume pass" }, t::LABEL).clicked() {
                    go = Some(i);
                }
                ui.label(t::muted(format!("Up next • {}", name(drill(i).0))));
            } else {
                ui.colored_label(t::GOOD, "Pass recorded. Review your takes below or choose another location.");
            }
        });
        ui.label(t::muted("Choose a section to start there. Click a numbered take to review it."));
        let mut offset = 0;
        for (mode, n) in course::COUNTS {
            let end = offset + n;
            let todo = (offset..end).find(|&j| p.saved.get(j).is_none_or(Option::is_none));
            let done = (offset..end).filter(|&j| p.saved.get(j).is_some_and(Option::is_some)).count();
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().button_padding = egui::vec2(8., 3.);
                if ui.add_enabled(p.ready() && todo.is_some(), egui::Button::new(name(mode)).min_size(egui::vec2(155., 26.))).clicked() {
                    go = todo;
                }
                ui.label(t::muted(format!("{done} / {n}")));
                for j in offset..end {
                    if let Some(Some(folder)) = p.saved.get(j)
                        && ui.small_button((j - offset + 1).to_string()).on_hover_text(folder).clicked()
                    {
                        open = Some(directory().join(folder));
                    }
                }
            });
            offset = end;
        }
        if let Some(i) = go {
            if p.saved.is_empty() {
                p.saved.resize(STEPS, None);
                p.seed = stamp() as u64;
            }
            if self.persist_course() {
                self.prepare(i);
            }
        }
        if let Some(path) = open {
            self.open(path);
        }
    }
    pub(super) fn progress(&mut self, ui: &mut Ui) -> bool {
        let Some(i) = self.step else {
            return false;
        };
        let (mode, j, n) = drill(i);
        let pass = self.course.current;
        let p = &self.course.passes[pass];
        let mut go = None;
        let mut pause = false;
        ui.horizontal_wrapped(|ui| {
            ui.label(t::strong(format!("Pass {} / 6    •    {}    •    {}", pass + 1, p.place, p.cube), 18.));
            if let Some((n, previous)) = self.previous_step
                && n == pass
                && previous != i
                && ui.button("Redo last take").on_hover_text("The old take stays until you save the replacement").clicked()
            {
                go = Some(previous);
            }
            if ui.button("Pause").clicked() {
                pause = true;
            }
            if ui.button("Do later").on_hover_text("Leave this take pending and move to the next empty slot").clicked() {
                go = p.next(i + 1).filter(|&next| next != i);
                if go.is_none() {
                    pause = true;
                }
            }
        });
        ui.add(egui::ProgressBar::new(p.count() as f32 / STEPS as f32).text(format!(
            "{} / {STEPS} recorded    •    {}  {} / {n}",
            p.count(),
            name(mode),
            j + 1
        )));
        ui.checkbox(&mut self.review_later, "Queue next exercise after capture • review later");
        if pause {
            self.pause();
            return true;
        }
        if let Some(next) = go {
            self.prepare(next);
        }
        false
    }
    pub(super) fn pause(&mut self) {
        self.step = None;
        self.guided_menu = true;
        self.plan.guided = None;
        self.plan.note.clear();
        self.refresh();
    }
    pub(super) fn advance(&mut self) {
        if let Some(i) = self.step {
            let p = &self.course.passes[self.course.current];
            if let Some(next) = p.next(i + 1) {
                self.prepare(next);
            } else {
                self.pause();
            }
        }
    }
    pub(super) fn captured(&mut self, take: Take) {
        if let Some(i) = self.step {
            let count = take.frames.iter().filter(|f| f.image.is_some()).count();
            if take.plan.mode == Mode::Single
                && !self.using_video
                && self.ctrl.view.lock().unwrap().prompt < take.plan.expected.split_whitespace().count()
            {
                self.error = "Incomplete single turns. Retry this step to count it.".into();
            } else if count == 0 {
                self.error = "No crops. Retry this step to count it.".into();
            } else {
                let p = &mut self.course.passes[self.course.current];
                if let Some(old) = &p.saved[i]
                    && let Err(e) = dataset::withdraw(&directory().join(old))
                {
                    self.error = format!("Cannot replace previous selection. {e:#}");
                    self.review(take);
                    return;
                }
                self.previous_step = Some((self.course.current, i));
                p.saved[i] = self.dir.file_name().map(|n| n.to_string_lossy().to_string());
                if self.persist_course() && self.review_later {
                    let undo = (take.plan.mode == Mode::Static).then(|| cube_core::invert_alg(&take.plan.scramble));
                    self.advance();
                    self.notice = undo.map_or_else(
                        || "Take saved. Prepare the next exercise from solved.".into(),
                        |alg| format!("Take saved. Undo the previous still setup with {alg} before the next exercise."),
                    );
                    return;
                }
            }
        }
        self.review(take);
    }
}
